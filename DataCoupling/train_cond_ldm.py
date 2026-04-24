import random
import numpy as np
import torch.cuda
import argparse
from lib import loaders
from tqdm import tqdm
from torch.utils.tensorboard import SummaryWriter
from denoising_diffusion_pytorch.utils import calc_loss, print_metric, create_logger
from pathlib import Path
from denoising_diffusion_pytorch.encoder_decoder import AutoencoderKL
from torch.utils.data import DataLoader
from fvcore.common.config import CfgNode
import os
import yaml
import sys
from torch.optim import lr_scheduler
from denoising_diffusion_pytorch.flow_matching import DataCoupling
# from denoising_diffusion_pytorch.uncond_unet import Unet
from denoising_diffusion_pytorch.mask_cond_unet import Unet
download_path = "./model/vgg/"
os.environ['TORCH_HOME'] = download_path

current = os.path.dirname(os.path.realpath(__file__))

# Getting the parent directory name
# where the current directory is present.
parent = os.path.dirname(current)

# adding the parent directory to
# the sys.path.
sys.path.append(parent)
from equivariant_lib.models.G_UNet_model import G_UNet

def parse_args():
    parser = argparse.ArgumentParser(description="training vae configure")
    parser.add_argument("--cfg", help="experiment configure file name", type=str, required=True)
    args = parser.parse_args()
    args.cfg = load_conf(args.cfg)
    return args

def load_conf(config_file, conf={}):
    with open(config_file) as f:
        exp_conf = yaml.load(f, Loader=yaml.FullLoader)
        for k, v in exp_conf.items():
            conf[k] = v
    return conf

def main(args):
    cfg = CfgNode(args.cfg)
    #load gunet
    with open(cfg.GUNet.arch_param_path, 'r') as f:
        GUnet_arch_param = yaml.safe_load(f)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    gunet = G_UNet(GUnet_arch_param['first_gunet']).to(device)
    gunet.load_state_dict(torch.load(cfg.GUNet.weigth_path,
                                     map_location=torch.device(device)))

    model_cfg = cfg.model
    # load auto encoder
    first_stage_cfg = model_cfg.first_stage
    first_stage_model = AutoencoderKL(
        ddconfig=first_stage_cfg.ddconfig,
        lossconfig=first_stage_cfg.lossconfig,
        embed_dim=first_stage_cfg.embed_dim,
        ckpt_path=first_stage_cfg.ckpt_path,
    )
    first_stage_model.to(device)
    unet_cfg = model_cfg.unet

    # create vector field for data coupling
    # unet = Unet(dim=unet_cfg.dim,
    #             channels=unet_cfg.channels,
    #             dim_mults=unet_cfg.dim_mults,
    #             out_mul=unet_cfg.out_mul,
    #             heads=unet_cfg.heads
    #             )
    unet = Unet(dim=unet_cfg.dim,
                channels=unet_cfg.channels,
                dim_mults=unet_cfg.dim_mults,
                learned_variance=unet_cfg.get('learned_variance', False),
                out_mul=unet_cfg.out_mul,
                cond_in_dim=unet_cfg.cond_in_dim,
                cond_dim=unet_cfg.cond_dim,
                cond_dim_mults=unet_cfg.cond_dim_mults,
                window_sizes1=unet_cfg.window_sizes1,
                window_sizes2=unet_cfg.window_sizes2,
                fourier_scale=unet_cfg.fourier_scale,
                carsDPM=unet_cfg.DPMCARK,
                cfg=unet_cfg,
                )
    unet.to(device)
    if cfg.trainer.chkpt is not None:
        unet.load_state_dict(torch.load(cfg.trainer.chkpt,
                                         map_location=torch.device(device)))

    ldm = DataCoupling(
        vector_field=unet,
        gunet=gunet,
        auto_encoder=first_stage_model,
    )
    ldm.to(device)
    data_cfg = cfg.data

    if data_cfg['name'] == 'radio':
        dataset_train = loaders.RadioUNet_c(phase="train",dir_dataset="../RadioMapSeer/",simulation="DPM",carsSimul="no",carsInput="no")
        dataset_test = loaders.RadioUNet_c(phase="test",dir_dataset="../RadioMapSeer/",simulation="DPM",carsSimul="no",carsInput="no")
    else:
        raise NotImplementedError
    
    dl_train = DataLoader(dataset_train, batch_size=data_cfg.batch_size, shuffle=True)
    dl_test = DataLoader(dataset_test, batch_size=data_cfg.batch_size, shuffle=True)

    train_cfg = cfg.trainer
    trainer = Trainer(
        ldm, dl_train,dl_test, train_batch_size=data_cfg.batch_size,
        train_lr=train_cfg.lr, validate_every=train_cfg.validate_every,
        results_folder=train_cfg.results_folder, sampling_timesteps=train_cfg.val_sample_timesteps,
        cfg=cfg,epoch_num=train_cfg.epoch_num,
        train_wd=train_cfg.get('weight_decay', 1e-4),
        noise_level=train_cfg.noise_level,
        noise_round_batch = train_cfg.noise_round_batch,
        stepLR_gamma=train_cfg.stepLR_gamma,
        stepLR_step_size=train_cfg.stepLR_step_size
    )
    trainer.train()


class Trainer(object):
    def __init__(
            self,
            model,
            dl_train,
            dl_test,
            train_batch_size=16,
            train_lr=1e-4,
            train_wd=1e-4,
            results_folder='./results',
            #log_freq=20,
            epoch_num=500,
            sampling_timesteps=100,
            validate_every = 10,
            cfg={},
            noise_level=0.01,
            noise_round_batch=10,
            stepLR_gamma= 0.99,
            stepLR_step_size = 1000
    ):
        
        super().__init__()
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.model = model
        self.batch_size = train_batch_size
        #self.log_freq = log_freq

        # dataset and dataloader
        self.dl_train = dl_train
        self.dl_test = dl_test
        self.epoch_num = epoch_num

        # optimizer
        self.opt = torch.optim.AdamW(self.model.vector_field.parameters(),
                                     lr=train_lr, weight_decay=train_wd)

        self.lr_schedular  = lr_scheduler.StepLR(self.opt,
                                                step_size=stepLR_step_size, gamma=stepLR_gamma)
        # for logging results in a folder periodically
        self.results_folder = Path(results_folder)
        self.results_folder.mkdir(exist_ok=True, parents=True)

        # step counter state
        self.step = 0
        self.noise_level = noise_level
        self.noise_round_batch = noise_round_batch

        self.logger = create_logger(root_dir=results_folder)
        self.logger.info(cfg)
        self.writer = SummaryWriter(results_folder)
        self.results_folder = Path(results_folder)
        self.sampling_timesteps = sampling_timesteps
        self.validate_every = validate_every

    def save(self, milestone):
        torch.save(self.model.vector_field.state_dict(), str(self.results_folder / f'model-{milestone}.pt'))

    def train(self):
        self.model.train()
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        self.logger.info(f"Trainable parameters: {trainable_params:,}")
        for epoch in range(self.epoch_num):
            #total_loss = 0.
            #total_loss_dict = {'total_loss': 0.}
            for inputs, targets in tqdm(self.dl_train, total= len(self.dl_train), desc=f"epoch:{epoch}/{self.epoch_num}, training: "):
                inputs = inputs.to(self.device)
                targets = targets.to(self.device)


                #loss, _ = self.model.training_step(inputs, targets)

                z, z_gunet, cond = self.model.get_input(inputs, targets)
                for _ in range (self.noise_round_batch):
                    self.opt.zero_grad()
                    z_gunet_noisy = z_gunet + self.noise_level*torch.randn(z_gunet.size(),
                                                    device=z_gunet.device,
                                                    dtype=z_gunet.dtype)
                    loss = self.model.flow_matching_loss(z, z_gunet_noisy, cond)

                    loss.backward()
                    self.opt.step()

                    # torch.nn.utils.clip_grad_norm_(self.model.vector_field.parameters(), 1000)

                #total_loss += loss.item()
                #total_loss_dict['total_loss'] += total_loss

                self.writer.add_scalar('training_mse_batch', loss.item(), self.step)

                self.step += 1

                # self.lr_schedular.step()
            if (epoch+1) % self.validate_every == 0:
                self.save(epoch)
                self.validate(epoch)

        print('training complete')
    def validate(self, epoch):
        self.model.eval()
        metrics = {'total_mse_sum': 0.0, 'total_target_power_sum': 0.0}
        total_samples = 0
        for inputs, targets in tqdm(self.dl_test, total= len(self.dl_test), desc="testing: "):
            inputs = inputs.to(self.device)
            targets = targets.to(self.device)

            with torch.no_grad():
                batch_pred = self.model.sample(GUNet_input=inputs,
                                               sample_time_steps=self.sampling_timesteps,
                                               noise_level=self.noise_level)
                calc_loss(batch_pred, targets, metrics)
                batch_size = targets.size(0)
                total_samples += batch_size

        val_rmse, val_nmse, val_mse = print_metric(metrics, total_samples)

        self.writer.add_scalar('val_mse', val_mse, epoch)
        self.writer.add_scalar('val_nmse', val_nmse, epoch)
        self.writer.add_scalar('val_rmse', val_rmse, epoch)
        self.logger.info (f"epoch: {epoch}, test_mse: {val_mse:.5f}, test_nmse: {val_nmse:.4f}, test_rmse: {val_rmse:.4f}")
        self.model.train()

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

if __name__ == "__main__":
    set_seed(516)
    args = parse_args()
    main(args)
    pass