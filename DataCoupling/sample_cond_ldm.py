import random
import numpy as np
import yaml
from denoising_diffusion_pytorch.flow_matching import DataCoupling
import argparse
import torch
from lib import loaders
from tqdm import tqdm
from pathlib import Path
from denoising_diffusion_pytorch.encoder_decoder import AutoencoderKL
from torch.utils.data import DataLoader
from fvcore.common.config import CfgNode
import os
import sys
# from denoising_diffusion_pytorch.uncond_unet import Unet
from denoising_diffusion_pytorch.mask_cond_unet import Unet
from denoising_diffusion_pytorch.utils import print_metric, calc_loss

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
    torch.manual_seed(42)
    np.random.seed(42)
    model_cfg = cfg.model

    # load pretrained GUNet
    with open(cfg.GUNet.arch_param_path, 'r') as f:
        GUnet_arch_param = yaml.safe_load(f)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    gunet = G_UNet(GUnet_arch_param['first_gunet']).to(device)
    gunet.load_state_dict(torch.load(cfg.GUNet.weigth_path,
                                     map_location=torch.device(device)))

    first_stage_cfg = model_cfg.first_stage
    first_stage_model = AutoencoderKL(
        ddconfig=first_stage_cfg.ddconfig,
        lossconfig=first_stage_cfg.lossconfig,
        embed_dim=first_stage_cfg.embed_dim,
        ckpt_path=first_stage_cfg.ckpt_path,
    )
    first_stage_model.to(device)
    
    unet_cfg = model_cfg.unet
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

    ldm = DataCoupling(
        vector_field=unet,
        gunet=gunet,
        auto_encoder=first_stage_model,
    )
    ldm.to(device)

    data_cfg = cfg.data

    if data_cfg['name'] == 'radio':
        dataset = loaders.RadioUNet_c(phase="test", dir_dataset="../RadioMapSeer/")
    else:
        raise NotImplementedError
    dl = DataLoader(dataset, batch_size=cfg.data.batch_size, shuffle=False)

    sampler_cfg = cfg.sampler
    sampler = Sampler(
        ldm, dl,sample_time_steps=sampler_cfg.sample_time_steps,
        results_folder=sampler_cfg.save_folder,cfg=cfg,noise_level=sampler_cfg.noise_level
    )
    sampler.sample()




class Sampler(object):
    def __init__(
            self,
            model,
            data_loader,
            sample_time_steps=1000,
            results_folder='./results',
            cfg={},
            noise_level=0.01
    ):
        super().__init__()

        self.model = model
        self.sampling_timesteps = sample_time_steps
        self.cfg = cfg

        self.dl = data_loader
        self.results_folder = Path(results_folder)
        self.results_folder.mkdir(exist_ok=True, parents=True)
        self.noise_level = noise_level
        # Load model and checkpoint
        data = torch.load(cfg.sampler.ckpt_path, map_location=lambda storage, loc: storage,weights_only=True)
        model = self.model

        model.vector_field.load_state_dict(data)

        # Calculate initial parameters
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        
        print(f'Initial Total Parameters: {total_params:,}')
        print(f'Initial Trainable Parameters: {trainable_params:,}')

        self.model = model
        

    def sample(self):
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        metrics = {'total_mse_sum':0.0, 'total_target_power_sum':0.0}
        total_samples = 0

        self.model.eval()
        with torch.no_grad():

            print("***starting inference stage...***")
            print(f"***dataloader length : {len(self.dl)}***")

            for idx, (inputs, targets) in tqdm(enumerate(self.dl),total= len(self.dl)):

                inputs = inputs.to(device)
                targets = targets.to(device)

                batch_pred = self.model.sample(GUNet_input=inputs,
                                               sample_time_steps=self.sampling_timesteps,
                                               noise_level=self.noise_level
                                                   )


                calc_loss(batch_pred, targets, metrics)
                batch_size = targets.size(0)
                total_samples += batch_size

                if total_samples > self.cfg.sampler.inference_stop_idx:
                    break
        print_metric(metrics, total_samples)
        print('sampling complete')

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