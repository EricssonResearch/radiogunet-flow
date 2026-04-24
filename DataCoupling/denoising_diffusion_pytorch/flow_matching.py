import torch
import torch.nn as nn
from .utils import normalize_ae_input, denormalize_ae_output
from .encoder_decoder import DiagonalGaussianDistribution
from taming.modules.losses.vqperceptual import *

# flow matching
from flow_matching.path.scheduler import CondOTScheduler
from flow_matching.path import AffineProbPath
from flow_matching.solver import Solver, ODESolver
from flow_matching.utils import ModelWrapper


class DataCoupling(nn.Module):
    def __init__(self,
                 auto_encoder=None,
                 vector_field=None,
                 gunet=None,
                 ):
        super().__init__()
        self.path = AffineProbPath(scheduler=CondOTScheduler())
        self.vector_field = vector_field
        self.init_gunet(gunet)
        self.init_first_stage(auto_encoder)


    def init_gunet(self, gunet):
        self.gunet = gunet.eval()
        for param in self.gunet.parameters():
            param.requires_grad = False
    def init_first_stage(self, first_stage_model):
        self.first_stage_model = first_stage_model.eval()
        for param in self.first_stage_model.parameters():
            param.requires_grad = False

    def get_first_stage_encoding(self, encoder_posterior):
        if isinstance(encoder_posterior, DiagonalGaussianDistribution):
            z = encoder_posterior.sample()
        elif isinstance(encoder_posterior, torch.Tensor):
            z = encoder_posterior
        else:
            raise NotImplementedError(f"encoder_posterior of type '{type(encoder_posterior)}' not yet implemented")
        return z.detach()


    @torch.no_grad()
    def get_input(self, inputs, targets):

        # CRITICAL: Autoencoder requires input belongs to [-1,1]
        targets = normalize_ae_input(targets)
        z = self.first_stage_model.encode(targets)
        z = self.get_first_stage_encoding(z)

        # output of trained gunet model
        x_gunet = self.gunet(inputs)

        #CRITICAL: Autoencoder requires input belongs to [-1,1]
        x_gunet = normalize_ae_input(x_gunet)
        cond = torch.concatenate([inputs, x_gunet], axis=1)

        z_gunet = self.first_stage_model.encode(x_gunet) # encode x_gunet
        z_gunet = self.get_first_stage_encoding(z_gunet)

        # z_gunet = z_gunet + 0.01*torch.randn(z_gunet.size(),
        #                                 device=z_gunet.device,
        #                                 dtype=z_gunet.dtype)

        out = [z, z_gunet, cond]

        return out

    def flow_matching_loss(self,z,z_gunet,cond,*args, **kwargs):
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        # sample time (user's responsibility)
        t = torch.rand(z.shape[0]).to(device)

        # sample probability path
        path_sample = self.path.sample(t=t, x_0=z_gunet, x_1=z)

        C_pred = self.vector_field(path_sample.x_t, path_sample.t, cond)
        loss = torch.pow(C_pred - path_sample.dx_t, 2).mean()

        return loss


    # def training_step(self, inputs, targets):
    #     z, z_gunet = self.get_input(inputs, targets)
    #     loss = self.flow_matching_loss(z,z_gunet)
    #     return loss, {}

    @torch.no_grad()
    def sample(self, GUNet_input=None, sample_time_steps=100,noise_level=0.01):
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        wrapped_vf = WrappedModel(self.vector_field)
        step_size = None

        T = torch.linspace(0, 1, sample_time_steps)  # sample times
        T = T.to(device=device)

        x_gunet = self.gunet(GUNet_input)
        # CRITICAL: Autoencoder requires input belongs to [-1,1]
        x_gunet = normalize_ae_input(x_gunet)
        cond = torch.concatenate([GUNet_input, x_gunet], axis=1)
        z_gunet = self.first_stage_model.encode(x_gunet)  # encode x_gunet
        z_gunet = self.get_first_stage_encoding(z_gunet)
        z_gunet = z_gunet + noise_level*torch.randn(z_gunet.size(),
                                        device=z_gunet.device,
                                        dtype=z_gunet.dtype)

        solver = ODESolver(velocity_model=wrapped_vf)  # create an ODESolver class
        sol = solver.sample(time_grid=T, x_init=z_gunet, method='midpoint', step_size=step_size,
                            return_intermediates=False, cond = cond)  # sample from the model

        preds = self.first_stage_model.decode(sol)

        # CRITICAL: output of Autoencoder belongs to [-1, 1]
        # So need to denormalize to [0, 1]
        preds = denormalize_ae_output(preds)
        return preds # [b,w,h]

class WrappedModel(ModelWrapper):

    def forward(self, x: torch.Tensor, t: torch.Tensor, **extras):
        t = t.float().expand(x.shape[0])
        C_pred = self.model(x, t, extras['cond'])
        return C_pred

if __name__ == "__main__":
    ddconfig = {'double_z': True,
                'z_channels': 4,
                'resolution': (240, 960),
                'in_channels': 3,
                'out_ch': 3,
                'ch': 128,
                'ch_mult': [1, 2, 4, 4],  # num_down = len(ch_mult)-1
                'num_res_blocks': 2,
                'attn_resolutions': [],
                'dropout': 0.0}
    lossconfig = {'disc_start': 50001,
                  'kl_weight': 0.000001,
                  'disc_weight': 0.5}
    from encoder_decoder import AutoencoderKL
    auto_encoder = AutoencoderKL(ddconfig, lossconfig, embed_dim=4,
                                 )
    from mask_cond_unet import Unet
    unet = Unet(dim=64, dim_mults=(1, 2, 4, 8), channels=4, cond_in_dim=1,)
    ldm = LatentDiffusion(auto_encoder=auto_encoder, model=unet, image_size=ddconfig['resolution'])
    image = torch.rand(1, 3, 128, 128)
    mask = torch.rand(1, 1, 128, 128)
    input = {'image': image, 'cond': mask}
    time = torch.tensor([1])
    with torch.no_grad():
        y = ldm.training_step(input)
    pass