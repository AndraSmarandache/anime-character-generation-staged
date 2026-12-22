"""A whole-portrait critic for clean predictions during EDM training."""
import torch
from torch.nn import functional as F

from anime_faces.models.stylegan import Discriminator


class DenoisingAdversary:
    """Update the critic and supply a separate gradient to the denoiser."""

    def __init__(self, device, seed):
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            self.critic = Discriminator(resolution=64, fixed_spread=0.).to(device)
        self.optimiser = torch.optim.Adam(self.critic.parameters(), lr=2e-4, betas=(0., .99))

    def step(self, images, denoised, sigma):
        # weight noise levels near sigma 0.5, where contour detail can still be recovered
        weights = (-.5 * ((sigma / .5).log() / .55).square()).softmax(dim=0)
        denoised = denoised.float().clamp(-1., 1.)
        real, fake = self.critic(torch.cat((images, denoised.detach()))).chunk(2)
        loss_d = (weights * (F.softplus(-real) + F.softplus(fake))).sum()
        self.optimiser.zero_grad(set_to_none=True)
        loss_d.backward()
        self.optimiser.step()

        self.critic.requires_grad_(False)
        try:
            loss_g = (weights * F.softplus(-self.critic(denoised))).sum()
        finally:
            self.critic.requires_grad_(True)
        return loss_g, loss_d.detach()

    def state_dict(self):
        return {"critic": self.critic.state_dict(), "optimiser": self.optimiser.state_dict()}

    def load_state_dict(self, state):
        self.critic.load_state_dict(state["critic"])
        self.optimiser.load_state_dict(state["optimiser"])
