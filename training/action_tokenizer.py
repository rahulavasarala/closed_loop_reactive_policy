"""Temporally aligned variational action tokenizer and causal force decoder."""
import torch
from torch import nn
import torch.nn.functional as F


class ActionTokenizer(nn.Module):
    def __init__(self, horizon, action_dim, force_dim, latent_horizon, latent_dim,
                 hidden_dim, rnn_dim, kl_multiplier):
        super().__init__()
        if latent_horizon < 2 or horizon % latent_horizon:
            raise ValueError('action horizon must be divisible by latent_horizon >= 2')
        self.horizon, self.downsampled_input_h = horizon, latent_horizon
        self.segment_steps, self.n_embed = horizon // latent_horizon, latent_dim
        self.action_dim, self.force_dim, self.kl_multiplier = action_dim, force_dim, kl_multiplier
        self.encoder = nn.Sequential(nn.Linear(self.segment_steps * action_dim, hidden_dim), nn.ReLU(),
                                     nn.Linear(hidden_dim, 2 * latent_dim))
        self.rnn = nn.GRU(latent_dim + force_dim, rnn_dim, batch_first=True)
        self.output = nn.Linear(rnn_dim, action_dim)

    @property
    def device(self):
        return next(self.parameters()).device

    @property
    def optim_params(self):
        return list(self.parameters())

    def encode(self, actions, deterministic=False):
        segments = actions.reshape(actions.shape[0], self.downsampled_input_h, -1)
        mean, logvar = self.encoder(segments).chunk(2, dim=-1)
        logvar = logvar.clamp(-30, 20)
        z = mean if deterministic else mean + torch.exp(.5 * logvar) * torch.randn_like(mean)
        return z, mean, logvar

    def decode_steps(self, latents, forces, hidden=None):
        output, hidden = self.rnn(torch.cat((latents, forces), dim=-1), hidden)
        return self.output(output), hidden

    def compute_loss_and_metric(self, batch):
        actions = batch['action']
        z, mean, logvar = self.encode(actions)
        repeated = z.repeat_interleave(self.segment_steps, dim=1)
        decoded, _ = self.decode_steps(repeated, batch['extended_obs']['decoder_input'])
        recon = F.l1_loss(decoded, actions)
        kl = .5 * (mean.square() + logvar.exp() - 1 - logvar).sum(dim=(1, 2)).mean()
        return {'loss': recon + self.kl_multiplier * kl, 'reconstruction_loss': recon.detach(), 'kl_loss': kl.detach()}
