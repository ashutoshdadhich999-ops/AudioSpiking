"""
Models for the audio denoising task.

Two architectures are provided:

1. SpikingConvDenoiser  - the main model. Instead of flattening the
   whole 4000-sample waveform into a single fully-connected layer
   (which throws away all local/temporal structure), this uses a
   small 1D-convolutional encoder-decoder where every conv block is
   followed by a Leaky-Integrate-and-Fire (LIF) spiking layer. Spike
   trains are simulated for `num_spike_steps` timesteps and the
   membrane outputs are averaged, same spirit as the original notebook
   but now with weight sharing / locality via convolutions.

2. ANNConvDenoiser - an exact non-spiking twin (same conv topology,
   ReLU instead of LIF, single forward pass instead of a temporal
   loop). This exists purely so you can report a fair "SNN vs ANN"
   comparison in the results section: parameter count, MSE/PESQ/STOI,
   and inference cost. That comparison is what actually justifies
   using an SNN in the first place, and reviewers/interviewers will
   ask for it.
"""

import torch
import torch.nn as nn
import snntorch as snn
from snntorch import spikegen, surrogate

from config import cfg


class TimeEmbedding(nn.Module):
    """Sinusoidal-ish MLP embedding of the diffusion timestep, broadcast over channels."""

    def __init__(self, dim):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(1, dim),
            nn.SiLU(),
            nn.Linear(dim, dim),
        )

    def forward(self, t):
        # t: (B,) -> (B, dim)
        t = t.unsqueeze(-1).float() / cfg.diffusion_steps
        return self.mlp(t)


class SpikingConvBlock(nn.Module):
    """Conv1d -> LIF, simulated over `num_spike_steps` timesteps."""

    def __init__(self, in_ch, out_ch, kernel_size=9, stride=1, beta=0.85):
        super().__init__()
        self.conv = nn.Conv1d(in_ch, out_ch, kernel_size, stride=stride, padding=kernel_size // 2)
        self.bn = nn.BatchNorm1d(out_ch)
        self.lif = snn.Leaky(beta=beta, spike_grad=surrogate.fast_sigmoid())

    def forward(self, spk_in_seq):
        """
        spk_in_seq: (T, B, C_in, L) spike train over T simulation steps.
        Returns: (T, B, C_out, L') spike train, and final membrane sequence for readout.
        """
        T = spk_in_seq.shape[0]
        mem = self.lif.init_leaky()
        spk_out_seq = []
        mem_out_seq = []
        for step in range(T):
            cur = self.bn(self.conv(spk_in_seq[step]))
            spk, mem = self.lif(cur, mem)
            spk_out_seq.append(spk)
            mem_out_seq.append(mem)
        return torch.stack(spk_out_seq, dim=0), torch.stack(mem_out_seq, dim=0)


class SpikingConvDenoiser(nn.Module):
    """
    Conv1D Spiking Neural Network for predicting diffusion corruption
    on a 1D audio waveform.

    Input:  x_noisy (B, L), t (B,)
    Output: predicted noise (B, L)
    """

    def __init__(self, length=cfg.waveform_length, base_ch=cfg.base_channels,
                 beta=cfg.beta, num_spike_steps=cfg.num_spike_steps):
        super().__init__()
        self.length = length
        self.num_spike_steps = num_spike_steps

        self.time_emb = TimeEmbedding(cfg.time_emb_dim)
        self.time_proj = nn.Linear(cfg.time_emb_dim, length)

        # Encoder (downsample twice)
        self.enc1 = SpikingConvBlock(1, base_ch, kernel_size=9, stride=1, beta=beta)
        self.enc2 = SpikingConvBlock(base_ch, base_ch * 2, kernel_size=9, stride=2, beta=beta)
        self.enc3 = SpikingConvBlock(base_ch * 2, base_ch * 4, kernel_size=9, stride=2, beta=beta)

        # Decoder (upsample back to original length)
        self.up2 = nn.Upsample(scale_factor=2, mode="linear", align_corners=False)
        self.dec2 = SpikingConvBlock(base_ch * 4, base_ch * 2, kernel_size=9, stride=1, beta=beta)
        self.up1 = nn.Upsample(scale_factor=2, mode="linear", align_corners=False)
        self.dec1 = SpikingConvBlock(base_ch * 2, base_ch, kernel_size=9, stride=1, beta=beta)

        self.out_conv = nn.Conv1d(base_ch, 1, kernel_size=1)

    def forward(self, x_noisy, t):
        B, L = x_noisy.shape
        device = x_noisy.device

        t_emb = self.time_proj(self.time_emb(t))          # (B, L)
        x = x_noisy + t_emb                                # timestep conditioning
        x = x.unsqueeze(1)                                 # (B, 1, L)

        # Rate-encode into spike trains over time: (T, B, 1, L)
        spk_in = spikegen.rate(x, num_steps=self.num_spike_steps)

        s1, m1 = self.enc1(spk_in)                          # (T, B, C, L)
        s2, m2 = self.enc2(s1)                               # (T, B, 2C, L/2)
        s3, m3 = self.enc3(s2)                               # (T, B, 4C, L/4)

        # Decoder: operate on spike trains, upsampling each timestep
        T = s3.shape[0]
        up2_seq = torch.stack([self.up2(s3[t_]) for t_ in range(T)], dim=0)
        d2, _ = self.dec2(up2_seq)                           # (T, B, 2C, L/2)

        up1_seq = torch.stack([self.up1(d2[t_]) for t_ in range(T)], dim=0)
        d1, m_d1 = self.dec1(up1_seq)                        # (T, B, C, L)

        # Average membrane potential (readout) over simulation time, then project to 1 channel
        readout = m_d1.mean(dim=0)                           # (B, C, L)
        out = self.out_conv(readout).squeeze(1)               # (B, L)

        return torch.tanh(out)

    @torch.no_grad()
    def spike_rate(self, x_noisy, t):
        """Utility for reporting average spike sparsity (fraction of active spikes)."""
        B, L = x_noisy.shape
        t_emb = self.time_proj(self.time_emb(t))
        x = (x_noisy + t_emb).unsqueeze(1)
        spk_in = spikegen.rate(x, num_steps=self.num_spike_steps)

        s1, _ = self.enc1(spk_in)
        s2, _ = self.enc2(s1)
        s3, _ = self.enc3(s2)
        rates = {
            "enc1": s1.mean().item(),
            "enc2": s2.mean().item(),
            "enc3": s3.mean().item(),
        }
        return rates


class ANNConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size=9, stride=1):
        super().__init__()
        self.conv = nn.Conv1d(in_ch, out_ch, kernel_size, stride=stride, padding=kernel_size // 2)
        self.bn = nn.BatchNorm1d(out_ch)
        self.act = nn.ReLU()

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))


class ANNConvDenoiser(nn.Module):
    """Non-spiking twin of SpikingConvDenoiser, used as a baseline for comparison."""

    def __init__(self, length=cfg.waveform_length, base_ch=cfg.base_channels):
        super().__init__()
        self.time_emb = TimeEmbedding(cfg.time_emb_dim)
        self.time_proj = nn.Linear(cfg.time_emb_dim, length)

        self.enc1 = ANNConvBlock(1, base_ch, stride=1)
        self.enc2 = ANNConvBlock(base_ch, base_ch * 2, stride=2)
        self.enc3 = ANNConvBlock(base_ch * 2, base_ch * 4, stride=2)

        self.up2 = nn.Upsample(scale_factor=2, mode="linear", align_corners=False)
        self.dec2 = ANNConvBlock(base_ch * 4, base_ch * 2, stride=1)
        self.up1 = nn.Upsample(scale_factor=2, mode="linear", align_corners=False)
        self.dec1 = ANNConvBlock(base_ch * 2, base_ch, stride=1)

        self.out_conv = nn.Conv1d(base_ch, 1, kernel_size=1)

    def forward(self, x_noisy, t):
        t_emb = self.time_proj(self.time_emb(t))
        x = (x_noisy + t_emb).unsqueeze(1)

        e1 = self.enc1(x)
        e2 = self.enc2(e1)
        e3 = self.enc3(e2)

        d2 = self.dec2(self.up2(e3))
        d1 = self.dec1(self.up1(d2))
        out = self.out_conv(d1).squeeze(1)
        return torch.tanh(out)


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
