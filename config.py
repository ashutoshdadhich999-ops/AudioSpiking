"""
Central configuration for the Spiking Poisson Diffusion Audio Denoiser.

Keeping every hyperparameter in one place makes the project easy to
reproduce and to cite in a report / README (and looks a lot more
professional on a CV project than magic numbers scattered across cells).
"""

import torch
from dataclasses import dataclass


@dataclass
class Config:
    # ---- Audio ----
    sample_rate: int = 16000
    waveform_length: int = 16000         # L, samples per training example (1.0s @ 16kHz)
    # NOTE: the original notebook used L=4000 (0.25s), which crops off most
    # of every spoken word in SpeechCommands (~1s clips) and is too short
    # for STOI to compute reliably. Using a full 1s window fixes both.

    # ---- Diffusion schedule ----
    diffusion_steps: int = 100           # T
    decay_rate: float = 0.04             # controls how fast gamma(t) decays
    decay_scale: float = 7.0
    max_rate: float = 0.85               # max Poisson spike rate
    poisson_scale: float = 12.0          # "photon count" scale for Poisson sampling
    gaussian_noise_scale: float = 0.07

    # ---- Spiking network ----
    num_spike_steps: int = 10            # simulation timesteps per forward pass
    num_sampling_steps: int = 1          # reverse-diffusion steps (see diffusion.py
                                          # docstring: 1 is mathematically correct for
                                          # this non-Markovian schedule; raise only for
                                          # illustrating a sampling trajectory)
    beta: float = 0.85                   # LIF membrane decay
    base_channels: int = 24
    time_emb_dim: int = 128
    # NOTE: at L=16000, memory/compute scales with num_spike_steps * base_channels.
    # These defaults comfortably fit an 8-12GB GPU with batch_size=64. If you're
    # on a smaller GPU or CPU, lower num_spike_steps and/or batch_size first.

    # ---- Training ----
    epochs: int = 40
    batch_size: int = 64
    lr: float = 3e-4
    weight_decay: float = 1e-5
    grad_clip: float = 1.0
    val_split: float = 0.1
    test_split: float = 0.1
    num_train_samples: int = 6000        # how many SpeechCommands clips to use
    seed: int = 42

    # ---- Misc ----
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    checkpoint_dir: str = "./checkpoints"
    results_dir: str = "./results"
    data_dir: str = "./data"


cfg = Config()
