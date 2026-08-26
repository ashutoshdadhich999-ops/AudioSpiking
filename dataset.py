"""
Dataset loading and preprocessing for SpeechCommands.

Improvements over the original notebook:
  - Uses a much larger subset (configurable, default 6000 clips instead
    of 800) so the model actually has enough data to generalize.
  - Proper train/val/test split (the original only had train/test,
    with no validation set to catch overfitting during training).
  - Each item also returns the (min, max) used for normalization, so
    that at evaluation time we can de-normalize back to a realistic
    waveform amplitude for perceptual metrics (PESQ/STOI expect audio
    in a sensible physical range, not an arbitrary [0, 1] rescaling).
"""

import os
import torch
import torch.nn.functional as F
import torchaudio
from torch.utils.data import Dataset, Subset, random_split

from config import cfg


class NormalizedAudioDataset(Dataset):
    def __init__(self, subset, length=cfg.waveform_length, sample_rate=cfg.sample_rate):
        self.subset = subset
        self.length = length
        self.sample_rate = sample_rate

    def __len__(self):
        return len(self.subset)

    def __getitem__(self, idx):
        waveform, sr, *_ = self.subset[idx]

        if sr != self.sample_rate:
            waveform = torchaudio.functional.resample(waveform, sr, self.sample_rate)

        if waveform.dim() > 1:
            waveform = waveform.mean(dim=0)
        else:
            waveform = waveform.squeeze(0) if waveform.dim() == 2 else waveform

        if waveform.shape[0] < self.length:
            waveform = F.pad(waveform, (0, self.length - waveform.shape[0]))
        else:
            waveform = waveform[: self.length]

        wmin, wmax = waveform.min(), waveform.max()
        denom = (wmax - wmin).clamp(min=1e-8)
        norm_waveform = (waveform - wmin) / denom

        return norm_waveform, wmin, wmax


def build_datasets(cfg=cfg):
    """Download (if needed) SpeechCommands and build train/val/test datasets."""
    os.makedirs(cfg.data_dir, exist_ok=True)
    base_dataset = torchaudio.datasets.SPEECHCOMMANDS(root=cfg.data_dir, download=True)

    n = min(cfg.num_train_samples, len(base_dataset))
    full_subset = Subset(base_dataset, range(n))

    val_size = int(cfg.val_split * n)
    test_size = int(cfg.test_split * n)
    train_size = n - val_size - test_size

    generator = torch.Generator().manual_seed(cfg.seed)
    train_sub, val_sub, test_sub = random_split(
        full_subset, [train_size, val_size, test_size], generator=generator
    )

    train_ds = NormalizedAudioDataset(train_sub)
    val_ds = NormalizedAudioDataset(val_sub)
    test_ds = NormalizedAudioDataset(test_sub)

    return train_ds, val_ds, test_ds


def denormalize(norm_waveform, wmin, wmax):
    """Invert the min-max normalization back to original waveform amplitude."""
    wmin = wmin.view(-1, 1).to(norm_waveform.device)
    wmax = wmax.view(-1, 1).to(norm_waveform.device)
    return norm_waveform * (wmax - wmin) + wmin
