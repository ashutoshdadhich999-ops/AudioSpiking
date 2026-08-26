"""
Evaluation metrics for audio denoising.

The original notebook only reported MSE, which does not correlate
well with perceived audio quality. This module adds the metrics that
speech-enhancement papers actually report:

  - SI-SNR (scale-invariant signal-to-noise ratio) improvement
  - PESQ (Perceptual Evaluation of Speech Quality, ITU-T P.862)
  - STOI (Short-Time Objective Intelligibility)

PESQ/STOI expect real-valued audio at a proper physical amplitude
(not a min-max-to-[0,1] rescaled signal), so callers should pass in
de-normalized waveforms (see dataset.denormalize).
"""

import numpy as np
import torch

try:
    from pesq import pesq as _pesq
    _HAS_PESQ = True
except ImportError:
    _HAS_PESQ = False

try:
    from pystoi import stoi as _stoi
    _HAS_STOI = True
except ImportError:
    _HAS_STOI = False


def si_snr(estimate: torch.Tensor, target: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """
    Scale-invariant SNR in dB, per-sample, averaged over the batch.
    estimate, target: (B, L)
    """
    estimate = estimate - estimate.mean(dim=-1, keepdim=True)
    target = target - target.mean(dim=-1, keepdim=True)

    s_target = (torch.sum(estimate * target, dim=-1, keepdim=True) * target) / \
               (torch.sum(target ** 2, dim=-1, keepdim=True) + eps)
    e_noise = estimate - s_target

    ratio = torch.sum(s_target ** 2, dim=-1) / (torch.sum(e_noise ** 2, dim=-1) + eps)
    return 10 * torch.log10(ratio + eps)


def snr_db(estimate: torch.Tensor, target: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Plain (non scale-invariant) SNR in dB, per-sample."""
    signal_power = torch.sum(target ** 2, dim=-1)
    noise_power = torch.sum((estimate - target) ** 2, dim=-1) + eps
    return 10 * torch.log10(signal_power / noise_power + eps)


def batch_pesq(clean: torch.Tensor, denoised: torch.Tensor, sample_rate: int) -> float:
    """
    Average PESQ score over a batch. Returns None if the pesq package
    is unavailable or the sample rate isn't supported (8k/16k only).
    clean, denoised: (B, L) numpy-convertible, de-normalized waveforms.
    """
    if not _HAS_PESQ or sample_rate not in (8000, 16000):
        return None

    mode = "wb" if sample_rate == 16000 else "nb"
    clean_np = clean.detach().cpu().numpy()
    denoised_np = denoised.detach().cpu().numpy()

    scores = []
    for c, d in zip(clean_np, denoised_np):
        try:
            score = _pesq(sample_rate, c.astype(np.float64), d.astype(np.float64), mode)
            scores.append(score)
        except Exception:
            # PESQ can fail on near-silent/degenerate clips; skip those.
            continue

    return float(np.mean(scores)) if scores else None


def batch_stoi(clean: torch.Tensor, denoised: torch.Tensor, sample_rate: int) -> float:
    """Average STOI score over a batch. Returns None if pystoi is unavailable."""
    if not _HAS_STOI:
        return None

    clean_np = clean.detach().cpu().numpy()
    denoised_np = denoised.detach().cpu().numpy()

    scores = []
    for c, d in zip(clean_np, denoised_np):
        try:
            score = _stoi(c.astype(np.float64), d.astype(np.float64), sample_rate, extended=False)
            scores.append(score)
        except Exception:
            continue

    return float(np.mean(scores)) if scores else None


def spike_sparsity(model, x_noisy: torch.Tensor, t: torch.Tensor) -> dict:
    """Wrapper around model.spike_rate for convenience/consistency in reports."""
    if hasattr(model, "spike_rate"):
        return model.spike_rate(x_noisy, t)
    return {}
