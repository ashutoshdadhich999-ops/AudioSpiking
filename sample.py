"""
Qualitative demo: loads a trained model, denoises a few test clips
with full iterative reverse diffusion sampling, saves waveform plots
and .wav files (clean / noisy / denoised) for the README or a demo
page. This is the kind of artifact that makes a CV project convincing
-- reviewers can actually listen to before/after audio.

Usage:
    python sample.py --model snn --num_examples 4
"""

import argparse
import os

import matplotlib.pyplot as plt
import soundfile as sf
import torch
from torch.utils.data import DataLoader

from config import cfg
from dataset import build_datasets, denormalize
from diffusion import forward_corrupt, reverse_sample
from model import SpikingConvDenoiser, ANNConvDenoiser


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["snn", "ann"], default="snn")
    parser.add_argument("--num_examples", type=int, default=4)
    parser.add_argument("--out_dir", type=str, default="./results/samples")
    args = parser.parse_args()

    device = torch.device(cfg.device)
    os.makedirs(args.out_dir, exist_ok=True)

    model_cls = SpikingConvDenoiser if args.model == "snn" else ANNConvDenoiser
    model = model_cls().to(device)
    ckpt_path = os.path.join(cfg.checkpoint_dir, f"{args.model}_best.pt")
    ckpt = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    _, _, test_ds = build_datasets(cfg)
    loader = DataLoader(test_ds, batch_size=args.num_examples, shuffle=True)
    x0, wmin, wmax = next(iter(loader))
    x0 = x0.to(device)

    t_val = cfg.diffusion_steps - 1
    t = torch.full((x0.shape[0],), t_val, device=device, dtype=torch.long)
    with torch.no_grad():
        noisy, _ = forward_corrupt(x0, t)
        denoised, trajectory = reverse_sample(model, noisy, start_t=t_val, num_steps=cfg.num_sampling_steps)

    x0_real = denormalize(x0, wmin, wmax).cpu()
    noisy_real = denormalize(noisy, wmin, wmax).cpu()
    denoised_real = denormalize(denoised, wmin, wmax).cpu()

    for i in range(x0.shape[0]):
        fig, axes = plt.subplots(3, 1, figsize=(12, 6), sharex=True, sharey=True)
        axes[0].plot(x0_real[i].numpy())
        axes[0].set_title("Original (clean)")
        axes[1].plot(noisy_real[i].numpy())
        axes[1].set_title("Noisy (diffusion-corrupted)")
        axes[2].plot(denoised_real[i].numpy())
        axes[2].set_title("Denoised (full reverse diffusion sampling)")
        plt.tight_layout()
        fig_path = os.path.join(args.out_dir, f"example_{i}_waveforms.png")
        plt.savefig(fig_path, dpi=120)
        plt.close(fig)

        sf.write(os.path.join(args.out_dir, f"example_{i}_clean.wav"),
                  x0_real[i].numpy(), cfg.sample_rate)
        sf.write(os.path.join(args.out_dir, f"example_{i}_noisy.wav"),
                  noisy_real[i].numpy(), cfg.sample_rate)
        sf.write(os.path.join(args.out_dir, f"example_{i}_denoised.wav"),
                  denoised_real[i].numpy(), cfg.sample_rate)

        print(f"Saved example {i}: plot + 3 wav files -> {args.out_dir}")

    print(f"\nDone. {x0.shape[0]} examples saved to {args.out_dir}")


if __name__ == "__main__":
    main()
