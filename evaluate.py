"""
Evaluation script: computes MSE, SI-SNR, PESQ, STOI and spike sparsity
on the test set, for both single-step denoising and full iterative
reverse-diffusion sampling. Also supports side-by-side SNN vs ANN
comparison if both checkpoints exist.

Usage:
    python evaluate.py --model snn
    python evaluate.py --model snn --compare_ann   # also evaluates ann_best.pt if present
"""

import argparse
import json
import os

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from config import cfg
from dataset import build_datasets, denormalize
from diffusion import forward_corrupt, reverse_sample
from model import SpikingConvDenoiser, ANNConvDenoiser, count_params
from metrics import si_snr, snr_db, batch_pesq, batch_stoi, spike_sparsity


def load_model(model_type, device):
    model_cls = SpikingConvDenoiser if model_type == "snn" else ANNConvDenoiser
    model = model_cls().to(device)
    ckpt_path = os.path.join(cfg.checkpoint_dir, f"{model_type}_best.pt")
    if not os.path.exists(ckpt_path):
        return None
    ckpt = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model


@torch.no_grad()
def evaluate_model(model, model_type, test_loader, device, use_reverse_diffusion=True):
    total_mse_noisy = 0.0
    total_mse_denoised = 0.0
    total_snr_noisy = 0.0
    total_snr_denoised = 0.0
    total_sisnr_denoised = 0.0
    pesq_scores, stoi_scores = [], []
    spike_rates_accum = {}
    n_batches = 0

    for x0, wmin, wmax in test_loader:
        x0 = x0.to(device)
        # Corrupt at a moderate timestep to simulate a realistic noisy recording
        t_val = cfg.diffusion_steps // 2
        t_mid = torch.full((x0.shape[0],), t_val, device=device, dtype=torch.long)
        noisy, _ = forward_corrupt(x0, t_mid)

        if use_reverse_diffusion:
            denoised, _ = reverse_sample(model, noisy, start_t=t_val, num_steps=cfg.num_sampling_steps)
        else:
            pred_noise = model(noisy, t_mid)
            denoised = torch.clamp(noisy - pred_noise, 0.0, 1.0)

        total_mse_noisy += F.mse_loss(noisy, x0).item()
        total_mse_denoised += F.mse_loss(denoised, x0).item()
        total_snr_noisy += snr_db(noisy, x0).mean().item()
        total_snr_denoised += snr_db(denoised, x0).mean().item()
        total_sisnr_denoised += si_snr(denoised, x0).mean().item()

        # De-normalize back to real amplitude for perceptual metrics
        x0_real = denormalize(x0, wmin, wmax)
        denoised_real = denormalize(denoised, wmin, wmax)

        p = batch_pesq(x0_real, denoised_real, cfg.sample_rate)
        s = batch_stoi(x0_real, denoised_real, cfg.sample_rate)
        if p is not None:
            pesq_scores.append(p)
        if s is not None:
            stoi_scores.append(s)

        if hasattr(model, "spike_rate"):
            rates = spike_sparsity(model, noisy, t_mid)
            for k, v in rates.items():
                spike_rates_accum[k] = spike_rates_accum.get(k, 0.0) + v

        n_batches += 1

    results = {
        "model_type": model_type,
        "params": count_params(model),
        "mse_noisy": total_mse_noisy / n_batches,
        "mse_denoised": total_mse_denoised / n_batches,
        "snr_noisy_db": total_snr_noisy / n_batches,
        "snr_denoised_db": total_snr_denoised / n_batches,
        "si_snr_denoised_db": total_sisnr_denoised / n_batches,
        "pesq": sum(pesq_scores) / len(pesq_scores) if pesq_scores else None,
        "stoi": sum(stoi_scores) / len(stoi_scores) if stoi_scores else None,
        "spike_rates": {k: v / n_batches for k, v in spike_rates_accum.items()} or None,
        "used_reverse_diffusion": use_reverse_diffusion,
    }
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["snn", "ann"], default="snn")
    parser.add_argument("--compare_ann", action="store_true",
                         help="Also evaluate ann_best.pt if it exists, for a side-by-side table.")
    parser.add_argument("--single_step", action="store_true",
                         help="Use single-step denoising instead of full reverse diffusion sampling.")
    args = parser.parse_args()

    device = torch.device(cfg.device)
    print(f"Using device: {device}")

    print("Loading test set...")
    _, _, test_ds = build_datasets(cfg)
    test_loader = DataLoader(test_ds, batch_size=cfg.batch_size, shuffle=False, num_workers=0)

    all_results = {}

    model = load_model(args.model, device)
    if model is None:
        print(f"No checkpoint found for '{args.model}'. Train it first with train.py.")
        return

    print(f"\nEvaluating {args.model}...")
    results = evaluate_model(model, args.model, test_loader, device,
                              use_reverse_diffusion=not args.single_step)
    all_results[args.model] = results

    if args.compare_ann and args.model != "ann":
        ann_model = load_model("ann", device)
        if ann_model is not None:
            print("Evaluating ann (baseline)...")
            ann_results = evaluate_model(ann_model, "ann", test_loader, device,
                                          use_reverse_diffusion=not args.single_step)
            all_results["ann"] = ann_results
        else:
            print("No ANN checkpoint found; skipping comparison. Run `python train.py --model ann` first.")

    print("\n===== RESULTS =====")
    for name, r in all_results.items():
        print(f"\n-- {name.upper()} --")
        for k, v in r.items():
            print(f"  {k}: {v}")

    os.makedirs(cfg.results_dir, exist_ok=True)
    out_path = os.path.join(cfg.results_dir, "evaluation_results.json")
    with open(out_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nSaved results to {out_path}")


if __name__ == "__main__":
    main()
