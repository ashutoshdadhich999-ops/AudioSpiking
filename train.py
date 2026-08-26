"""
Training script for the Spiking Poisson Diffusion audio denoiser.

Usage:
    python train.py --model snn
    python train.py --model ann          # trains the ANN baseline instead
    python train.py --model snn --epochs 10 --num_train_samples 2000  # quick run

Trains the chosen model to predict the corruption injected by the
forward diffusion process, with a held-out validation set tracked
every epoch (missing from the original notebook) and checkpointing of
the best model by validation loss.
"""

import argparse
import json
import os

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from config import cfg
from dataset import build_datasets
from diffusion import forward_corrupt
from model import SpikingConvDenoiser, ANNConvDenoiser, count_params


def get_model(name: str):
    if name == "snn":
        return SpikingConvDenoiser()
    elif name == "ann":
        return ANNConvDenoiser()
    raise ValueError(f"Unknown model type: {name}")


def run_epoch(model, loader, optimizer, loss_fn, device, train: bool):
    model.train(mode=train)
    total_loss = 0.0
    n_batches = 0

    context = torch.enable_grad() if train else torch.no_grad()
    with context:
        for x0, _, _ in loader:
            x0 = x0.to(device)
            t = torch.randint(0, cfg.diffusion_steps, (x0.shape[0],), device=device)

            noisy, actual_noise = forward_corrupt(x0, t)
            pred_noise = model(noisy, t)
            loss = loss_fn(pred_noise, actual_noise)

            if train:
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
                optimizer.step()

            total_loss += loss.item()
            n_batches += 1

    return total_loss / max(n_batches, 1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["snn", "ann"], default="snn")
    parser.add_argument("--epochs", type=int, default=cfg.epochs)
    parser.add_argument("--batch_size", type=int, default=cfg.batch_size)
    parser.add_argument("--lr", type=float, default=cfg.lr)
    parser.add_argument("--num_train_samples", type=int, default=cfg.num_train_samples)
    args = parser.parse_args()

    cfg.epochs = args.epochs
    cfg.batch_size = args.batch_size
    cfg.lr = args.lr
    cfg.num_train_samples = args.num_train_samples

    torch.manual_seed(cfg.seed)
    os.makedirs(cfg.checkpoint_dir, exist_ok=True)
    os.makedirs(cfg.results_dir, exist_ok=True)

    device = torch.device(cfg.device)
    print(f"Using device: {device}")

    print("Loading dataset...")
    train_ds, val_ds, test_ds = build_datasets(cfg)
    print(f"Train/Val/Test sizes: {len(train_ds)}/{len(val_ds)}/{len(test_ds)}")

    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=cfg.batch_size, shuffle=False, num_workers=0)

    model = get_model(args.model).to(device)
    print(f"Model: {args.model} | Params: {count_params(model):,}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epochs)
    loss_fn = nn.MSELoss()

    history = {"train_loss": [], "val_loss": []}
    best_val_loss = float("inf")
    ckpt_path = os.path.join(cfg.checkpoint_dir, f"{args.model}_best.pt")

    print("\nTraining started...\n")
    for epoch in range(cfg.epochs):
        train_loss = run_epoch(model, train_loader, optimizer, loss_fn, device, train=True)
        val_loss = run_epoch(model, val_loader, optimizer, loss_fn, device, train=False)
        scheduler.step()

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)

        print(f"Epoch {epoch + 1:3d}/{cfg.epochs} "
              f"| Train Loss: {train_loss:.5f} | Val Loss: {val_loss:.5f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save({
                "model_state_dict": model.state_dict(),
                "epoch": epoch,
                "val_loss": val_loss,
                "model_type": args.model,
            }, ckpt_path)

    print(f"\nTraining complete. Best val loss: {best_val_loss:.5f}")
    print(f"Best checkpoint saved to: {ckpt_path}")

    with open(os.path.join(cfg.results_dir, f"{args.model}_history.json"), "w") as f:
        json.dump(history, f, indent=2)


if __name__ == "__main__":
    main()
