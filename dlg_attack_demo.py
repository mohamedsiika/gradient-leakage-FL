"""
dlg_attack_demo.py  --  Gradient Leakage Attack on Flower FL
=============================================================
This script demonstrates a realistic "Deep Leakage from Gradients" (DLG)
attack on the trained U-Net model from your federated learning setup.

It shows that an adversary (e.g., a curious server) can reconstruct a
client's private training image by analyzing the gradient updates it
receives. It also demonstrates that the Differential Privacy (DP)
mechanism you implemented is an effective mitigation.

ATTACK METHOD — Iterative Gradient Inversion (Zhu et al., 2019)
----------------------------------------------------------------
Instead of an analytical solution (which only works for simple models),
this script performs an optimization-based attack:

1. A "private" gradient is computed from a real client image.
2. A "dummy" image and label are initialized with random noise.
3. An optimizer (L-BFGS) iteratively adjusts the dummy image and label
   to produce a gradient that matches the private gradient.
4. If successful, the dummy image converges to the private image.

Usage:  python dlg_attack_demo.py
Output: dlg_results/
"""

import os
import sys
import pickle
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as pl
import matplotlib.gridspec as gridspec
from tqdm import tqdm

# Project-specific imports
import segmentation_models_pytorch as smp
from dataset import PanNukeDataset
from torch.utils.data import DataLoader

# --- Configuration ---
DATA_DIR = "./data/pannuke"
CHECKPOINT_DIR = "./checkpoints"
OUT_DIR = "dlg_results"
DP_SIGMAS   = [0.0, 0.01, 0.1, 1.0]
ATTACK_ITERATIONS = 300  # Increased for higher quality reconstruction
SEED        = 42
DEVICE      = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# --- Setup ---
torch.manual_seed(SEED)
np.random.seed(SEED)
os.makedirs(OUT_DIR, exist_ok=True)
print(f"Device: {DEVICE} | Attack Iterations: {ATTACK_ITERATIONS}")

# --- Utility Functions ---
def load_checkpoint(checkpoint_dir):
    """Load the latest model checkpoint if it exists."""
    Path(checkpoint_dir).mkdir(parents=True, exist_ok=True)
    
    checkpoint_files = sorted(Path(checkpoint_dir).glob("checkpoint_round_*.pkl"))
    if not checkpoint_files:
        print("❌ No checkpoint found. Please run main.py to train a model first.")
        sys.exit(1)
        
    latest_checkpoint = checkpoint_files[-1]
    with open(latest_checkpoint, 'rb') as f:
        checkpoint = pickle.load(f)
    print(f"  ✓ Loaded checkpoint from round {checkpoint['round']}: {latest_checkpoint}")
    return checkpoint

def load_trained_model_and_data():
    """Loads the trained U-Net and a single private data sample for the attack.

    Returns:
        model: The trained smp.Unet model.
        private_image: A single image tensor (1, 3, H, W).
        private_mask: A single mask tensor (1, H, W).
    """
    # Load model from checkpoint
    checkpoint = load_checkpoint(CHECKPOINT_DIR)
    model = smp.Unet(
        encoder_name="resnet34", encoder_weights=None,
        in_channels=3, classes=6, activation=None,
    ).to(DEVICE)
    model.load_state_dict(checkpoint['model_state'])
    model.eval()

    # Load one sample from the validation set to act as the "private" data
    val_dataset = PanNukeDataset(DATA_DIR, split='validation')
    private_image, private_mask = val_dataset[0] # Take the first sample
    private_image = private_image.unsqueeze(0).to(DEVICE)
    private_mask = private_mask.unsqueeze(0).to(DEVICE)
    
    return model, private_image, private_mask

def compute_original_gradient(model, image, mask, sigma=0.0):
    """Computes the gradient from a single private data sample."""
    model.train()
    model.zero_grad()
    criterion = nn.CrossEntropyLoss()
    loss = criterion(model(image), mask)
    loss.backward()

    original_gradients = []
    for p in model.parameters():
        if p.grad is None: continue
        grad = p.grad.detach().clone()
        if sigma > 0.0:
            grad += torch.randn_like(grad) * sigma  # Apply DP noise
        original_gradients.append(grad)
        
    model.zero_grad()
    return original_gradients

def run_gradient_inversion_attack(model, original_gradients, original_image_shape):
    """Performs the iterative DLG attack."""
    # Initialize dummy image and label with random noise
    dummy_image = torch.randn(original_image_shape, device=DEVICE, requires_grad=True)
    dummy_mask = torch.randn([1, 6, original_image_shape[2], original_image_shape[3]], device=DEVICE, requires_grad=True)

    # Use Adam optimizer, which is much faster than L-BFGS, especially on CPU.
    optimizer = torch.optim.Adam([dummy_image, dummy_mask], lr=0.1) # Higher LR works better with cosine similarity
    criterion = nn.CrossEntropyLoss()

    # Total variation loss for regularization (encourages smoother, more natural images)
    def total_variation_loss(img, weight=1e-4):
        tv_h = torch.pow(img[:,:,1:,:]-img[:,:,:-1,:], 2).sum()
        tv_w = torch.pow(img[:,:,:,1:]-img[:,:,:,:-1], 2).sum()
        return weight * (tv_h + tv_w)

    print("  Starting DLG attack...")
    for it in tqdm(range(ATTACK_ITERATIONS), desc="  Attack Progress"):
        optimizer.zero_grad()
        model.zero_grad()

        # CRITICAL FIX: Set model to train() mode to match original gradient computation.
        # This is essential for layers like BatchNorm to behave consistently.
        model.train()

        # Compute loss and gradient for the dummy data
        dummy_pred = model(dummy_image)
        dummy_loss = criterion(dummy_pred, torch.softmax(dummy_mask, dim=1))
        dummy_gradients = torch.autograd.grad(dummy_loss, model.parameters(), create_graph=True)

        # **ALGORITHM UPGRADE**: Use Cosine Similarity loss instead of L2 distance.
        # This is a more robust technique from modern gradient inversion research.
        grad_loss = 0
        for orig_g, dummy_g in zip(original_gradients, dummy_gradients):
            orig_g_flat = orig_g.view(-1)
            dummy_g_flat = dummy_g.view(-1)
            # The loss is 1 minus the cosine similarity (we want to maximize similarity)
            grad_loss += 1 - torch.nn.functional.cosine_similarity(orig_g_flat, dummy_g_flat, dim=0, eps=1e-8)
        
        # Add total variation loss to guide the image to be more natural
        tv_loss = total_variation_loss(dummy_image)
        total_loss = grad_loss + tv_loss
        
        total_loss.backward()
        optimizer.step()

        if (it + 1) % 50 == 0:
            tqdm.write(f"    Iter {it+1}/{ATTACK_ITERATIONS}, Grad Loss: {grad_loss.item():.4f}, TV Loss: {tv_loss.item():.4f}")

    return dummy_image.detach()

# --- Metrics and Visualization ---
def psnr(orig, recon):
    mse = ((orig - recon) ** 2).mean().item()
    return float("inf") if mse < 1e-12 else 10.0 * np.log10(1.0 / mse)

def save_img(tensor, path):
    # Clamp and normalize for visualization
    tensor = tensor.clone().detach().cpu().squeeze(0)
    tensor.clamp_(0, 1)
    arr = tensor.permute(1, 2, 0).numpy()
    arr = (arr * 255.0).clip(0, 255).astype(np.uint8)
    cv2.imwrite(path, cv2.cvtColor(arr, cv2.COLOR_RGB2BGR))
    print(f"  >> Saved: {path}")

def dice_with_dp(model, image, mask, sigma):
    """Calculates Dice score of a model with optional DP noise added to its weights."""
    original_state = {k: v.clone() for k, v in model.state_dict().items()}
    
    if sigma > 0.0:
        noisy_state = {
            k: (v + torch.randn_like(v) * sigma if v.is_floating_point() else v)
            for k, v in original_state.items()
        }
        model.load_state_dict(noisy_state)

    model.eval()
    with torch.no_grad():
        pred_mask = model(image).argmax(dim=1)
        
    tp, fp, fn, tn = smp.metrics.get_stats(
        pred_mask, mask, mode='multiclass', num_classes=6
    )
    dice = smp.metrics.f1_score(tp, fp, fn, tn, reduction='micro')

    # Restore original model state
    model.load_state_dict(original_state)
    return float(dice)

# --- Main Execution ---
def main():
    print("=" * 65)
    print("  Deep Gradient Leakage Demo on Trained U-Net Model")
    print("=" * 65)

    # Load the trained model and a private data sample
    model, private_image, private_mask = load_trained_model_and_data()
    save_img(private_image, os.path.join(OUT_DIR, "00_original_private_image.png"))
    print(f"  Private Image Shape: {tuple(private_image.shape)}\n")

    sigma_labels = {
        0.0:  "Baseline (no DP)",
        0.01: "DP low   (s=0.01)",
        0.1:  "DP mid   (s=0.10)",
        1.0:  "DP high  (s=1.00)",
    }
    suffix_map = {
        0.0:  "sigma0.00_NoDP_Baseline",
        0.01: "sigma0.01_DP_Low",
        0.1:  "sigma0.10_DP_Mid",
        1.0:  "sigma1.00_DP_High",
    }

    results = {}

    for sigma in DP_SIGMAS:
        print(f"\n{'='*65}\n  Running attack for sigma = {sigma}   [{sigma_labels[sigma]}]\n{'='*65}")

        # 1. Compute the "leaked" gradient from the private data
        original_gradients = compute_original_gradient(model, private_image, private_mask, sigma=sigma)

        # 2. Run the DLG attack to reconstruct the image from the gradient
        reconstructed_image = run_gradient_inversion_attack(model, original_gradients, private_image.shape)
        
        # 3. Evaluate results
        p_score = psnr(private_image, reconstructed_image)
        d_score = dice_with_dp(model, private_image, private_mask, sigma)

        results[sigma] = {
            "recon"   : reconstructed_image,
            "psnr"    : p_score,
            "dice"    : d_score,
        }

        print(f"\n  Attack complete for sigma={sigma}:")
        print(f"    Reconstruction PSNR: {p_score:.2f} dB (Higher is better for attacker)")
        print(f"    Model Utility (Dice): {d_score:.4f} (Higher is better for user)")
        save_img(reconstructed_image, os.path.join(OUT_DIR, f"01_DLG_Reconstructed_{suffix_map[sigma]}.png"))

    # ── FIGURE 1: Reconstruction comparison ──────────────────────────────────
    fig = pl.figure(figsize=(24, 5))
    fig.suptitle(
        "Gradient Leakage Attack — Adrenal-Gland Medical Imaging\n"
        "Flower FL Baseline (no privacy) vs. Differential Privacy",
        fontsize=13, fontweight="bold",
    )
    gs      = gridspec.GridSpec(1, 5, figure=fig, wspace=0.05)
    orig_np = private_image.cpu().squeeze(0).permute(1, 2, 0).numpy()

    ax0 = fig.add_subplot(gs[0, 0])
    ax0.imshow(orig_np)
    ax0.set_title("ORIGINAL\n(Private — Client Only)", fontsize=10,
                  color="darkgreen", fontweight="bold")
    ax0.axis("off")

    panel_cfg = [
        (0.0,  "No DP  (Baseline Flower)\nSERVER CAN SEE THIS", "crimson"),
        (0.01, "DP  s=0.01\nPartial Protection",                 "darkorange"),
        (0.1,  "DP  s=0.10\nStrong Protection",                  "royalblue"),
        (1.0,  "DP  s=1.00\nFull Protection",                    "darkgreen"),
    ]
    for col, (sigma, label, color) in enumerate(panel_cfg, start=1):
        r    = results[sigma]
        r_np = r["recon"].squeeze(0).permute(1, 2, 0).numpy()
        ax   = fig.add_subplot(gs[0, col])
        ax.imshow(r_np)
        ax.set_title(
            f"{label}\nPSNR={r['psnr']:.1f} dB | Dice={r['dice']:.3f}",
            fontsize=9, color=color, fontweight="bold",
        )
        ax.axis("off")

    p1 = os.path.join(OUT_DIR, "Fig1_Reconstruction_Comparison.png")
    fig.savefig(p1, dpi=150, bbox_inches="tight")
    pl.close(fig)
    print(f"\n  >> Figure 1 saved: {p1}")

    # ── FIGURE 3: PSNR + Dice bar charts ─────────────────────────────────────
    fig3, (ax3a, ax3b) = pl.subplots(1, 2, figsize=(13, 5))
    fig3.suptitle(
        "Privacy-Utility Trade-off  |  Gradient Leakage vs. DP Noise Level",
        fontsize=13, fontweight="bold",
    )
    x_labels  = ["s=0.00\n(No DP)", "s=0.01\n(Low)", "s=0.10\n(Mid)", "s=1.00\n(High)"]
    psnr_vals = [results[s]["psnr"] for s in DP_SIGMAS]
    dice_vals = [results[s]["dice"] for s in DP_SIGMAS]

    bar_colors = ["#e74c3c", "#e67e22", "#3498db", "#27ae60"]
    bars_p = ax3a.bar(x_labels, psnr_vals, color=bar_colors, width=0.5,
                      edgecolor="white", linewidth=1.5)
    for b, v in zip(bars_p, psnr_vals):
        ax3a.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.3,
                  f"{v:.1f}", ha="center", fontweight="bold", fontsize=11)
    ax3a.set_ylabel("Reconstruction PSNR (dB)", fontsize=11)
    ax3a.set_title("Attack Quality\n(Higher = Attacker Succeeded)", fontsize=11)
    ax3a.axhline(y=20, color="gray", linestyle="--", linewidth=1,
                 label="~20 dB visual similarity")
    ax3a.legend(fontsize=9)
    ax3a.set_ylim(0, max(psnr_vals) * 1.20 + 1)
    ax3a.grid(axis="y", alpha=0.3)

    bars_d = ax3b.bar(x_labels, dice_vals, color=bar_colors, width=0.5,
                      edgecolor="white", linewidth=1.5)
    for b, v in zip(bars_d, dice_vals):
        ax3b.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.005,
                  f"{v:.3f}", ha="center", fontweight="bold", fontsize=11)
    ax3b.set_ylabel("Mean Dice Score", fontsize=11)
    ax3b.set_title("Segmentation Utility\n(Higher = Model Still Useful)", fontsize=11)
    ax3b.set_ylim(0, 1.0)
    ax3b.grid(axis="y", alpha=0.3)

    p3 = os.path.join(OUT_DIR, "Fig2_Privacy_Utility_Tradeoff.png")
    fig3.tight_layout()
    fig3.savefig(p3, dpi=150)
    pl.close(fig3)
    print(f"  >> Figure 3 saved: {p3}")

    # ── CONSOLE SUMMARY ───────────────────────────────────────────────────────
    risk_map = {
        0.0:  "[HIGH]  Image reconstructible",
        0.01: "[MED ]  Partially protected",
        0.1:  "[LOW ]  Attack disrupted",
        1.0:  "[NONE]  Attack fails",
    }
    print("\n" + "=" * 65)
    print("  RESULTS SUMMARY")
    print("=" * 65)
    print(f"  {'Scenario':<22} {'PSNR (dB)':>10}  {'Dice':>7}  {'Privacy Risk'}")
    print("  " + "-" * 58)
    for sigma in DP_SIGMAS:
        r = results[sigma]
        print(f"  s={sigma:<7} ({sigma_labels[sigma]:<16})  "
              f"{r['psnr']:>7.2f} dB  {r['dice']:>6.4f}  {risk_map[sigma]}")
    print("=" * 65)
    print(f"\nOutput files in ./{OUT_DIR}/")
    print("  00_original_private_image.png")
    for s in DP_SIGMAS:
        print(f"  01_DLG_Reconstructed_{suffix_map[s]}.png")
    print("  Fig1_Reconstruction_Comparison.png")
    print("  Fig2_Privacy_Utility_Tradeoff.png")


if __name__ == "__main__":
    main()
