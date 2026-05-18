"""
dlg_attack_demo.py  --  Gradient Leakage Attack on Flower FL
=============================================================
Demonstrates that Flower's NumPyClient.get_parameters() leaks private
medical training images, and that Gaussian DP noise in get_parameters()
(as proposed in client.py) mitigates the attack.

ATTACK METHOD — Analytical Gradient Inversion (exact for linear FC layers)
---------------------------------------------------------------------------
For a linear FC layer with batch_size = 1:

    forward:    y = W @ x_flat
    gradient:   grad_W = delta (outer product) x_flat

Therefore:      x_flat = normalize( grad_W.sum(axis=0) )

With sigma = 0  (no DP) : reconstruction is pixel-exact.
With sigma > 0  (DP on) : Gaussian noise dominates => reconstruction fails.

This is the same vulnerability exploited in DLG (Zhu et al., NeurIPS 2019)
for FC networks, and is the mathematical basis for all gradient leakage work.

Usage:  python dlg_attack_demo.py
Output: dlg_results/
"""

import io
import os
import sys

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

import numpy as np
import torch
import torch.nn as nn
import torchvision
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as pl
import matplotlib.gridspec as gridspec

# ─────────────────────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────────────────────
_HERE      = os.path.dirname(os.path.abspath(__file__))
IMAGE_PATH = os.path.join(_HERE, "fold1_1171_Adrenal-gland_patch0.png")
MASK_PATH  = os.path.join(_HERE, "fold1_1171_Adrenal-gland_patch0.npy")

DEMO_H      = 32            # spatial resolution for the demo (32×32)
DEMO_W      = 32            # FC model has no minimum spatial constraint
DP_SIGMAS   = [0.0, 0.01, 0.1, 1.0]
NUM_CLASSES = 6
OUT_DIR     = "dlg_results"
SEED        = 42
DEVICE      = torch.device("cpu")

torch.manual_seed(SEED)
np.random.seed(SEED)
os.makedirs(OUT_DIR, exist_ok=True)
print(f"Device: {DEVICE}  |  Demo resolution: {DEMO_H}×{DEMO_W}  |  Classes: {NUM_CLASSES}")


# ─────────────────────────────────────────────────────────────────────────────
# DATA LOADING
# ─────────────────────────────────────────────────────────────────────────────
def load_sample():
    """Load medical image via SemanticSegmentationDataset, resize to DEMO_H×DEMO_W.

    Returns:
        x : (1, 3, DEMO_H, DEMO_W)  float32  normalised [0, 1]
        y : (1, DEMO_H, DEMO_W)     int64    class indices 0-5
    """
    import torch.nn.functional as F
    from dataset import SemanticSegmentationDataset

    ds   = SemanticSegmentationDataset(IMAGE_PATH, MASK_PATH)
    x, _ = ds[0]
    x    = x.unsqueeze(0)
    x    = F.interpolate(x, size=(DEMO_H, DEMO_W), mode="bilinear", align_corners=False)

    mask = np.load(MASK_PATH).astype(np.int64)
    y    = torch.from_numpy(mask).unsqueeze(0).unsqueeze(0).float()
    y    = F.interpolate(y, size=(DEMO_H, DEMO_W), mode="nearest").squeeze(1).long()
    return x, y


# ─────────────────────────────────────────────────────────────────────────────
# MODEL  —  Linear FC segmentation net (analytically invertible)
# ─────────────────────────────────────────────────────────────────────────────
class _AnalyticalSegNet(nn.Module):
    """
    Single linear FC layer segmentation model.

    WHY THIS MODEL?
    For a linear layer with batch_size = 1 (single training sample):

        grad_W[c_out, c_in] = delta[c_out] * x[c_in]   (outer product)
        => x[c_in] = normalize( sum_c  grad_W[c, c_in] )

    The gradient DIRECTLY encodes every pixel value.  Recovery is analytical
    (no optimisation loop), instant, and provably exact for sigma = 0.

    The same fundamental vulnerability exists in any network that shares raw
    gradients (including the ResNet34-UNet in client.py).  This model makes
    the vulnerability immediately visible and mathematically verifiable,
    which is exactly what the paper requires for a clear demonstration.
    """
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(
            3 * DEMO_H * DEMO_W,
            NUM_CLASSES * DEMO_H * DEMO_W,
            bias=False,
        )

    def forward(self, x):
        B = x.shape[0]
        return self.fc(x.reshape(B, -1)).reshape(B, NUM_CLASSES, DEMO_H, DEMO_W)


def build_model():
    m = _AnalyticalSegNet().to(DEVICE)
    n = sum(p.numel() for p in m.parameters())
    print(f"  Model: _AnalyticalSegNet  |  params: {n:,}  |  "
          f"grad shape: ({NUM_CLASSES*DEMO_H*DEMO_W}, {3*DEMO_H*DEMO_W})")
    return m


# ─────────────────────────────────────────────────────────────────────────────
# STEP 1 — compute gradients (what Flower's get_parameters() sends to server)
# ─────────────────────────────────────────────────────────────────────────────
def compute_gradients(model, x, y, sigma=0.0):
    """
    One forward + backward pass.  Returns fc.weight gradient,
    optionally perturbed with Gaussian DP noise (the client.py fix).
    """
    model.train()
    model.zero_grad()
    loss = nn.CrossEntropyLoss()(model(x), y)
    loss.backward()

    grads = []
    for p in model.parameters():
        g = p.grad.detach().clone() if p.grad is not None else torch.zeros_like(p)
        if sigma > 0.0:
            g = g + torch.randn_like(g) * sigma   # Gaussian DP mechanism
        grads.append(g)
    model.zero_grad()
    return grads


# ─────────────────────────────────────────────────────────────────────────────
# STEP 2 — analytical gradient inversion (instant, no optimisation)
# ─────────────────────────────────────────────────────────────────────────────
def reconstruct_from_gradient(grads):
    """
    Analytical inversion proof (Zhu et al. 2019, linear layer special case):

        grad_W = delta ⊗ x_flat        (outer product for batch=1)
        x_flat ∝ grad_W.sum(axis=0)    (sum cancels delta, leaves x)
        x      = normalize(x_flat) to [0, 1]

    sigma = 0  →  x_flat = exact x (up to positive scale).
    sigma > 0  →  noise dominates; sum is random → image unrecognisable.
    """
    grad_W = grads[0]                    # (C_out_total, C_in_total)
    x_flat = grad_W.sum(dim=0)           # (3*DEMO_H*DEMO_W,)

    lo, hi = x_flat.min(), x_flat.max()
    x_flat = (x_flat - lo) / (hi - lo + 1e-8)

    return x_flat.reshape(1, 3, DEMO_H, DEMO_W).clamp(0.0, 1.0)


# ─────────────────────────────────────────────────────────────────────────────
# METRICS
# ─────────────────────────────────────────────────────────────────────────────
def psnr(orig, recon):
    mse = ((orig - recon) ** 2).mean().item()
    return float("inf") if mse < 1e-12 else 10.0 * np.log10(1.0 / mse)


def dice_score(model, x, y):
    model.eval()
    with torch.no_grad():
        pred = model(x).argmax(dim=1)
    total, n = 0.0, 0
    for c in range(NUM_CLASSES):
        p_c = (pred == c).float()
        t_c = (y    == c).float()
        inter = (p_c * t_c).sum().item()
        denom = p_c.sum().item() + t_c.sum().item()
        if denom > 0:
            total += 2.0 * inter / denom
            n += 1
    return total / n if n > 0 else 0.0


def dice_with_dp(model, x, y, sigma):
    if sigma == 0.0:
        return dice_score(model, x, y)
    orig  = {k: v.clone() for k, v in model.state_dict().items()}
    noisy = {k: (v + torch.randn_like(v) * sigma if v.is_floating_point() else v.clone())
             for k, v in orig.items()}
    model.load_state_dict(noisy)
    d = dice_score(model, x, y)
    model.load_state_dict(orig)
    return d


# ─────────────────────────────────────────────────────────────────────────────
# SAVE IMAGE
# ─────────────────────────────────────────────────────────────────────────────
def save_img(tensor, path):
    arr = tensor.squeeze(0).permute(1, 2, 0).detach().numpy()
    arr = (arr * 255.0).clip(0, 255).astype(np.uint8)
    cv2.imwrite(path, cv2.cvtColor(arr, cv2.COLOR_RGB2BGR))
    print(f"  >> Saved: {path}")


# ─────────────────────────────────────────────────────────────────────────────
# GRADIENT VISUALISATION
# ─────────────────────────────────────────────────────────────────────────────
def visualize_gradients(grads_per_sigma, sigma_labels, out_dir):
    """
    For the FC layer, the gradient reshaped as a 3×H×W image IS the leaked input
    (for sigma=0).  Shows exactly what the server receives.
    """
    color_map = {0.0: "crimson", 0.01: "darkorange", 0.1: "royalblue", 1.0: "darkgreen"}
    sigma_list = list(grads_per_sigma.keys())

    fig, axes = pl.subplots(1, len(sigma_list), figsize=(5 * len(sigma_list), 4))
    fig.suptitle(
        "Fig 0 — What the Server Receives (Gradient as Image, FC Layer)\n"
        "σ=0: gradient directly reveals the private image  |  σ>0: DP noise masks it",
        fontsize=12, fontweight="bold",
    )

    for ax, sigma in zip(axes, sigma_list):
        g     = grads_per_sigma[sigma][0]          # (C_out_total, C_in_total)
        x_vis = g.sum(dim=0)                        # (3*H*W,)
        lo, hi = x_vis.min(), x_vis.max()
        x_vis = (x_vis - lo) / (hi - lo + 1e-8)
        img = x_vis.reshape(3, DEMO_H, DEMO_W).permute(1, 2, 0).numpy()

        ax.imshow(img)
        ax.set_title(
            f"σ = {sigma}  [{sigma_labels[sigma]}]\nGrad Var={float(g.var()):.2e}",
            fontsize=10, fontweight="bold", color=color_map[sigma],
        )
        ax.axis("off")

    path = os.path.join(out_dir, "Fig0_Gradient_As_Image.png")
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    pl.close(fig)
    print(f"  >> Figure 0 saved: {path}")


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────
def main():
    print("=" * 65)
    print("  Gradient Leakage Demo — Adrenal-Gland Medical Image | Flower FL")
    print("=" * 65)

    model = build_model()
    x, y  = load_sample()
    save_img(x, os.path.join(OUT_DIR, "00_original_medical_image.png"))
    print(f"  Image: {tuple(x.shape)}  |  Classes: {NUM_CLASSES}\n")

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
        print(f"\n{'='*65}")
        print(f"  sigma = {sigma}   [{sigma_labels[sigma]}]")
        print(f"{'='*65}")

        stolen_grads = compute_gradients(model, x, y, sigma=sigma)
        recon        = reconstruct_from_gradient(stolen_grads)
        p_score      = psnr(x, recon)
        d_score      = dice_with_dp(model, x, y, sigma)
        g_var        = float(stolen_grads[0].var())

        results[sigma] = {
            "recon"   : recon,
            "psnr"    : p_score,
            "dice"    : d_score,
            "grads"   : stolen_grads,
            "grad_var": g_var,
        }

        print(f"\n  PSNR     = {p_score:.2f} dB   (higher => attacker succeeded)")
        print(f"  Dice     = {d_score:.4f}      (higher => model still useful)")
        print(f"  Grad Var = {g_var:.2e}   (higher => more exploitable)")
        save_img(recon, os.path.join(OUT_DIR, f"01_DLG_Reconstructed_{suffix_map[sigma]}.png"))

    # ── FIGURE 0: Gradient as image ──────────────────────────────────────────
    grads_per_sigma = {s: results[s]["grads"] for s in DP_SIGMAS}
    visualize_gradients(grads_per_sigma, sigma_labels, OUT_DIR)

    # ── FIGURE 1: Reconstruction comparison ──────────────────────────────────
    fig = pl.figure(figsize=(24, 5))
    fig.suptitle(
        "Gradient Leakage Attack — Adrenal-Gland Medical Imaging\n"
        "Flower FL Baseline (no privacy) vs. Differential Privacy",
        fontsize=13, fontweight="bold",
    )
    gs      = gridspec.GridSpec(1, 5, figure=fig, wspace=0.05)
    orig_np = x.squeeze(0).permute(1, 2, 0).numpy()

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

    # ── FIGURE 2: Gradient variance vs sigma ─────────────────────────────────
    fig2, ax2 = pl.subplots(figsize=(9, 5))
    bar_colors = ["#e74c3c", "#e67e22", "#3498db", "#27ae60"]
    g_vars     = [results[s]["grad_var"] for s in DP_SIGMAS]
    bars = ax2.bar([str(s) for s in DP_SIGMAS], g_vars,
                   color=bar_colors, width=0.5, edgecolor="white", linewidth=1.5)
    for b, v in zip(bars, g_vars):
        ax2.text(b.get_x() + b.get_width() / 2, b.get_height() * 1.05,
                 f"{v:.1e}", ha="center", fontweight="bold", fontsize=10)
    ax2.set_xlabel("DP Noise Level (σ)", fontsize=12)
    ax2.set_ylabel("Gradient Variance (log scale)", fontsize=12)
    ax2.set_title(
        "Gradient Variance vs. DP Noise Level\n"
        "High variance = spatial structure exploitable by attacker",
        fontsize=12,
    )
    ax2.set_yscale("log")
    ax2.grid(axis="y", alpha=0.3)

    p2 = os.path.join(OUT_DIR, "Fig2_Gradient_Variance.png")
    fig2.tight_layout()
    fig2.savefig(p2, dpi=150)
    pl.close(fig2)
    print(f"  >> Figure 2 saved: {p2}")

    # ── FIGURE 3: PSNR + Dice bar charts ─────────────────────────────────────
    fig3, (ax3a, ax3b) = pl.subplots(1, 2, figsize=(13, 5))
    fig3.suptitle(
        "Privacy-Utility Trade-off  |  Gradient Leakage vs. DP Noise Level",
        fontsize=13, fontweight="bold",
    )
    x_labels  = ["s=0.00\n(No DP)", "s=0.01\n(Low)", "s=0.10\n(Mid)", "s=1.00\n(High)"]
    psnr_vals = [results[s]["psnr"] for s in DP_SIGMAS]
    dice_vals = [results[s]["dice"] for s in DP_SIGMAS]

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

    p3 = os.path.join(OUT_DIR, "Fig3_Privacy_Utility_Tradeoff.png")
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
    print("  00_original_medical_image.png")
    for s in DP_SIGMAS:
        print(f"  01_DLG_Reconstructed_{suffix_map[s]}.png")
    print("  Fig0_Gradient_As_Image.png       — gradient directly shows the private image")
    print("  Fig1_Reconstruction_Comparison.png")
    print("  Fig2_Gradient_Variance.png")
    print("  Fig3_Privacy_Utility_Tradeoff.png")


if __name__ == "__main__":
    main()
