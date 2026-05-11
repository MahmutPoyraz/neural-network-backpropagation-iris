# =============================================================
# Neural Network Training Visualizations
# =============================================================
# Author  : Mahmut Poyraz
# File    : visualize.py
# Usage   : python visualize.py
# Requires: matplotlib, numpy
#
# Reads:
#   - training_log.txt  (produced by main.py)
#   - weights.json      (produced by main.py)
#
# Generates 6 figures:
#   1. training_curves.png     — Loss & accuracy over epochs
#   2. loss_zoom.png           — Zoomed loss (epoch 50 onwards)
#   3. accuracy_stages.png     — Accuracy at key epochs
#   4. confusion_matrix.png    — Prediction vs ground truth
#   5. network_architecture.png — Visual diagram of the ANN
#   6. weight_distribution.png — Weight histograms before/after
# =============================================================

import math
import json
import random
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import ListedColormap

# ─────────────────────────────────────────────────────────────
# STYLE
# ─────────────────────────────────────────────────────────────

BG      = "#0F1B2D"
AXES_BG = "#111F33"
GRID    = "#1E3A5F"
TEXT    = "#CBD5E1"
BLUE    = "#3B82F6"
GREEN   = "#10B981"
ORANGE  = "#F59E0B"
PURPLE  = "#8B5CF6"
RED     = "#EF4444"

CLASS_COLORS = [BLUE, GREEN, ORANGE]
CLASS_NAMES  = ["Iris-setosa", "Iris-versicolor", "Iris-virginica"]

def style(fig, axes):
    fig.patch.set_facecolor(BG)
    for ax in axes:
        ax.set_facecolor(AXES_BG)
        ax.tick_params(colors=TEXT, labelsize=9)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["bottom"].set_color(GRID)
        ax.spines["left"].set_color(GRID)
        ax.grid(True, color=GRID, linewidth=0.5, linestyle="--", alpha=0.6)
        for lbl in ax.get_xticklabels() + ax.get_yticklabels():
            lbl.set_color(TEXT)

def save(fig, name):
    fig.savefig(name, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"  Saved: {name}")

# ─────────────────────────────────────────────────────────────
# NETWORK CONFIG (must match main.py)
# ─────────────────────────────────────────────────────────────

STUDENT_ID   = "230206007"
DIGIT_SUM    = sum(int(d) for d in STUDENT_ID)
HIDDEN_SIZE  = 8 + (DIGIT_SUM % 8)
WEIGHT_SCALE = int(STUDENT_ID[-2:]) / 100.0
INPUT_SIZE   = 4
OUTPUT_SIZE  = 3
RANDOM_SEED  = 42

CLASS_MAP = {
    "Iris-setosa":     [1, 0, 0],
    "Iris-versicolor": [0, 1, 0],
    "Iris-virginica":  [0, 0, 1],
}

def sigmoid(x):
    x = max(-500, min(500, x))
    return 1.0 / (1.0 + math.exp(-x))

def forward_pass(X, W1, b1, W2, b2):
    z1 = [sum(X[i]*W1[i][j] for i in range(INPUT_SIZE)) + b1[j]
          for j in range(HIDDEN_SIZE)]
    a1 = [sigmoid(z) for z in z1]
    z2 = [sum(a1[j]*W2[j][k] for j in range(HIDDEN_SIZE)) + b2[k]
          for k in range(OUTPUT_SIZE)]
    a2 = [sigmoid(z) for z in z2]
    return a1, a2

def predict(X, W1, b1, W2, b2):
    _, a2 = forward_pass(X, W1, b1, W2, b2)
    return a2.index(max(a2))

def normalize(X_list):
    mins = [min(r[i] for r in X_list) for i in range(INPUT_SIZE)]
    maxs = [max(r[i] for r in X_list) for i in range(INPUT_SIZE)]
    return [[(r[i]-mins[i])/(maxs[i]-mins[i]) if maxs[i]!=mins[i] else 0.0
              for i in range(INPUT_SIZE)] for r in X_list]

# ─────────────────────────────────────────────────────────────
# LOAD FILES
# ─────────────────────────────────────────────────────────────

def load_log():
    epochs, losses, accs = [], [], []
    with open("training_log.txt", "r") as f:
        next(f)
        for line in f:
            e, l, a = line.strip().split(",")
            epochs.append(int(e))
            losses.append(float(l))
            accs.append(float(a))
    return epochs, losses, accs

def load_weights():
    with open("weights.json", "r") as f:
        w = json.load(f)
    return w["W1"], w["b1"], w["W2"], w["b2"]

def load_dataset():
    import urllib.request
    url = "https://archive.ics.uci.edu/ml/machine-learning-databases/iris/iris.data"
    try:
        resp  = urllib.request.urlopen(url, timeout=10)
        lines = resp.read().decode("utf-8").strip().split("\n")
    except Exception:
        with open("iris.data", "r") as f:
            lines = f.read().strip().split("\n")

    X_raw, Y_raw = [], []
    for line in lines:
        line = line.strip()
        if not line: continue
        p = line.split(",")
        if len(p) != 5: continue
        X_raw.append([float(v) for v in p[:4]])
        Y_raw.append(CLASS_MAP[p[4]])

    X_norm = normalize(X_raw)
    data   = list(zip(X_norm, Y_raw))
    random.seed(RANDOM_SEED)
    random.shuffle(data)
    X_list, Y_list = zip(*data)
    return list(X_list), list(Y_list)

# ─────────────────────────────────────────────────────────────
# FIGURE 1 — Training Curves
# ─────────────────────────────────────────────────────────────

def plot_training_curves(epochs, losses, accs):
    print("[1/6] Training Curves...")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    style(fig, [ax1, ax2])
    fig.suptitle(
        "Training Curves — iris-classifier-from-scratch\n"
        "Architecture: 4 → 12 → 3  |  Student ID: 230206007",
        color=TEXT, fontsize=12, fontweight="bold"
    )

    ax1.plot(epochs, losses, color=BLUE, linewidth=1.5)
    ax1.fill_between(epochs, losses, alpha=0.1, color=BLUE)
    min_l = min(losses)
    min_e = epochs[losses.index(min_l)]
    ax1.axhline(min_l, color=BLUE, linewidth=0.6, linestyle="--", alpha=0.5)
    ax1.annotate(f"Min: {min_l:.4f}", xy=(min_e, min_l),
                 xytext=(min_e + len(epochs)*0.1, min_l + 0.03),
                 color=BLUE, fontsize=8,
                 arrowprops=dict(arrowstyle="->", color=BLUE, lw=1))
    ax1.set_title("Loss per Epoch", color=TEXT, fontsize=11, pad=10)
    ax1.set_xlabel("Epoch", color=TEXT)
    ax1.set_ylabel("Average Loss", color=TEXT)

    ax2.plot(epochs, accs, color=GREEN, linewidth=1.5)
    ax2.fill_between(epochs, accs, alpha=0.1, color=GREEN)
    max_a = max(accs)
    max_e = epochs[accs.index(max_a)]
    ax2.axhline(max_a, color=GREEN, linewidth=0.6, linestyle="--", alpha=0.5)
    ax2.annotate(f"Peak: {max_a:.2f}%", xy=(max_e, max_a),
                 xytext=(max_e + len(epochs)*0.1, max_a - 8),
                 color=GREEN, fontsize=8,
                 arrowprops=dict(arrowstyle="->", color=GREEN, lw=1))
    ax2.set_ylim(0, 108)
    ax2.set_title("Accuracy per Epoch", color=TEXT, fontsize=11, pad=10)
    ax2.set_xlabel("Epoch", color=TEXT)
    ax2.set_ylabel("Accuracy (%)", color=TEXT)

    plt.tight_layout()
    save(fig, "training_curves.png")

# ─────────────────────────────────────────────────────────────
# FIGURE 2 — Loss Zoom
# ─────────────────────────────────────────────────────────────

def plot_loss_zoom(epochs, losses):
    print("[2/6] Loss Zoom...")
    cutoff = 50
    ep = [e for e in epochs if e >= cutoff]
    ls = losses[cutoff-1:]

    fig, ax = plt.subplots(figsize=(10, 5))
    style(fig, [ax])
    fig.suptitle("Loss Convergence (Epoch 50 onwards) — iris-classifier-from-scratch",
                 color=TEXT, fontsize=12, fontweight="bold")

    ax.plot(ep, ls, color=ORANGE, linewidth=1.5, label="Avg Loss")
    ax.fill_between(ep, ls, alpha=0.1, color=ORANGE)
    for e, l in zip(ep, ls):
        if e % 100 == 0:
            ax.scatter(e, l, color=ORANGE, s=40, zorder=5)
            ax.text(e, l + (max(ls)-min(ls))*0.03, f"{l:.4f}",
                    color=TEXT, fontsize=7.5, ha="center")
    ax.set_xlabel("Epoch", color=TEXT)
    ax.set_ylabel("Average Loss", color=TEXT)
    ax.legend(facecolor=AXES_BG, edgecolor=GRID, labelcolor=TEXT, fontsize=9)

    plt.tight_layout()
    save(fig, "loss_zoom.png")

# ─────────────────────────────────────────────────────────────
# FIGURE 3 — Accuracy Milestones
# ─────────────────────────────────────────────────────────────

def plot_accuracy_stages(epochs, losses, accs):
    print("[3/6] Accuracy Milestones...")
    milestones = [m for m in [1, 10, 50, 100, 200, 500] if m <= max(epochs)]
    m_accs = [accs[e-1]   for e in milestones]
    m_loss = [losses[e-1] for e in milestones]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    style(fig, [ax1, ax2])
    fig.suptitle("Accuracy & Loss at Key Epochs — iris-classifier-from-scratch",
                 color=TEXT, fontsize=12, fontweight="bold")

    colors = [RED if a < 50 else ORANGE if a < 90 else GREEN for a in m_accs]
    bars   = ax1.bar([str(m) for m in milestones], m_accs,
                     color=colors, edgecolor="white", linewidth=0.5, width=0.6)
    ax1.set_ylim(0, 115)
    ax1.axhline(max(accs), color=GREEN, linewidth=0.7, linestyle="--", alpha=0.6)
    for bar, acc in zip(bars, m_accs):
        ax1.text(bar.get_x()+bar.get_width()/2, acc+1.5, f"{acc:.1f}%",
                 ha="center", va="bottom", color=TEXT, fontsize=10, fontweight="bold")
    ax1.set_title("Accuracy at Key Epochs", color=TEXT, fontsize=11, pad=10)
    ax1.set_xlabel("Epoch", color=TEXT)
    ax1.set_ylabel("Accuracy (%)", color=TEXT)

    bars2 = ax2.bar([str(m) for m in milestones], m_loss,
                    color=PURPLE, edgecolor="white", linewidth=0.5, alpha=0.85, width=0.6)
    for bar, loss in zip(bars2, m_loss):
        ax2.text(bar.get_x()+bar.get_width()/2, loss + max(m_loss)*0.01, f"{loss:.3f}",
                 ha="center", va="bottom", color=TEXT, fontsize=10, fontweight="bold")
    ax2.set_title("Loss at Key Epochs", color=TEXT, fontsize=11, pad=10)
    ax2.set_xlabel("Epoch", color=TEXT)
    ax2.set_ylabel("Average Loss", color=TEXT)

    plt.tight_layout()
    save(fig, "accuracy_stages.png")

# ─────────────────────────────────────────────────────────────
# FIGURE 4 — Confusion Matrix
# ─────────────────────────────────────────────────────────────

def plot_confusion_matrix(X_list, Y_list, W1, b1, W2, b2):
    print("[4/6] Confusion Matrix...")
    cm = [[0]*3 for _ in range(3)]
    for X, Y in zip(X_list, Y_list):
        cm[Y.index(max(Y))][predict(X, W1, b1, W2, b2)] += 1

    fig, ax = plt.subplots(figsize=(7, 6))
    style(fig, [ax])
    ax.grid(False)

    im = ax.imshow(np.array(cm), interpolation="nearest", cmap=plt.cm.Blues)
    im.set_clim(0, 55)

    short = ["Setosa", "Versicolor", "Virginica"]
    ax.set_xticks(range(3))
    ax.set_yticks(range(3))
    ax.set_xticklabels(short, color=TEXT, fontsize=10)
    ax.set_yticklabels(short, color=TEXT, fontsize=10)
    ax.set_xlabel("Predicted Label", color=TEXT, fontsize=11, labelpad=10)
    ax.set_ylabel("True Label",      color=TEXT, fontsize=11, labelpad=10)
    ax.set_title("Confusion Matrix\niris-classifier-from-scratch",
                 color=TEXT, fontsize=12, fontweight="bold", pad=14)

    total = sum(sum(row) for row in cm)
    for i in range(3):
        for j in range(3):
            val   = cm[i][j]
            pct   = val / sum(cm[i]) * 100 if sum(cm[i]) > 0 else 0
            color = "white" if val > 25 else TEXT
            ax.text(j, i, f"{val}\n({pct:.0f}%)",
                    ha="center", va="center",
                    color=color, fontsize=11, fontweight="bold")

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.ax.tick_params(colors=TEXT, labelsize=8)
    cbar.outline.set_edgecolor(GRID)

    acc = sum(cm[i][i] for i in range(3)) / total * 100
    fig.text(0.5, 0.01,
             f"Overall Accuracy: {acc:.2f}%  |  {int(acc*total/100)}/{total} correct",
             ha="center", color=GREEN, fontsize=10, fontweight="bold")

    plt.tight_layout()
    save(fig, "confusion_matrix.png")

# ─────────────────────────────────────────────────────────────
# FIGURE 5 — Network Architecture
# ─────────────────────────────────────────────────────────────

def plot_network_architecture():
    print("[5/6] Network Architecture...")
    fig, ax = plt.subplots(figsize=(14, 7))
    style(fig, [ax])
    ax.grid(False)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(BG)
    ax.set_title("Network Architecture: 4 → 12 → 3\n"
                 "Student ID: 230206007  |  Hidden = 8 + (20 mod 8) = 12",
                 color=TEXT, fontsize=12, fontweight="bold", pad=14)

    layers = [
        {"n": 4,  "x": 2.0, "color": BLUE,   "label": "Input Layer\n(4 neurons)"},
        {"n": 12, "x": 5.0, "color": GREEN,   "label": "Hidden Layer\n(12 neurons, sigmoid)"},
        {"n": 3,  "x": 8.0, "color": ORANGE,  "label": "Output Layer\n(3 neurons, sigmoid)"},
    ]
    out_labels = ["Setosa\n(1,0,0)", "Versicolor\n(0,1,0)", "Virginica\n(0,0,1)"]
    in_labels  = ["Sepal\nLength", "Sepal\nWidth", "Petal\nLength", "Petal\nWidth"]

    node_positions = []
    for layer in layers:
        n         = layer["n"]
        x         = layer["x"]
        gap       = min(8.0 / (n + 1), 1.1)
        start_y   = 5.0 - (n - 1) * gap / 2
        positions = [(x, start_y + i * gap) for i in range(n)]
        node_positions.append(positions)

        if len(node_positions) > 1:
            for px, py in node_positions[-2]:
                for cx, cy in positions:
                    ax.plot([px, cx], [py, cy],
                            color=GRID, linewidth=0.3, alpha=0.5, zorder=1)

        r = 0.22 if n <= 4 else 0.15
        for idx, (nx, ny) in enumerate(positions):
            ax.add_patch(plt.Circle((nx, ny), r, color=layer["color"],
                                    zorder=3, linewidth=1.2, ec="white", alpha=0.9))
            if layer["n"] == 4:
                ax.text(nx-0.55, ny, in_labels[idx],
                        ha="right", va="center", color=TEXT, fontsize=7)
            if layer["n"] == 3:
                ax.text(nx+0.45, ny, out_labels[idx],
                        ha="left", va="center", color=TEXT, fontsize=7.5)

        ax.text(x, 0.4, layer["label"], ha="center", va="center",
                color=layer["color"], fontsize=9, fontweight="bold")

    patches = [
        mpatches.Patch(color=BLUE,   label="Input  (4)"),
        mpatches.Patch(color=GREEN,  label="Hidden (12)"),
        mpatches.Patch(color=ORANGE, label="Output (3)"),
    ]
    ax.legend(handles=patches, loc="upper right",
              facecolor=AXES_BG, edgecolor=GRID, labelcolor=TEXT, fontsize=9)

    save(fig, "network_architecture.png")

# ─────────────────────────────────────────────────────────────
# FIGURE 6 — Weight Distribution
# ─────────────────────────────────────────────────────────────

def plot_weight_distribution(W1, W2):
    print("[6/6] Weight Distribution...")

    # Initial weights (same seed as main.py)
    random.seed(RANDOM_SEED)
    W1_init = [[random.random()*WEIGHT_SCALE for _ in range(HIDDEN_SIZE)]
               for _ in range(INPUT_SIZE)]
    random.random()  # b1 skip
    W2_init = [[random.random()*WEIGHT_SCALE for _ in range(OUTPUT_SIZE)]
               for _ in range(HIDDEN_SIZE)]

    w1_before = [W1_init[i][j] for i in range(INPUT_SIZE)  for j in range(HIDDEN_SIZE)]
    w2_before = [W2_init[j][k] for j in range(HIDDEN_SIZE) for k in range(OUTPUT_SIZE)]
    w1_after  = [W1[i][j]      for i in range(INPUT_SIZE)  for j in range(HIDDEN_SIZE)]
    w2_after  = [W2[j][k]      for j in range(HIDDEN_SIZE) for k in range(OUTPUT_SIZE)]

    fig, axes = plt.subplots(2, 2, figsize=(12, 7))
    style(fig, axes.flatten())
    fig.suptitle("Weight Distribution — Before vs After Training\n"
                 "Initial scale: random(0,1) × 0.07  |  Student ID: 230206007",
                 color=TEXT, fontsize=12, fontweight="bold")

    data = [
        (axes[0,0], w1_before, BLUE,   "W1 — Before Training (Input → Hidden)"),
        (axes[0,1], w1_after,  GREEN,  "W1 — After Training  (Input → Hidden)"),
        (axes[1,0], w2_before, ORANGE, "W2 — Before Training (Hidden → Output)"),
        (axes[1,1], w2_after,  PURPLE, "W2 — After Training  (Hidden → Output)"),
    ]
    for ax, weights, color, title in data:
        ax.hist(weights, bins=20, color=color, alpha=0.8, edgecolor="white", linewidth=0.4)
        ax.axvline(np.mean(weights), color="white", linewidth=1.2,
                   linestyle="--", label=f"Mean: {np.mean(weights):.3f}")
        ax.set_title(title, color=TEXT, fontsize=10, pad=8)
        ax.set_xlabel("Weight Value", color=TEXT, fontsize=9)
        ax.set_ylabel("Count",        color=TEXT, fontsize=9)
        ax.legend(facecolor=AXES_BG, edgecolor=GRID, labelcolor=TEXT, fontsize=8)

    plt.tight_layout()
    save(fig, "weight_distribution.png")

# ─────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 50)
    print("  Neural Network Visualizer")
    print("  Student ID: 230206007")
    print("=" * 50)

    print("\nLoading files...")
    epochs, losses, accs = load_log()
    W1, b1, W2, b2       = load_weights()
    X_list, Y_list       = load_dataset()
    print(f"  {len(epochs)} epochs | {len(X_list)} samples loaded.")

    print("\nGenerating figures...")
    plot_training_curves(epochs, losses, accs)
    plot_loss_zoom(epochs, losses)
    plot_accuracy_stages(epochs, losses, accs)
    plot_confusion_matrix(X_list, Y_list, W1, b1, W2, b2)
    plot_network_architecture()
    plot_weight_distribution(W1, W2)

    print("\n" + "=" * 50)
    print("  All 6 figures saved.")
    print("=" * 50)