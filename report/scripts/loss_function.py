import numpy as np
import matplotlib.pyplot as plt

from common import apply_style, save_figure, BLUE, RED


apply_style()
p = np.linspace(0.01, 1.0, 500)
loss = -np.log(p)

fig, ax = plt.subplots(figsize=(8, 5))
ax.plot(p, loss, color=BLUE, linewidth=2.5)

for p_value in [1.0, 0.5, 0.1]:
    loss_value = -np.log(p_value)
    ax.plot(p_value, loss_value, "o", color=RED, markersize=6)
    ax.annotate(
        f"p={p_value:g}, L={loss_value:.3f}",
        (p_value, loss_value),
        textcoords="offset points",
        xytext=(8, 8),
        fontsize=10,
    )

ax.set_xlim(0, 1.05)
ax.set_ylim(0, 5)
ax.set_xlabel("True-class probability $p_{true}$", fontsize=11)
ax.set_ylabel("Loss $L$", fontsize=11)
ax.set_title("Sparse categorical cross-entropy", fontsize=15)
ax.grid(alpha=0.25)

ax.text(
    0.03,
    0.95,
    "$L=-\\log(p_{true})$\n\n"
    "Conceptual relationship only;\n"
    "not computed from model outputs.",
    transform=ax.transAxes,
    va="top",
    fontsize=11,
    bbox={"boxstyle": "round,pad=0.4", "facecolor": "white", "edgecolor": "#94a3b8"},
)
ax.text(
    0.97,
    0.05,
    "Lower loss means the model assigns\nhigher probability to the true class.",
    transform=ax.transAxes,
    ha="right",
    va="bottom",
    fontsize=10,
    color="#334155",
)

save_figure(fig, "loss_function.png")
