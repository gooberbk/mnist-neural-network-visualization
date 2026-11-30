import os
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

fig, ax = plt.subplots(figsize=(13, 6.5))
ax.set_xlim(0, 13)
ax.set_ylim(0, 7)
ax.axis("off")

layers = [
    (0.7, "Input", "784 values"),
    (3.2, "Hidden layer 1", "128 neurons"),
    (6.0, "Hidden layer 2", "64 neurons"),
    (8.8, "Output", "10 probabilities"),
    (11.2, "Loss", "Error"),
]

colors = ["#e3f2fd", "#e8eaf6", "#e8eaf6", "#e0f2f1", "#fff3e0"]

for (x, title, subtitle), color in zip(layers, colors):
    box = FancyBboxPatch(
        (x, 3.0), 1.5, 1.25,
        boxstyle="round,pad=0.12",
        facecolor=color, edgecolor="#37474f", linewidth=1.5
    )
    ax.add_patch(box)
    ax.text(x + 0.75, 3.78, title, ha="center", va="center",
            fontsize=10, weight="bold")
    ax.text(x + 0.75, 3.38, subtitle, ha="center", va="center",
            fontsize=9)

# Forward propagation arrows
for i in range(len(layers) - 1):
    x1 = layers[i][0] + 1.5
    x2 = layers[i + 1][0]
    ax.add_patch(FancyArrowPatch(
        (x1, 3.85), (x2, 3.85),
        arrowstyle="->", mutation_scale=15,
        linewidth=2, color="#1976d2"
    ))

ax.text(6.5, 5.25, "FORWARD PASS", ha="center",
        fontsize=13, weight="bold", color="#1976d2")
ax.text(6.5, 4.75, "Compute predictions and loss",
        ha="center", fontsize=10)

# Backward propagation: from loss to earlier layers
backward_positions = [11.2, 8.8, 6.0, 3.2, 0.7]
for i in range(len(backward_positions) - 1):
    x1 = backward_positions[i]
    x2 = backward_positions[i + 1] + 1.5
    ax.add_patch(FancyArrowPatch(
        (x1, 2.55), (x2, 2.55),
        arrowstyle="->", mutation_scale=15,
        linewidth=2, color="#d32f2f"
    ))

ax.text(6.5, 1.65, "BACKWARD PASS — BACKPROPAGATION",
        ha="center", fontsize=13, weight="bold", color="#d32f2f")
ax.text(6.5, 1.15,
        "Calculate gradients using the chain rule",
        ha="center", fontsize=10)

ax.text(6.5, 0.45,
        "Gradients are then used by the optimizer to update weights and biases.",
        ha="center", fontsize=9, style="italic")

plt.tight_layout()
os.makedirs("report/images", exist_ok=True)
output = "report/images/backpropagation.png"
plt.savefig(output, dpi=240, bbox_inches="tight")
plt.close()

print(f"Image created: {os.path.abspath(output)}")
print("Conceptual illustration — no experimental gradients are fabricated.")
