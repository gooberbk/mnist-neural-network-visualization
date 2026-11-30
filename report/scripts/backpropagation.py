import matplotlib.pyplot as plt

from common import apply_style, save_figure, box, arrow, BLUE, RED, GRAY


apply_style()
fig, ax = plt.subplots(figsize=(15, 8))
ax.set_xlim(0, 16)
ax.set_ylim(-1, 6)
ax.axis("off")
ax.set_title("Backpropagation through the MNIST MLP", fontsize=16, pad=18)

xs = [1.6, 5.0, 8.4, 11.8, 14.7]
widths = [1.7, 1.8, 1.8, 1.8, 2.0]
y = 4.8
height = 1.2

nodes = [
    "Input\n$x$\n784 values",
    "Hidden 1\n$a_1$\n128 units\nReLU",
    "Hidden 2\n$a_2$\n64 units\nReLU",
    "Output\n$\\hat{y}$\n10 probabilities\nsoftmax",
    "Loss\n$L=-\\log(p_{true})$",
]
colors = [
    ("#e2e8f0", "#475569"),
    ("#dbeafe", "#1d4ed8"),
    ("#dbeafe", "#1d4ed8"),
    ("#fef3c7", "#b45309"),
    ("#fee2e2", "#b91c1c"),
]

for x, width, label, (facecolor, edgecolor) in zip(xs, widths, nodes, colors):
    box(ax, x, y, width, height, label, facecolor, edgecolor, fontsize=10, bold=True)

forward_labels = [
    ("$W_1,b_1$", "ReLU"),
    ("$W_2,b_2$", "ReLU"),
    ("$W_3,b_3$", "softmax"),
]
for i in range(4):
    start = xs[i] + widths[i] / 2 + 0.05
    end = xs[i + 1] - widths[i + 1] / 2 - 0.05
    arrow(ax, (start, y), (end, y), color=BLUE, linewidth=2.0)
    mid = (start + end) / 2
    if i < 3:
        ax.text(mid, y + 0.38, forward_labels[i][0], ha="center", fontsize=10, color="#1e3a8a")
        ax.text(mid, y - 0.38, forward_labels[i][1], ha="center", fontsize=10, color="#334155")
        ax.text(
            mid,
            y - 0.72,
            f"$\\partial L/\\partial W_{{{i + 1}}},\\partial L/\\partial b_{{{i + 1}}}$",
            ha="center",
            fontsize=8,
            color=RED,
        )
    else:
        ax.text(mid, y + 0.38, "$p_{true}$", ha="center", fontsize=10, color="#1e3a8a")

backward_y = 3.3
backward_pairs = [(4, 3), (3, 2), (2, 1), (1, 0)]
backward_labels = [
    "$\\partial L/\\partial \\hat{y}$",
    "$\\partial L/\\partial a_2$",
    "$\\partial L/\\partial a_1$",
    "$\\partial L/\\partial x$",
]
for (right, left), label in zip(backward_pairs, backward_labels):
    arrow(
        ax,
        (xs[right] - widths[right] / 2 - 0.05, backward_y),
        (xs[left] + widths[left] / 2 + 0.05, backward_y),
        color=RED,
        linewidth=1.8,
        linestyle="--",
    )
    mid = ((xs[right] - widths[right] / 2) + (xs[left] + widths[left] / 2)) / 2
    ax.text(mid, backward_y + 0.32, label, ha="center", fontsize=9, color=RED)

arrow(
    ax,
    (xs[4] - widths[4] / 2 - 0.05, y - height / 2 - 0.05),
    (xs[4] - widths[4] / 2 - 0.05, backward_y),
    color=RED,
    linewidth=1.5,
    linestyle="--",
)
arrow(
    ax,
    (xs[0] + widths[0] / 2 + 0.05, backward_y),
    (xs[0] + widths[0] / 2 + 0.05, y - height / 2 - 0.05),
    color=RED,
    linewidth=1.5,
    linestyle="--",
)

ax.text(
    0.5,
    -0.03,
    "Blue: forward pass     Red dashed: backward gradient flow",
    ha="center",
    fontsize=11,
    color="#334155",
)
ax.text(
    0.5,
    -0.10,
    "Conceptual diagram using the dimensions of mnist_mlp.keras; no numerical gradient values are shown.",
    ha="center",
    fontsize=10,
    color="#64748b",
)

save_figure(fig, "backpropagation.png")
