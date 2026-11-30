from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from tensorflow import keras

from common import apply_style, box, arrow, save_figure, GRAY, GREEN


ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = ROOT / "mnist_mlp.keras"

apply_style()
model = keras.models.load_model(MODEL_PATH)

input_shape = model.input_shape[1:]
output_dim = model.output_shape[-1]

nodes = [
    (
        "Input image\n"
        f"{' × '.join(str(dim) for dim in input_shape)}\n"
        f"{int(np.prod(input_shape))} pixels",
        "#e2e8f0",
        "#475569",
    )
]

for layer in model.layers:
    if isinstance(layer, keras.layers.Flatten):
        dim = int(layer.output.shape[-1])
        nodes.append((
            "Flatten\n"
            f"{dim} values\n"
            "0 parameters",
            "#dbeafe",
            "#1d4ed8",
        ))
    elif isinstance(layer, keras.layers.Dense):
        activation = getattr(layer.activation, "__name__", "linear")
        nodes.append((
            f"Dense ({layer.units})\n"
            f"{activation}\n"
            f"{layer.count_params():,} parameters",
            "#dcfce7" if activation == "relu" else "#fef3c7",
            "#15803d" if activation == "relu" else "#b45309",
        ))
    else:
        raise ValueError(f"Unsupported layer type: {type(layer).__name__}")

nodes.append((
    "Output\n"
    f"{output_dim} class probabilities",
    "#ede9fe",
    "#6d28d9",
))

fig, ax = plt.subplots(figsize=(16, 5))
ax.set_xlim(0, 16)
ax.set_ylim(0, 5)
ax.axis("off")
ax.set_title("MLP architecture from mnist_mlp.keras", fontsize=16, pad=18)

xs = np.linspace(1.7, 14.3, len(nodes))
width, height = 1.9, 1.7

for x, (label, facecolor, edgecolor) in zip(xs, nodes):
    box(ax, x, 2.5, width, height, label, facecolor, edgecolor,
        fontsize=10, bold=True)

for i in range(len(nodes) - 1):
    arrow(
        ax,
        (xs[i] + width / 2 + 0.04, 2.5),
        (xs[i + 1] - width / 2 - 0.04, 2.5),
        color=GRAY,
        linewidth=1.8,
    )

fig.text(
    0.5,
    0.03,
    f"Layers inspected from the saved model; total trainable parameters: {model.count_params():,}",
    ha="center",
    fontsize=11,
    color="#334155",
)

save_figure(fig, "mlp_architecture.png")
