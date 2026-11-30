from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from tensorflow import keras

from common import apply_style, save_figure, BLUE_LIGHT, BLUE_EDGE


ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = ROOT / "mnist_mlp.keras"
IMAGE_INDEX = 0

apply_style()
model = keras.models.load_model(MODEL_PATH)

(_, _), (x_test, y_test) = keras.datasets.mnist.load_data()
x_test = x_test.astype("float32") / 255.0

image = x_test[IMAGE_INDEX]
true_label = int(y_test[IMAGE_INDEX])

activation_model = keras.Model(
    inputs=model.inputs,
    outputs=[layer.output for layer in model.layers],
)
activations = activation_model.predict(image[np.newaxis, ...], verbose=0)

flat = activations[0][0]
dense1 = activations[1][0]
dense2 = activations[2][0]
probs = activations[3][0]
predicted_label = int(np.argmax(probs))

fig = plt.figure(figsize=(16, 4.8))
gs = fig.add_gridspec(1, 5, width_ratios=[1.0, 1.1, 1.0, 1.0, 1.25], wspace=0.38)
axes = [fig.add_subplot(gs[0, i]) for i in range(5)]

axes[0].imshow(image, cmap="gray", vmin=0, vmax=1)
axes[0].set_title(
    f"Input image\nindex {IMAGE_INDEX}\ntrue={true_label}, pred={predicted_label}",
    fontsize=10,
)
axes[0].axis("off")
axes[0].set_facecolor("white")

im1 = axes[1].imshow(flat.reshape(28, 28), cmap="Blues", aspect="auto", vmin=0, vmax=1)
axes[1].set_title(
    f"Flatten output\nshape (784,)\nmin={flat.min():.3f}, max={flat.max():.3f}",
    fontsize=10,
)
axes[1].axis("off")
fig.colorbar(im1, ax=axes[1], fraction=0.05, pad=0.03)

im2 = axes[2].imshow(dense1.reshape(8, 16), cmap="Blues", aspect="auto")
axes[2].set_title(
    "Dense 128 + ReLU\n"
    f"shape (128,)\nmin={dense1.min():.3f}, max={dense1.max():.3f}\n"
    f"nonzero={np.count_nonzero(dense1)}/128",
    fontsize=10,
)
axes[2].axis("off")
fig.colorbar(im2, ax=axes[2], fraction=0.05, pad=0.03)

im3 = axes[3].imshow(dense2.reshape(8, 8), cmap="Blues", aspect="auto")
axes[3].set_title(
    "Dense 64 + ReLU\n"
    f"shape (64,)\nmin={dense2.min():.3f}, max={dense2.max():.3f}\n"
    f"nonzero={np.count_nonzero(dense2)}/64",
    fontsize=10,
)
axes[3].axis("off")
fig.colorbar(im3, ax=axes[3], fraction=0.05, pad=0.03)

axes[4].bar(np.arange(10), probs, color=BLUE_LIGHT, edgecolor=BLUE_EDGE)
axes[4].bar([true_label], [probs[true_label]], color="#86efac", edgecolor="#15803d", linewidth=2)
axes[4].bar([predicted_label], [probs[predicted_label]], color="#fdba74", edgecolor="#c2410c", linewidth=2)
axes[4].set_xticks(np.arange(10))
axes[4].set_ylim(0, 1.05)
axes[4].set_xlabel("Class", fontsize=10)
axes[4].set_ylabel("Probability", fontsize=10)
axes[4].set_title(
    f"Softmax output\ntrue={true_label}, pred={predicted_label}\n"
    f"confidence={probs[predicted_label]:.4f}",
    fontsize=10,
)

fig.suptitle("Forward propagation through mnist_mlp.keras", fontsize=15, y=1.02)
fig.text(
    0.5,
    -0.01,
    f"Real activations from MNIST test image index {IMAGE_INDEX}.",
    ha="center",
    fontsize=10,
    color="#334155",
)

save_figure(fig, "forward_propagation.png")
