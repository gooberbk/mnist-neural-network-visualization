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
probs = model.predict(image[np.newaxis, ...], verbose=0)[0]
predicted_label = int(np.argmax(probs))
confidence = float(probs[predicted_label])

fig, ax = plt.subplots(figsize=(9, 5))
ax.bar(np.arange(10), probs, color=BLUE_LIGHT, edgecolor=BLUE_EDGE)
ax.bar([true_label], [probs[true_label]], color="#86efac", edgecolor="#15803d", linewidth=2)
ax.bar([predicted_label], [probs[predicted_label]], color="#fdba74", edgecolor="#c2410c", linewidth=2)

ax.text(
    predicted_label,
    probs[predicted_label] + 0.03,
    f"{confidence:.3e}",
    ha="center",
    fontsize=9,
)

ax.set_xticks(np.arange(10))
ax.set_ylim(0, 1.08)
ax.set_xlabel("Digit class", fontsize=11)
ax.set_ylabel("Probability", fontsize=11)
ax.set_title("Softmax output probabilities", fontsize=15)
ax.grid(axis="y", alpha=0.25)

probability_lines = [
    "  ".join(
        f"p{i}={probs[i]:.3e}"
        for i in range(start, min(start + 5, 10))
    )
    for start in (0, 5)
]
info_text = (
    f"MNIST test image index {IMAGE_INDEX}\n"
    f"True label: {true_label}\n"
    f"Predicted label: {predicted_label}\n"
    f"Confidence: {confidence:.6e}\n"
    f"Probability sum: {probs.sum():.6f}\n"
    + "\n".join(probability_lines)
)
ax.text(
    0.02,
    0.98,
    info_text,
    transform=ax.transAxes,
    va="top",
    fontsize=9,
    bbox={"boxstyle": "round,pad=0.4", "facecolor": "white", "edgecolor": "#94a3b8"},
)
ax.text(
    0.98,
    0.02,
    r"$p_i=\frac{e^{z_i}}{\sum_{j=0}^{9}e^{z_j}}$",
    transform=ax.transAxes,
    ha="right",
    fontsize=11,
)

save_figure(fig, "softmax_output.png")
