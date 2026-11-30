import numpy as np
import matplotlib.pyplot as plt
from tensorflow import keras

from common import apply_style, save_figure


apply_style()
fig, axes = plt.subplots(4, 5, figsize=(10, 8), constrained_layout=True)
fig.suptitle("Exemples d'images du jeu de données MNIST", fontsize=16)
fig.patch.set_facecolor("white")

(_, _), (x_test, y_test) = keras.datasets.mnist.load_data()

selected_indices = []
for digit in range(10):
    indices = np.flatnonzero(y_test == digit)[:2]
    assert len(indices) == 2
    selected_indices.append(indices)
    print(f"digit {digit}: indices {indices.tolist()}")

flat_indices = [
    int(selected_indices[digit][sample])
    for sample in range(2)
    for digit in range(10)
]
labels = [digit for sample in range(2) for digit in range(10)]

for ax, index, digit in zip(axes.flat, flat_indices, labels):
    ax.imshow(x_test[index], cmap="gray", vmin=0, vmax=255)
    ax.set_title(str(digit), fontsize=12, pad=3)
    ax.axis("off")
    ax.set_facecolor("white")

save_figure(fig, "mnist_samples.png")
