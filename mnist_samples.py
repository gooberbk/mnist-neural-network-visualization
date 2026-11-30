from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from tensorflow.keras.datasets import mnist


def select_two_examples_per_digit(images, labels):
    """Return the first two genuine examples for each digit 0–9."""
    selected = []

    for digit in range(10):
        indices = np.flatnonzero(labels == digit)[:2]
        if len(indices) != 2:
            raise RuntimeError(
                f"Expected at least two MNIST examples for digit {digit}; "
                f"found {len(indices)}."
            )
        selected.extend((images[index], int(labels[index])) for index in indices)

    return selected


def main():
    # Uses the existing Keras MNIST cache when available.
    # If the dataset is not cached, Keras may try to download it.
    (_, _), (x_test, y_test) = mnist.load_data()

    samples = select_two_examples_per_digit(x_test, y_test)

    fig, axes = plt.subplots(4, 5, figsize=(11, 9))
    fig.patch.set_facecolor("white")

    for ax, (image, label) in zip(axes.flat, samples):
        ax.imshow(image, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
        ax.set_title(f"Étiquette : {label}", fontsize=10, pad=7)
        ax.axis("off")

    fig.suptitle(
        "Exemples réels du jeu de données MNIST",
        fontsize=17,
        fontweight="bold",
        y=0.97,
    )
    fig.text(
        0.5,
        0.925,
        "Ensemble de test — deux exemples pour chacune des classes 0 à 9",
        ha="center",
        fontsize=10,
        color="#555555",
    )

    fig.subplots_adjust(
        left=0.06, right=0.94, bottom=0.06, top=0.88,
        wspace=0.18, hspace=0.38
    )

    output = Path("report/images/mnist_samples.png")
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=240, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    print(f"Created: {output.resolve()}")
    print(f"Samples: {len(samples)} (2 per digit, labels 0–9)")
    print(f"Dataset test shape: {x_test.shape}")


if __name__ == "__main__":
    main()

