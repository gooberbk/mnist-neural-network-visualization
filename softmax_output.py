from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from tensorflow.keras.datasets import mnist

PROJECT_DIR = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_DIR / "mnist_mlp.keras"
OUTPUT_PATH = PROJECT_DIR / "report" / "images" / "softmax_output.png"


def main():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Modèle introuvable : {MODEL_PATH}")

    # Charger le modèle existant, sans réentraînement.
    model = tf.keras.models.load_model(MODEL_PATH)

    # Reprendre le même exemple que pour forward_propagation.png.
    (_, _), (x_test, y_test) = mnist.load_data()
    sample_index = 0

    image = x_test[sample_index]
    true_label = int(y_test[sample_index])

    x = image.astype("float32") / 255.0
    x = np.expand_dims(x, axis=0)

    probabilities = model.predict(x, verbose=0)[0]
    probabilities = np.asarray(probabilities).reshape(-1)

    if probabilities.size != 10:
        raise RuntimeError("La sortie Softmax doit contenir 10 probabilités.")

    if not np.isclose(probabilities.sum(), 1.0, atol=1e-5):
        raise RuntimeError("La somme des probabilités n'est pas égale à 1.")

    predicted_label = int(np.argmax(probabilities))
    confidence = float(probabilities[predicted_label])

    # Création de l'illustration.
    fig, (ax_image, ax_chart) = plt.subplots(
        1, 2, figsize=(13, 6),
        gridspec_kw={"width_ratios": [1, 2]}
    )

    fig.suptitle(
        "Sortie Softmax — classification d'un chiffre MNIST",
        fontsize=16,
        fontweight="bold"
    )

    ax_image.imshow(image, cmap="gray", vmin=0, vmax=255)
    ax_image.set_title(f"Image d'entrée\nVrai chiffre : {true_label}")
    ax_image.axis("off")

    digits = np.arange(10)
    bars = ax_chart.bar(digits, probabilities)

    bars[predicted_label].set_edgecolor("black")
    bars[predicted_label].set_linewidth(2.5)

    ax_chart.set_xticks(digits)
    ax_chart.set_xticklabels([str(d) for d in digits])
    ax_chart.set_xlabel("Chiffre")
    ax_chart.set_ylabel("Probabilité")
    ax_chart.set_ylim(0, 1.12)
    ax_chart.set_title("Probabilité attribuée à chaque classe")
    ax_chart.grid(axis="y", alpha=0.25)

    for digit, probability in enumerate(probabilities):
        ax_chart.text(
            digit, probability + 0.015,
            f"{probability:.1%}",
            ha="center", va="bottom", fontsize=8
        )

    fig.text(
        0.5, 0.02,
        f"Prédiction : {predicted_label} | "
        f"Confiance : {confidence:.2%} | "
        f"Vraie classe : {true_label} | "
        f"Somme : {probabilities.sum():.4f}",
        ha="center", fontsize=10
    )

    fig.tight_layout(rect=[0, 0.07, 1, 0.92])

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT_PATH, dpi=220, bbox_inches="tight")
    plt.close(fig)

    print(f"Created: {OUTPUT_PATH}")
    print(f"True label: {true_label}")
    print(f"Predicted label: {predicted_label}")
    print(f"Confidence: {confidence:.4f}")
    print(f"Sum of probabilities: {probabilities.sum():.6f}")
    print("Probabilities:")
    for digit, probability in enumerate(probabilities):
        print(f"  {digit}: {probability:.6f}")


if __name__ == "__main__":
    main()
