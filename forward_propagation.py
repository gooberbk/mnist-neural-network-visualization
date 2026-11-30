from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from tensorflow.keras.datasets import mnist
from tensorflow.keras.models import Model

PROJECT_DIR = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_DIR / "mnist_mlp.keras"
OUTPUT_PATH = PROJECT_DIR / "report" / "images" / "forward_propagation.png"


def main():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Modèle introuvable : {MODEL_PATH}")

    # Charger le modèle existant, sans le réentraîner.
    model = tf.keras.models.load_model(MODEL_PATH)

    dense_layers = [
        layer for layer in model.layers
        if isinstance(layer, tf.keras.layers.Dense)
    ]
    flatten_layers = [
        layer for layer in model.layers
        if isinstance(layer, tf.keras.layers.Flatten)
    ]

    if len(dense_layers) < 3:
        raise RuntimeError("Trois couches Dense sont attendues.")

    # Construire un modèle qui expose les activations intermédiaires.
    selected_layers = []
    if flatten_layers:
        selected_layers.append(flatten_layers[0])
    selected_layers.extend(dense_layers[:3])

    activation_model = Model(
        inputs=model.inputs,
        outputs=[layer.output for layer in selected_layers]
    )

    # Récupérer un exemple réel du jeu de test MNIST.
    (_, _), (x_test, y_test) = mnist.load_data()
    sample_index = 0
    image = x_test[sample_index]
    true_label = int(y_test[sample_index])

    x = image.astype("float32") / 255.0
    x = np.expand_dims(x, axis=0)

    outputs = activation_model.predict(x, verbose=0)

    if flatten_layers:
        flattened = np.asarray(outputs[0]).reshape(-1)
        dense_outputs = outputs[1:]
    else:
        flattened = x.reshape(-1)
        dense_outputs = outputs

    activation_128 = np.asarray(dense_outputs[0]).reshape(-1)
    activation_64 = np.asarray(dense_outputs[1]).reshape(-1)
    probabilities = np.asarray(dense_outputs[2]).reshape(-1)

    if probabilities.size != 10:
        raise RuntimeError(
            f"10 probabilités attendues, {probabilities.size} obtenues."
        )

    predicted_label = int(np.argmax(probabilities))
    confidence = float(probabilities[predicted_label])

    # Visualisation des valeurs réelles calculées par le réseau.
    fig = plt.figure(figsize=(15, 8.5), constrained_layout=True)
    grid = fig.add_gridspec(2, 4, height_ratios=[1, 1.15])

    fig.suptitle(
        "Forward propagation — activations réelles du modèle MNIST",
        fontsize=17,
        fontweight="bold"
    )

    ax = fig.add_subplot(grid[0, 0])
    ax.imshow(image, cmap="gray", vmin=0, vmax=255)
    ax.set_title(f"Image d'entrée\n28 × 28 pixels | vrai chiffre : {true_label}")
    ax.axis("off")

    ax = fig.add_subplot(grid[0, 1])
    im = ax.imshow(flattened.reshape(1, -1), aspect="auto", cmap="viridis")
    ax.set_title("Flatten\n784 valeurs")
    ax.set_yticks([])
    ax.set_xlabel("Pixels aplatis")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ax = fig.add_subplot(grid[0, 2])
    im = ax.imshow(activation_128.reshape(8, 16), cmap="magma", aspect="auto")
    ax.set_title("Dense 128 — ReLU\n128 activations")
    ax.set_xticks([])
    ax.set_yticks([])
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ax = fig.add_subplot(grid[0, 3])
    im = ax.imshow(activation_64.reshape(8, 8), cmap="magma", aspect="auto")
    ax.set_title("Dense 64 — ReLU\n64 activations")
    ax.set_xticks([])
    ax.set_yticks([])
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ax = fig.add_subplot(grid[1, :])
    digits = np.arange(10)
    bars = ax.bar(digits, probabilities)
    bars[predicted_label].set_edgecolor("black")
    bars[predicted_label].set_linewidth(2)
    ax.set_xticks(digits)
    ax.set_xlabel("Chiffre")
    ax.set_ylabel("Probabilité")
    ax.set_ylim(0, 1.05)
    ax.set_title(
        f"Softmax — prédiction : {predicted_label} ({confidence:.2%})"
        f" | chiffre réel : {true_label}"
    )
    ax.grid(axis="y", alpha=0.25)

    fig.text(
        0.5, 0.005,
        f"MNIST test — échantillon {sample_index} | "
        f"784 → 128 → 64 → 10 | "
        f"Somme des probabilités : {probabilities.sum():.4f}",
        ha="center",
        fontsize=9
    )

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT_PATH, dpi=220, bbox_inches="tight")
    plt.close(fig)

    print(f"Created: {OUTPUT_PATH}")
    print(f"True label: {true_label}")
    print(f"Predicted label: {predicted_label}")
    print(f"Confidence: {confidence:.4f}")
    print(f"Flatten shape: {flattened.shape}")
    print(f"Dense 128 shape: {activation_128.shape}")
    print(f"Dense 64 shape: {activation_64.shape}")
    print(f"Softmax shape: {probabilities.shape}")
    print(f"Sum of probabilities: {probabilities.sum():.6f}")


if __name__ == "__main__":
    main()
