import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
from tensorflow import keras

st.set_page_config(
    page_title="Visualisation du réseau MNIST",
    page_icon="🧠",
    layout="wide"
)

@st.cache_resource
def load_model():
    return keras.models.load_model("mnist_mlp.keras")

@st.cache_data
def load_data():
    (_, _), (x_test, y_test) = keras.datasets.mnist.load_data()
    return x_test, y_test

model = load_model()
x_test, y_test = load_data()

st.title("🧠 Visualisation d'un réseau de neurones")
st.write(
    "Explorez le fonctionnement du modèle MNIST "
    "à travers ses activations et ses prédictions."
)

sample_index = st.slider(
    "Sélectionner une image du jeu de test",
    min_value=0,
    max_value=len(x_test) - 1,
    value=0
)

image = x_test[sample_index]
label = int(y_test[sample_index])
normalized_image = image.astype("float32") / 255.0

# Build a model that exposes intermediate activations
activation_model = keras.Model(
    inputs=model.inputs,
    outputs=[
        model.get_layer("dense").output,
        model.get_layer("dense_1").output,
        model.get_layer("dense_2").output
    ]
)

activations = activation_model.predict(
    normalized_image[np.newaxis, ...],
    verbose=0
)

hidden_1, hidden_2, probabilities = activations
prediction = int(np.argmax(probabilities[0]))

st.divider()

left, right = st.columns([1, 2])

with left:
    st.subheader("Image d'entrée")
    fig, ax = plt.subplots(figsize=(3, 3))
    ax.imshow(image, cmap="gray")
    ax.axis("off")
    st.pyplot(fig)
    plt.close(fig)

    st.metric("Vrai chiffre", label)
    st.metric("Prédiction", prediction)
    st.metric(
        "Confiance",
        f"{float(probabilities[0][prediction]) * 100:.2f}%"
    )

with right:
    st.subheader("Architecture du réseau")
    st.markdown(
        "**784 entrées → 128 neurones → 64 neurones → 10 sorties**"
    )

    st.write("Couche cachée 1 — 128 activations")
    st.progress(float(np.mean(hidden_1[0] > 0)))
    st.caption(
        f"{int(np.sum(hidden_1[0] > 0))} neurones actifs "
        f"sur 128 (activation ReLU > 0)"
    )

    st.write("Couche cachée 2 — 64 activations")
    st.progress(float(np.mean(hidden_2[0] > 0)))
    st.caption(
        f"{int(np.sum(hidden_2[0] > 0))} neurones actifs "
        f"sur 64 (activation ReLU > 0)"
    )

st.divider()

st.subheader("Activations des neurones")

col1, col2 = st.columns(2)

with col1:
    st.write("Première couche cachée")
    fig, ax = plt.subplots(figsize=(9, 2))
    ax.imshow(hidden_1, aspect="auto", cmap="viridis")
    ax.set_xlabel("Neurones")
    ax.set_yticks([])
    st.pyplot(fig)
    plt.close(fig)

with col2:
    st.write("Deuxième couche cachée")
    fig, ax = plt.subplots(figsize=(9, 2))
    ax.imshow(hidden_2, aspect="auto", cmap="viridis")
    ax.set_xlabel("Neurones")
    ax.set_yticks([])
    st.pyplot(fig)
    plt.close(fig)

st.divider()

st.subheader("Probabilités de sortie")

fig, ax = plt.subplots(figsize=(10, 4))
values = probabilities[0]

ax.bar(range(10), values)
ax.set_xticks(range(10))
ax.set_xlabel("Chiffre")
ax.set_ylabel("Probabilité")
ax.set_ylim(0, 1)
ax.grid(axis="y", alpha=0.3)

st.pyplot(fig)
plt.close(fig)

st.caption(
    "Les activations et probabilités affichées sont calculées "
    "directement par le modèle entraîné."
)
