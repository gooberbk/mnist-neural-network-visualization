from tensorflow import keras


(x_train, y_train), _ = keras.datasets.mnist.load_data()
x_train = x_train.astype("float32") / 255.0

model = keras.Sequential([
    keras.layers.Input(shape=(28, 28)),
    keras.layers.Flatten(),
    keras.layers.Dense(128, activation="relu"),
    keras.layers.Dense(64, activation="relu"),
    keras.layers.Dense(10, activation="softmax"),
])

model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=0.001),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)

history = model.fit(
    x_train,
    y_train,
    epochs=10,
    batch_size=32,
    validation_split=0.1,
    shuffle=True,
)

for epoch in range(len(history.history["loss"])):
    print(
        f"Epoch {epoch + 1}: "
        f"loss={history.history['loss'][epoch]:.4f}, "
        f"accuracy={history.history['accuracy'][epoch]:.4f}, "
        f"val_loss={history.history['val_loss'][epoch]:.4f}, "
        f"val_accuracy={history.history['val_accuracy'][epoch]:.4f}"
    )

print(f"Final training accuracy: {history.history['accuracy'][-1]:.4f}")
print(f"Final validation accuracy: {history.history['val_accuracy'][-1]:.4f}")

model.save("mnist_mlp_curves.keras")
print("Experimental model saved as mnist_mlp_curves.keras")

import matplotlib.pyplot as plt

epochs = range(1, len(history.history["loss"]) + 1)

plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.plot(epochs, history.history["loss"], marker="o", label="Training Loss")
plt.plot(epochs, history.history["val_loss"], marker="o", label="Validation Loss")
plt.title("Loss over Epochs")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.xticks(list(epochs))
plt.grid(alpha=0.3)
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(epochs, history.history["accuracy"], marker="o", label="Training Accuracy")
plt.plot(epochs, history.history["val_accuracy"], marker="o", label="Validation Accuracy")
plt.title("Accuracy over Epochs")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.xticks(list(epochs))
plt.grid(alpha=0.3)
plt.legend()

plt.tight_layout()
plt.savefig("report/images/training_curves.png", dpi=240, bbox_inches="tight")
plt.close()

print("Training curves saved to report/images/training_curves.png")
