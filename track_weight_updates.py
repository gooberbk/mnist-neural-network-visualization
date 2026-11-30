import os
import numpy as np
import matplotlib.pyplot as plt
from tensorflow import keras

# Load MNIST
(x_train, y_train), _ = keras.datasets.mnist.load_data()
x_train = x_train.astype("float32") / 255.0

# Same architecture and training parameters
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

# Five fixed weights from the first Dense layer
selected_weights = [
    (0, 0),
    (100, 0),
    (300, 10),
    (500, 50),
    (783, 127),
]

weight_history = []

class WeightTracker(keras.callbacks.Callback):
    def record_weights(self):
        first_dense = next(
            layer for layer in self.model.layers
            if isinstance(layer, keras.layers.Dense)
        )
        kernel, _ = first_dense.get_weights()

        values = [
            float(kernel[i, j])
            for i, j in selected_weights
        ]
        weight_history.append(values)

    def on_train_begin(self, logs=None):
        # Epoch 0: initial weights, before training
        self.record_weights()

    def on_epoch_end(self, epoch, logs=None):
        # Record weights after each epoch
        self.record_weights()
        print(f"Recorded weights after epoch {epoch + 1}")

tracker = WeightTracker()

history = model.fit(
    x_train,
    y_train,
    epochs=10,
    batch_size=32,
    validation_split=0.1,
    shuffle=True,
    callbacks=[tracker],
)

# Save this experimental model separately
model.save("mnist_mlp_weight_updates.keras")

# Plot actual weight values
weight_history = np.array(weight_history)
epochs = np.arange(0, 11)

plt.figure(figsize=(11, 6))

for i, (row, col) in enumerate(selected_weights):
    plt.plot(
        epochs,
        weight_history[:, i],
        marker="o",
        linewidth=2,
        label=f"Weight [{row}, {col}]"
    )

plt.title("Evolution of Selected Weights During Training", fontsize=15)
plt.xlabel("Epoch")
plt.ylabel("Weight Value")
plt.xticks(epochs)
plt.grid(alpha=0.3)
plt.legend()
plt.tight_layout()

os.makedirs("report/images", exist_ok=True)
output = "report/images/weight_updates.png"
plt.savefig(output, dpi=240, bbox_inches="tight")
plt.close()

print(f"\nImage saved: {os.path.abspath(output)}")
print("Recorded 5 actual weights at initialization and after 10 epochs.")
print("Experimental model saved as mnist_mlp_weight_updates.keras")
