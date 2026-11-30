import numpy as np
from tensorflow import keras


(x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()
x_train_normalized = x_train.astype("float32") / 255.0

model = keras.Sequential([
    keras.layers.Input(shape=(28, 28)),
    keras.layers.Flatten(),
    keras.layers.Dense(128, activation="relu"),
    keras.layers.Dense(64, activation="relu"),
    keras.layers.Dense(10, activation="softmax"),
])

model.summary()

dense1_params = 784 * 128 + 128
dense2_params = 128 * 64 + 64
dense3_params = 64 * 10 + 10
expected_params = dense1_params + dense2_params + dense3_params
actual_params = model.count_params()

print("Manual parameter calculation:")
print(f"  Dense(128): {dense1_params}")
print(f"  Dense(64): {dense2_params}")
print(f"  Dense(10): {dense3_params}")
print(f"Expected total: {expected_params}")
print(f"Keras total: {actual_params}")
assert actual_params == expected_params == 109386

image = x_train_normalized[0]
model_input = np.expand_dims(image, axis=0)
output = model(model_input)
output_values = output.numpy()[0]

print(f"Single image shape: {image.shape}")
print(f"Model input shape: {model_input.shape}")
print(f"Output shape: {output.shape}")
print(f"Output values: {output_values}")
print(f"Output sum: {output_values.sum():.6f}")
print(f"Predicted class: {int(np.argmax(output_values))}")
assert abs(output_values.sum() - 1.0) < 1e-5
