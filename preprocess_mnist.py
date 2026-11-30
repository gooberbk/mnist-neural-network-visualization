import numpy as np
import matplotlib.pyplot as plt
from tensorflow import keras


(x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()

x_train_normalized = x_train.astype("float32") / 255.0
x_test_normalized = x_test.astype("float32") / 255.0

for name, original, normalized in [
    ("training", x_train, x_train_normalized),
    ("test", x_test, x_test_normalized),
]:
    print(f"{name} data:")
    print(f"  original shape: {original.shape}, dtype: {original.dtype}")
    print(f"  original pixel range: {original.min()} to {original.max()}")
    print(f"  normalized shape: {normalized.shape}, dtype: {normalized.dtype}")
    print(f"  normalized pixel range: {normalized.min()} to {normalized.max()}")

    assert original.shape == normalized.shape
    assert normalized.min() >= 0.0 and normalized.max() <= 1.0
    assert np.isfinite(normalized).all()

print("Normalization checks: OK")

image = x_train_normalized[0]
flat_image = image.flatten()

print(f"Single image shape: {image.shape}")
print(f"Flattened image shape: {flat_image.shape}")
print(f"First 10 flattened values: {flat_image[:10]}")

for name, labels in [("y_train", y_train), ("y_test", y_test)]:
    print(f"{name}: shape={labels.shape}, dtype={labels.dtype}, "
          f"min={labels.min()}, max={labels.max()}")
print(f"First 10 training labels: {y_train[:10]}")

plt.figure(figsize=(8, 4))

plt.subplot(1, 2, 1)
plt.imshow(x_train[0], cmap="gray", vmin=0, vmax=255)
plt.title("Original (uint8)")
plt.axis("off")

plt.subplot(1, 2, 2)
plt.imshow(x_train_normalized[0], cmap="gray", vmin=0, vmax=1)
plt.title("Normalized (float32)")
plt.axis("off")

plt.tight_layout()
plt.show()
