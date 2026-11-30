import numpy as np
import matplotlib.pyplot as plt
from tensorflow import keras


(x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()

for name, array in {
    "x_train": x_train,
    "y_train": y_train,
    "x_test": x_test,
    "y_test": y_test,
}.items():
    print(f"{name}: shape={array.shape}, dtype={array.dtype}, "
          f"min={array.min()}, max={array.max()}")

print(f"Training images: {x_train.shape[0]}")
print(f"Test images: {x_test.shape[0]}")
print(f"Classes: {len(np.unique(y_train))}")

print("Training label distribution:")
for label, count in enumerate(np.bincount(y_train, minlength=10)):
    print(f"  {label}: {count}")

plt.figure(figsize=(10, 4))
for i in range(10):
    plt.subplot(2, 5, i + 1)
    plt.imshow(x_train[i], cmap="gray")
    plt.title(f"Label: {y_train[i]}")
    plt.axis("off")

plt.tight_layout()
plt.show()
