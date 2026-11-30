import numpy as np
import matplotlib.pyplot as plt
from tensorflow import keras


model = keras.models.load_model("mnist_mlp.keras")

(_, _), (x_test, y_test) = keras.datasets.mnist.load_data()
x_test = x_test.astype("float32") / 255.0

predictions = model.predict(x_test)
predicted_labels = np.argmax(predictions, axis=1)
correct = predicted_labels == y_test

total = len(y_test)
correct_count = int(np.sum(correct))
incorrect_count = total - correct_count
manual_accuracy = correct_count / total

print(f"Total images: {total}")
print(f"Correct predictions: {correct_count}")
print(f"Incorrect predictions: {incorrect_count}")
print(f"Manual accuracy: {manual_accuracy:.4f}")

confusion_matrix = np.zeros((10, 10), dtype=int)
for actual, predicted in zip(y_test, predicted_labels):
    confusion_matrix[int(actual), int(predicted)] += 1

print("Confusion matrix (rows=actual, columns=predicted):")
print(confusion_matrix)

plt.figure(figsize=(8, 6))
plt.imshow(confusion_matrix, cmap="Blues")
plt.colorbar(label="Number of images")
plt.xticks(np.arange(10))
plt.yticks(np.arange(10))
plt.xlabel("Predicted digit")
plt.ylabel("Actual digit")
plt.title("MNIST Confusion Matrix")

max_count = confusion_matrix.max()
for actual in range(10):
    for predicted in range(10):
        count = confusion_matrix[actual, predicted]
        plt.text(
            predicted,
            actual,
            str(count),
            ha="center",
            va="center",
            color="white" if count > max_count / 2 else "black",
        )

plt.tight_layout()

incorrect_indices = np.flatnonzero(~correct)
plt.figure(figsize=(10, 8))
for i, image_index in enumerate(incorrect_indices[:20]):
    plt.subplot(4, 5, i + 1)
    plt.imshow(x_test[image_index], cmap="gray", vmin=0, vmax=1)
    plt.title(
        f"Actual: {int(y_test[image_index])}\n"
        f"Predicted: {int(predicted_labels[image_index])}"
    )
    plt.axis("off")

plt.tight_layout()

mistake_counts = {}
for actual, predicted in zip(y_test[~correct], predicted_labels[~correct]):
    pair = (int(actual), int(predicted))
    mistake_counts[pair] = mistake_counts.get(pair, 0) + 1

print("Five most frequent mistakes:")
most_common = sorted(
    mistake_counts.items(), key=lambda item: item[1], reverse=True
)[:5]
for (actual, predicted), count in most_common:
    print(f"Actual: {actual} -> Predicted: {predicted}: {count}")

plt.show()
