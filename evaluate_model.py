from tensorflow import keras


model = keras.models.load_model("mnist_mlp.keras")

(_, _), (x_test, y_test) = keras.datasets.mnist.load_data()
x_test = x_test.astype("float32") / 255.0

test_loss, test_accuracy = model.evaluate(x_test, y_test)

print(f"Test loss: {test_loss:.4f}")
print(f"Test accuracy: {test_accuracy:.4f}")
