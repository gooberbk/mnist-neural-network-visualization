import numpy as np

# Define the three input values received by the neuron.
inputs = np.array([2.0, 3.0, 4.0])

# Define one weight for each input.
weights = np.array([1.0, -2.0, 0.5])

# Define the neuron's bias.
bias = 1.0

print("Inputs:", inputs)
print("Weights:", weights)
print("Bias:", bias)

# Multiply each input by its corresponding weight.
products = inputs * weights
print("Element-wise products:", products)

# Show each multiplication explicitly for manual verification.
for i, product in enumerate(products, start=1):
    print(f"x{i} * w{i} = {inputs[i - 1]} * {weights[i - 1]} = {product}")

# Add the products to obtain the weighted sum, then add the bias.
weighted_sum = products.sum()
z = weighted_sum + bias
print(f"Weighted sum of products: {weighted_sum}")
print(f"Weighted sum + bias (z): {z}")

# Apply ReLU: negative values become zero, positive values stay unchanged.
output = np.maximum(0.0, z)
print(f"ReLU output: {output}")

print("\nReLU tests:")
relu_tests = [
    (-2.0, 0.0),
    (0.0, 0.0),
    (3.0, 3.0),
]

for test_z, expected in relu_tests:
    test_output = np.maximum(0.0, test_z)
    matches = test_output == expected
    print(
        f"z={test_z}, ReLU output={test_output}, "
        f"expected={expected}, matches={matches}"
    )
    assert test_output == expected
