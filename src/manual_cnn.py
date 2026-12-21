
"""
Manual CNN Operations
Coffee Cup Fill-Level Classification Project

This file implements basic CNN operations manually using NumPy.
"""

import numpy as np


# ============================================================
# 1. CONVOLUTION OPERATION
# ============================================================

def convolution(image, kernel, stride=1, padding=0):
    """
    Perform 2D convolution manually.

    image: input image
    kernel: convolution filter
    stride: step size
    padding: zero padding
    """

    if image.ndim == 2:
        image = image[:, :, np.newaxis]

    height, width, channels = image.shape
    kernel_height, kernel_width, kernel_channels = kernel.shape

    if channels != kernel_channels:
        raise ValueError("Image channels and kernel channels must match.")

    if padding > 0:
        image = np.pad(
            image,
            ((padding, padding), (padding, padding), (0, 0)),
            mode="constant"
        )

    output_height = (
        (image.shape[0] - kernel_height) // stride
    ) + 1

    output_width = (
        (image.shape[1] - kernel_width) // stride
    ) + 1

    output = np.zeros((output_height, output_width))

    for i in range(output_height):
        for j in range(output_width):

            region = image[
                i * stride:i * stride + kernel_height,
                j * stride:j * stride + kernel_width,
                :
            ]

            output[i, j] = np.sum(region * kernel)

    return output


# ============================================================
# 2. RELU ACTIVATION
# ============================================================

def relu(x):
    """
    ReLU activation function.

    ReLU(x) = max(0, x)
    """

    return np.maximum(0, x)


# ============================================================
# 3. MAX POOLING
# ============================================================

def max_pooling(image, pool_size=2, stride=2):
    """
    Perform max pooling manually.
    """

    height, width = image.shape

    output_height = (
        (height - pool_size) // stride
    ) + 1

    output_width = (
        (width - pool_size) // stride
    ) + 1

    output = np.zeros((output_height, output_width))

    for i in range(output_height):
        for j in range(output_width):

            region = image[
                i * stride:i * stride + pool_size,
                j * stride:j * stride + pool_size
            ]

            output[i, j] = np.max(region)

    return output


# ============================================================
# 4. FLATTEN OPERATION
# ============================================================

def flatten(image):
    """
    Convert a multidimensional feature map into a 1D vector.
    """

    return image.flatten()


# ============================================================
# 5. FULLY CONNECTED LAYER
# ============================================================

def fully_connected(inputs, weights, bias):
    """
    Fully connected layer.

    Output = inputs * weights + bias
    """

    return np.dot(inputs, weights) + bias


# ============================================================
# 6. SOFTMAX FUNCTION
# ============================================================

def softmax(x):
    """
    Convert scores into probabilities.
    """

    x = x - np.max(x)

    exp_values = np.exp(x)

    probabilities = exp_values / np.sum(exp_values)

    return probabilities


# ============================================================
# 7. CROSS-ENTROPY LOSS
# ============================================================

def cross_entropy_loss(predictions, true_label):
    """
    Calculate cross-entropy loss.

    predictions: probability values
    true_label: correct class index
    """

    epsilon = 1e-12

    prediction = predictions[true_label]

    loss = -np.log(prediction + epsilon)

    return loss


# ============================================================
# 8. CNN FORWARD PASS
# ============================================================

def cnn_forward(image, kernel, weights, bias):
    """
    Perform a simple CNN forward pass manually.
    """

    conv_output = convolution(image, kernel)

    relu_output = relu(conv_output)

    pooled_output = max_pooling(relu_output)

    flattened_output = flatten(pooled_output)

    dense_output = fully_connected(
        flattened_output,
        weights,
        bias
    )

    probabilities = softmax(dense_output)

    return probabilities


# ============================================================
# 9. MAIN EXAMPLE
# ============================================================

if __name__ == "__main__":

    # Example input image
    image = np.random.rand(8, 8)

    # Example convolution kernel
    kernel = np.random.rand(3, 3, 1)

    # Convolution output: 6 x 6
    # Max pooling output: 3 x 3
    # Flatten output: 9

    weights = np.random.rand(9, 3)

    bias = np.random.rand(3)

    predictions = cnn_forward(
        image,
        kernel,
        weights,
        bias
    )

    print("CNN Prediction Probabilities:")
    print(predictions)

    print("\nPredicted Class:")
    print(np.argmax(predictions))
