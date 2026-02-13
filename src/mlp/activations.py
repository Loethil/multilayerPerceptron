import numpy as np


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def sigmoid_deriv(x):
    s = sigmoid(x)
    return s * (1 - s)


def ReLU(x):
    return np.maximum(0, x)


def ReLU_deriv(x):
    return (x > 0).astype(x.dtype)


def softmax(x, axis=1):
    x_shift = x - np.max(x, axis=axis, keepdims=True)
    exp_x = np.exp(x_shift)
    return exp_x / np.sum(exp_x, axis=axis, keepdims=True)
