import numpy as np

def binaryCrossEntropy(A, Y, eps=1e-12):
    A = np.clip(A, eps, 1 - eps)
    m = Y.shape[0]
    return -np.sum(Y * np.log(A) + (1 - Y) * np.log(1 - A)) / m

def categoricalCrossEntropy(A, Y, eps=1e-12):
    A = np.clip(A, eps, 1 - eps)
    m = Y.shape[0]
    if Y.ndim == 1 or (Y.ndim == 2 and Y.shape[1] == 1):
        Y = Y.reshape(-1)
        return -np.mean(np.log(A[np.arange(m), Y]))
    # One-hot [0, 1, 0] != [2, 0, 1]
    return -np.sum(Y * np.log(A)) / m
