import numpy as np


def scalarize(points, reference, eps):
    return -np.min(points - reference, axis=1) + eps * np.sum(
        np.abs(points - reference), axis=1
    )


def general_achievement(func, points, reference, eps):
    k = points.shape[1]
    return (
        np.min(func(points, reference)) + eps * np.sum(func(points, reference), axis=1)
    ) / (1 + k * eps)


def general_achievement2(func, points, reference, p):
    k = points.shape[1]
    return 1 - (np.sum((1 - func(points, reference)) ** p) / k) ** (1 / p)


def detection(ranks, threshold):
    return (ranks > threshold).astype(int)
