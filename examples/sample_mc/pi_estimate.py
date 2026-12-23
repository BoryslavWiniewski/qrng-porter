"""Classic Monte Carlo estimate of pi (sample input for qrng-porter)."""
import random
import numpy as np
from numpy.random import default_rng


def pi_stdlib(n=2000):
    random.seed(42)
    inside = sum(1 for _ in range(n) if random.random() ** 2 + random.random() ** 2 <= 1)
    return 4 * inside / n


def pi_numpy(n=20000):
    np.random.seed(0)
    x, y = np.random.rand(n), np.random.rand(n)
    return 4 * np.mean(x**2 + y**2 <= 1)


def pi_generator(n=20000):
    rng = default_rng(1)
    pts = rng.random((n, 2))
    return 4 * np.mean((pts**2).sum(axis=1) <= 1)


if __name__ == "__main__":
    print("stdlib   :", pi_stdlib())
    print("numpy    :", pi_numpy())
    print("generator:", pi_generator())
