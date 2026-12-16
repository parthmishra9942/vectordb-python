"""
Distance / similarity metrics between embedding vectors.

Ported directly from main.cpp's euclidean(), cosine(), manhattan(), and
getDistFn(). Behavior is preserved exactly, including the cosine
zero-vector guard (returns 1.0 -- "maximally distant" -- instead of
dividing by zero).
"""

import math
import operator
from typing import Callable, Sequence

DistFn = Callable[[Sequence[float], Sequence[float]], float]

# math.sumprod (3.12+) and math.dist/hypot run in C, which matters because
# almost all index time is spent inside these functions.
_dot = getattr(math, "sumprod", None) or (lambda a, b: sum(map(operator.mul, a, b)))


def euclidean(a: Sequence[float], b: Sequence[float]) -> float:
    return math.dist(a, b)


def cosine(a: Sequence[float], b: Sequence[float]) -> float:
    na = math.hypot(*a)
    nb = math.hypot(*b)
    if na * na < 1e-9 or nb * nb < 1e-9:
        return 1.0
    return 1.0 - _dot(a, b) / (na * nb)


def manhattan(a: Sequence[float], b: Sequence[float]) -> float:
    return sum(map(abs, map(operator.sub, a, b)))


def get_dist_fn(metric: str) -> DistFn:
    if metric == "cosine":
        return cosine
    if metric == "manhattan":
        return manhattan
    return euclidean
