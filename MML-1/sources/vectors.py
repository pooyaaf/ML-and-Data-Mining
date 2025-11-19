from typing import List
Vector = List[float]

def _check_same_length(v: Vector, w: Vector) -> None:
    if len(v) != len(w):
        raise ValueError(f"Vector size mismatch: len(v)={len(v)} != len(w)={len(w)}")

def add_vectors(v: Vector, w: Vector) -> Vector:
    _check_same_length(v, w)
    return [vi + wi for vi, wi in zip(v, w)]

def scalar_mul_vector(alpha: float, v: Vector) -> Vector:
    return [alpha * vi for vi in v]
