"""Traditional beamformer module registry."""

from importlib import import_module

SUPPORTED_ALGORITHMS = ("das", "mv", "ccmv", "esbmv", "gcfmv", "cmsaw", "fdmas")


def validate_traditional_algorithm(algorithm):
    if algorithm not in SUPPORTED_ALGORITHMS:
        raise ValueError(f"不支持算法 {algorithm}; 可选 {SUPPORTED_ALGORITHMS}")


def import_traditional_algorithm(algorithm):
    validate_traditional_algorithm(algorithm)
    return import_module(f"algorithms.{algorithm}")
