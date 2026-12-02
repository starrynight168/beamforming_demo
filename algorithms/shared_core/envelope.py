from algorithms.shared_core.registry import algorithm_metadata
from shared_core.images import (
    RF_IMAGING_GRID_SUBDIVISIONS,
    require_rf_envelope_method as _require_rf_envelope_method,
    rf_envelope_metadata as _rf_envelope_metadata,
)


def rf_envelope_grid(algorithm):
    return algorithm_metadata(algorithm).get("rf_envelope_grid")


def rf_envelope_metadata(algorithm, subdivisions=RF_IMAGING_GRID_SUBDIVISIONS):
    return _rf_envelope_metadata(algorithm, subdivisions, depth_grid=rf_envelope_grid(algorithm))


def require_rf_envelope_method(entry, algorithm):
    return _require_rf_envelope_method(entry, algorithm, depth_grid=rf_envelope_grid(algorithm))
