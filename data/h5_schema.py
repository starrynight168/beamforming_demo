"""HDF5 schema version helpers."""

import h5py


from shared_core.h5_metadata import H5_SCHEMA_VERSION, require_h5_schema, write_h5_schema


def validate_h5_schema(path):
    with h5py.File(path, "r") as hf:
        require_h5_schema(hf)
