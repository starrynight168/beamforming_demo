import hashlib
import json
from pathlib import Path

import numpy as np


def comparison_meta(directory: Path) -> dict | None:
    candidate = directory / "metrics" / "evaluation_meta.json"
    if not candidate.is_file():
        return None
    meta = json.loads(candidate.read_text(encoding="utf-8"))
    mean = directory / "metrics_mean_image" / "evaluation_meta.json"
    if meta.get("profile_realization_seed") is not None and mean.is_file():
        return json.loads(mean.read_text(encoding="utf-8"))
    return meta


def load_comparison(path, expected_sha256=None, *, record_sha256=False):
    digest = None
    with Path(path).open("rb") as stream:
        if expected_sha256 is not None or record_sha256:
            checksum = hashlib.sha256()
            for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
                checksum.update(block)
            digest = checksum.hexdigest()
            if expected_sha256 is not None and expected_sha256 != digest:
                raise ValueError(f"comparison.npy SHA-256 与记录不一致: {path}")
            stream.seek(0)
        images = np.load(stream, allow_pickle=False)
        if not isinstance(images, np.ndarray):
            images.close()
            raise ValueError(f"comparison 必须是 NPY 数组: {path}")
    return images, digest
