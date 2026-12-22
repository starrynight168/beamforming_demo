"""Shared scene YAML configuration loading and validation."""

from __future__ import annotations

from pathlib import Path

import yaml


def load_config(path: str | Path) -> dict:
    """Load a YAML mapping configuration from ``path``."""
    with Path(path).open(encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, dict):
        raise ValueError(f"Config must be a mapping: {path}")
    return config


def validate_scene_ids(scenes: object) -> list[str]:
    """Validate a ``scenes`` list and return its ordered, unique scene IDs."""
    if not isinstance(scenes, list) or not all(
        isinstance(scene, dict) for scene in scenes
    ):
        raise ValueError("config.scenes 必须是场景字典列表")
    ids = [scene.get("id") for scene in scenes]
    if (
        not ids
        or any(not isinstance(value, str) or not value.strip() for value in ids)
        or len(ids) != len(set(ids))
    ):
        raise ValueError("config.scenes scene ids must be nonempty and unique")
    if any("allow_evaluation" in scene for scene in scenes):
        raise ValueError("scene.allow_evaluation 已移除，关闭评估请使用 --no_evaluate")
    return ids


def scene_ids(config: dict) -> list[str]:
    """Return validated scene IDs from a scenes configuration mapping."""
    return validate_scene_ids(config.get("scenes"))


def find_scene(config: dict, scene_id: str) -> dict:
    """Look up a validated scene entry by ``scene_id``."""
    scene_ids(config)
    for scene in config["scenes"]:
        if scene.get("id") == scene_id:
            return scene
    raise ValueError(f"Scene not found: {scene_id}")


def scene_sample_index(scene: dict) -> int:
    """Return the validated nonnegative integer ``sample_idx`` for a scene."""
    sample_idx = scene.get("sample_idx", 0)
    if type(sample_idx) is not int or sample_idx < 0:
        raise ValueError(f"{scene['id']}.sample_idx must be a nonnegative integer")
    return sample_idx
