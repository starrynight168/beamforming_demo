"""Provide Python utilities for run_all."""

import argparse
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

from run_one import run_scene, select_algorithms
from shared_core.cli_logging import log
from shared_core.paths import portable_path as resolve_path
from shared_core.scene_config import load_config as load_comparison_config, scene_ids


ROOT = Path(__file__).resolve().parent


def parse_args():
    """Parse args."""
    parser = argparse.ArgumentParser(description="Run all scenes in config.yaml.")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument(
        "--only",
        default="all",
        help="all or comma-separated scene ids",
    )
    parser.add_argument(
        "--algorithms",
        default=None,
        help="Override algorithms, comma-separated",
    )
    parser.add_argument("--output_root", "--output-root", default="results")
    parser.add_argument("--python_exe", "--python-exe", default=sys.executable)
    parser.add_argument("--no_evaluate", "--no-evaluate", action="store_true", default=False)
    parser.add_argument("--no_individual_images", "--no-individual-images", action="store_true", default=False)
    parser.add_argument("--keep_existing", "--keep-existing", action="store_true", default=False)
    args, extra_algorithm_args = parser.parse_known_args()
    args.extra_algorithm_args = extra_algorithm_args
    return args


def main():
    """Run the command-line workflow."""
    batch_started = perf_counter()
    args = parse_args()
    if any(
        argument == "--scene" or argument.startswith("--scene=")
        for argument in args.extra_algorithm_args
    ):
        raise ValueError("run_all selects scenes with --only; do not pass --scene")
    config = load_comparison_config(resolve_path(args.config))
    all_scenes = scene_ids(config)
    scenes = (
        all_scenes
        if args.only == "all"
        else [item.strip() for item in args.only.split(",") if item.strip()]
    )
    if not scenes or len(scenes) != len(set(scenes)):
        raise ValueError("--only 必须包含非空且不重复的场景 id")
    unknown = [scene for scene in scenes if scene not in all_scenes]
    if unknown:
        raise ValueError(f"Unknown scene ids: {unknown}")
    select_algorithms(config, args.algorithms)

    in_process = Path(args.python_exe).resolve() == Path(sys.executable).resolve()
    failed = []
    if in_process:
        for stream in (sys.stdout, sys.stderr):
            if hasattr(stream, "reconfigure"):
                stream.reconfigure(encoding="utf-8", errors="replace")
        pending = []
        with ThreadPoolExecutor(max_workers=1) as post_executor:
            for idx, scene_id in enumerate(scenes, 1):
                scene_args = argparse.Namespace(
                    scene=scene_id,
                    config=args.config,
                    algorithms=args.algorithms,
                    output_root=args.output_root,
                    python_exe=args.python_exe,
                    no_evaluate=args.no_evaluate,
                    no_individual_images=args.no_individual_images,
                    keep_existing=args.keep_existing,
                    extra_algorithm_args=list(args.extra_algorithm_args),
                )
                log(f"[BATCH] scene={scene_id} | progress={idx}/{len(scenes)}")
                try:
                    future = run_scene(scene_args, executor=post_executor)
                except Exception as exc:
                    log(f"[BATCH] scene={scene_id} | error={exc}", "ERROR")
                    failed.append(scene_id)
                    continue
                if future is not None:
                    pending.append((scene_id, future))
            for scene_id, future in pending:
                try:
                    future.result()
                except Exception as exc:
                    log(f"[BATCH] scene={scene_id} | post_error={exc}", "ERROR")
                    failed.append(scene_id)
    else:
        for idx, scene_id in enumerate(scenes, 1):
            cmd = [
                args.python_exe,
                str(ROOT / "run_one.py"),
                "--scene",
                scene_id,
                "--config",
                args.config,
                "--output_root",
                args.output_root,
                "--python_exe",
                args.python_exe,
            ]
            if args.algorithms is not None:
                cmd.extend(["--algorithms", args.algorithms])
            if args.no_evaluate:
                cmd.append("--no_evaluate")
            if args.no_individual_images:
                cmd.append("--no_individual_images")
            if args.keep_existing:
                cmd.append("--keep_existing")
            cmd.extend(args.extra_algorithm_args)

            log(f"[BATCH] scene={scene_id} | progress={idx}/{len(scenes)}")
            result = subprocess.run(cmd, cwd=ROOT, text=True, check=False)
            if result.returncode != 0:
                failed.append(scene_id)

    elapsed = perf_counter() - batch_started
    if failed:
        log(f"[BATCH] failed_scenes={failed} | elapsed={elapsed:.2f}s", "ERROR")
        raise SystemExit(1)
    log(f"[BATCH] completed={len(scenes)} | elapsed={elapsed:.2f}s", "SUCCESS")


if __name__ == "__main__":
    main()
