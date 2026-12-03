from __future__ import annotations

import argparse
import hashlib
import json
import os
import sqlite3
import sys
import time
from dataclasses import asdict, is_dataclass
from datetime import datetime
from pathlib import Path

import numpy as np

from config.geometry_config import GeometryConfig
from src.geometry.enumerator import ResumableGeometryEnumerator
from run_production_verification import verify_result


def atomic_json_write(path: Path, payload: dict) -> None:
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8") as file:
        json.dump(payload, file, indent=2, default=str)
        file.flush()
        os.fsync(file.fileno())
    temporary.replace(path)


def mask_digest(mask: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(mask).tobytes()).hexdigest()


def create_database(path: Path) -> sqlite3.Connection:
    connection = sqlite3.connect(path)
    connection.execute(
        "CREATE TABLE IF NOT EXISTS seen_masks (digest TEXT PRIMARY KEY)"
    )
    connection.commit()
    return connection


def rebuild_database(connection: sqlite3.Connection, run_dir: Path, batch_index: int):
    """Rebuild uniqueness index from committed chunks in the checkpoint."""
    connection.execute("DELETE FROM seen_masks")
    connection.commit()

    for index in range(batch_index):
        chunk_path = run_dir / "batches" / f"batch_{index:06d}.npz"
        if not chunk_path.exists():
            raise FileNotFoundError(
                f"Checkpoint references missing committed batch: {chunk_path}"
            )
        with np.load(chunk_path, allow_pickle=False) as chunk:
            masks = chunk["masks"]
            digests = [(mask_digest(mask),) for mask in masks]
        connection.executemany(
            "INSERT OR IGNORE INTO seen_masks(digest) VALUES (?)", digests
        )
        connection.commit()


def save_batch(
    run_dir: Path,
    batch_index: int,
    batch_masks: list,
    batch_horizontal: list,
    batch_vertical: list,
    batch_paths: list,
) -> list[str]:
    offsets = [0]
    flat_paths = []
    for path in batch_paths:
        flat_paths.extend((int(x), int(y)) for x, y in path)
        offsets.append(len(flat_paths))

    masks_array = (
        np.stack(batch_masks).astype(np.uint8, copy=False)
        if batch_masks
        else np.empty((0, 0, 0), dtype=np.uint8)
    )
    horizontal_array = np.asarray(batch_horizontal, dtype=np.int32)
    vertical_array = np.asarray(batch_vertical, dtype=np.int32)
    paths_array = np.asarray(flat_paths, dtype=np.int32).reshape(-1, 2)
    offsets_array = np.asarray(offsets, dtype=np.int64)

    batches_dir = run_dir / "batches"
    batches_dir.mkdir(parents=True, exist_ok=True)
    final_path = batches_dir / f"batch_{batch_index:06d}.npz"
    temporary_path = batches_dir / f"batch_{batch_index:06d}.tmp.npz"

    with temporary_path.open("wb") as file:
        np.savez_compressed(
            file,
            masks=masks_array,
            horizontal_steps=horizontal_array,
            vertical_steps=vertical_array,
            path_xy=paths_array,
            path_offsets=offsets_array,
        )
        file.flush()
        os.fsync(file.fileno())
    temporary_path.replace(final_path)

    return [mask_digest(mask) for mask in batch_masks]


def flush_batch(
    run_dir: Path,
    checkpoint_path: Path,
    checkpoint: dict,
    enumerator: ResumableGeometryEnumerator,
    connection: sqlite3.Connection,
    batch_masks: list,
    batch_horizontal: list,
    batch_vertical: list,
    batch_paths: list,
    batch_digests: list,
) -> tuple[dict, list, list, list, list, list]:
    batch_index = int(checkpoint["next_batch_index"])
    digests = save_batch(
        run_dir,
        batch_index,
        batch_masks,
        batch_horizontal,
        batch_vertical,
        batch_paths,
    )

    # Commit the batch file and traversal position together logically:
    # the checkpoint is advanced only after the batch file is durable.
    checkpoint["next_batch_index"] = batch_index + 1
    checkpoint["enumerator_state"] = enumerator.state_dict()
    atomic_json_write(checkpoint_path, checkpoint)

    # The SQLite index is reconstructible from committed batch files.
    # If interrupted here, resume rebuilds it from those files.
    connection.executemany(
        "INSERT OR IGNORE INTO seen_masks(digest) VALUES (?)",
        [(digest,) for digest in digests],
    )
    connection.commit()

    return checkpoint, [], [], [], [], []


def parse_args():
    parser = argparse.ArgumentParser(
        description="Batched, resumable geometry generation and verification."
    )
    parser.add_argument("--horizontal-length-mm", type=int)
    parser.add_argument("--exact-vertical-steps", type=int)
    parser.add_argument("--max-vertical-steps", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=1000)
    parser.add_argument("--output-dir", type=Path, default=Path("data/resumable_runs"))
    parser.add_argument("--resume-dir", type=Path)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.batch_size < 1:
        raise ValueError("--batch-size must be at least 1.")

    config = GeometryConfig()
    config.validate()
    config_data = asdict(config) if is_dataclass(config) else vars(config)

    if args.resume_dir is not None:
        run_dir = args.resume_dir
        checkpoint_path = run_dir / "checkpoint.json"
        if not checkpoint_path.exists():
            raise FileNotFoundError(f"No checkpoint found at {checkpoint_path}")
        checkpoint = json.loads(checkpoint_path.read_text(encoding="utf-8"))

        if checkpoint["configuration"] != config_data:
            raise ValueError(
                "Current GeometryConfig differs from the configuration "
                "recorded in this checkpoint."
            )
        horizontal_length_mm = int(checkpoint["horizontal_length_mm"])
        exact_vertical_steps = int(checkpoint["exact_vertical_steps"])
        max_vertical_steps = int(checkpoint["max_vertical_steps"])
        if args.horizontal_length_mm is not None and (
            args.horizontal_length_mm != horizontal_length_mm
        ):
            raise ValueError("Horizontal length does not match the checkpoint.")
        if args.exact_vertical_steps is not None and (
            args.exact_vertical_steps != exact_vertical_steps
        ):
            raise ValueError("Exact vertical steps do not match the checkpoint.")
    else:
        if args.horizontal_length_mm is None or args.exact_vertical_steps is None:
            raise ValueError(
                "A new run requires --horizontal-length-mm and "
                "--exact-vertical-steps."
            )
        horizontal_length_mm = args.horizontal_length_mm
        exact_vertical_steps = args.exact_vertical_steps
        max_vertical_steps = args.max_vertical_steps
        config.validate_horizontal_length(horizontal_length_mm)

        run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
        run_dir = args.output_dir / (
            f"run_h{horizontal_length_mm}_v{exact_vertical_steps}_{run_id}"
        )
        run_dir.mkdir(parents=True, exist_ok=False)
        (run_dir / "batches").mkdir()
        checkpoint_path = run_dir / "checkpoint.json"

        checkpoint = {
            "status": "RUNNING",
            "configuration": config_data,
            "horizontal_length_mm": horizontal_length_mm,
            "exact_vertical_steps": exact_vertical_steps,
            "max_vertical_steps": max_vertical_steps,
            "batch_size_at_creation": args.batch_size,
            "next_batch_index": 0,
            "totals": {
                "yielded": 0,
                "valid": 0,
                "invalid": 0,
                "duplicates": 0,
                "saved_unique": 0,
            },
            "enumerator_state": None,
            "started_at": datetime.now().isoformat(timespec="seconds"),
        }

    if not run_dir.exists():
        raise FileNotFoundError(run_dir)
    (run_dir / "batches").mkdir(exist_ok=True)

    if checkpoint["enumerator_state"] is None:
        enumerator = ResumableGeometryEnumerator(
            config,
            horizontal_length_mm,
            exact_vertical_steps,
            max_vertical_steps=max_vertical_steps,
        )
        checkpoint["enumerator_state"] = enumerator.state_dict()
        atomic_json_write(checkpoint_path, checkpoint)
    else:
        enumerator = ResumableGeometryEnumerator(
            config,
            horizontal_length_mm,
            exact_vertical_steps,
            max_vertical_steps=max_vertical_steps,
            state=checkpoint["enumerator_state"],
        )

    db_path = run_dir / "seen_masks.sqlite3"
    connection = create_database(db_path)
    if args.resume_dir is not None:
        rebuild_database(
            connection, run_dir, int(checkpoint["next_batch_index"])
        )

    batch_masks = []
    batch_horizontal = []
    batch_vertical = []
    batch_paths = []
    batch_digests = set()

    totals = checkpoint["totals"]
    started = time.perf_counter()
    completed = False

    print("=" * 72)
    print("RESUMABLE GEOMETRY GENERATION")
    print("=" * 72)
    print(f"Horizontal movement: {horizontal_length_mm} mm")
    print(f"Exact vertical steps: {exact_vertical_steps}")
    print(f"Batch size: {args.batch_size}")
    print(f"Resume directory: {run_dir.resolve()}")
    print(f"Already committed batches: {checkpoint['next_batch_index']}")

    try:
        while True:
            try:
                result = next(enumerator)
            except StopIteration:
                completed = True
                break

            totals["yielded"] += 1
            is_valid, errors = verify_result(
                result,
                config,
                horizontal_length_mm,
                max_vertical_steps,
                exact_vertical_steps,
            )
            if not is_valid:
                totals["invalid"] += 1
                if totals["invalid"] <= 10:
                    print(
                        f"INVALID geometry #{totals['yielded']}: "
                        + "; ".join(errors)
                    )
                continue

            totals["valid"] += 1
            mask = np.asarray(result["mask"], dtype=np.uint8)
            digest = mask_digest(mask)

            already_seen = connection.execute(
                "SELECT 1 FROM seen_masks WHERE digest = ?", (digest,)
            ).fetchone() is not None

            if already_seen or digest in batch_digests:
                totals["duplicates"] += 1
                continue

            batch_digests.add(digest)
            batch_masks.append(mask.copy())
            batch_horizontal.append(int(result["horizontal_steps"]))
            batch_vertical.append(int(result["vertical_steps"]))
            batch_paths.append([tuple(point) for point in result["path"]])
            totals["saved_unique"] += 1

            if len(batch_masks) >= args.batch_size:
                checkpoint["totals"] = totals
                checkpoint, batch_masks, batch_horizontal, batch_vertical, batch_paths, _ = flush_batch(
                    run_dir,
                    checkpoint_path,
                    checkpoint,
                    enumerator,
                    connection,
                    batch_masks,
                    batch_horizontal,
                    batch_vertical,
                    batch_paths,
                    list(batch_digests),
                )
                batch_digests.clear()
                print(
                    f"Committed batch {checkpoint['next_batch_index']}; "
                    f"yielded={totals['yielded']:,}; "
                    f"unique={totals['saved_unique']:,}; "
                    f"invalid={totals['invalid']}; "
                    f"duplicates={totals['duplicates']}"
                )

    except KeyboardInterrupt:
        print("\nInterruption requested. Saving the current completed batch...")
        completed = False

    # Flush any remaining fully processed results, including on Ctrl+C.
    if batch_masks:
        checkpoint["totals"] = totals
        checkpoint, batch_masks, batch_horizontal, batch_vertical, batch_paths, _ = flush_batch(
            run_dir,
            checkpoint_path,
            checkpoint,
            enumerator,
            connection,
            batch_masks,
            batch_horizontal,
            batch_vertical,
            batch_paths,
            list(batch_digests),
        )
        batch_digests.clear()

    checkpoint["totals"] = totals
    checkpoint["enumerator_state"] = enumerator.state_dict()
    checkpoint["status"] = "COMPLETED" if completed else "PAUSED"
    checkpoint["last_updated_at"] = datetime.now().isoformat(timespec="seconds")
    atomic_json_write(checkpoint_path, checkpoint)

    integrity = {
        "chunks_found": 0,
        "saved_geometries": 0,
        "revalidated": 0,
        "invalid_on_reload": 0,
        "reload_passed": True,
    }

    if completed:
        for index in range(int(checkpoint["next_batch_index"])):
            chunk_path = (
                run_dir / "batches" / f"batch_{index:06d}.npz"
            )
            with np.load(chunk_path, allow_pickle=False) as chunk:
                masks = chunk["masks"].copy()
                horizontal = chunk["horizontal_steps"].copy()
                vertical = chunk["vertical_steps"].copy()
                paths = chunk["path_xy"].copy()
                offsets = chunk["path_offsets"].copy()

            integrity["chunks_found"] += 1
            count = len(masks)
            integrity["saved_geometries"] += count

            if (
                masks.ndim != 3
                or masks.shape[1:] != (config.height_cells, config.width_cells)
                or len(horizontal) != count
                or len(vertical) != count
                or len(offsets) != count + 1
                or len(offsets) == 0
                or offsets[0] != 0
                or offsets[-1] != len(paths)
                or np.any(np.diff(offsets) < 0)
            ):
                integrity["reload_passed"] = False
                integrity["invalid_on_reload"] += count
                continue

            for item_index in range(count):
                start = int(offsets[item_index])
                end = int(offsets[item_index + 1])
                path = [
                    tuple(map(int, point))
                    for point in paths[start:end]
                ]
                item = {
                    "mask": masks[item_index],
                    "path": path,
                    "horizontal_steps": int(horizontal[item_index]),
                    "vertical_steps": int(vertical[item_index]),
                }
                valid, _ = verify_result(
                    item,
                    config,
                    horizontal_length_mm,
                    max_vertical_steps,
                    exact_vertical_steps,
                )
                if valid:
                    integrity["revalidated"] += 1
                else:
                    integrity["invalid_on_reload"] += 1
                    integrity["reload_passed"] = False

        if integrity["revalidated"] != integrity["saved_geometries"]:
            integrity["reload_passed"] = False

    report = {
        "status": (
            "PASSED"
            if completed
            and totals["invalid"] == 0
            and integrity["reload_passed"]
            else ("INCOMPLETE" if not completed else "FAILED")
        ),
        "configuration": config_data,
        "horizontal_length_mm": horizontal_length_mm,
        "exact_vertical_steps": exact_vertical_steps,
        "max_vertical_steps": max_vertical_steps,
        "batch_size": args.batch_size,
        "totals": totals,
        "enumeration_complete": completed,
        "dataset_integrity": integrity,
        "elapsed_seconds_this_session": round(time.perf_counter() - started, 3),
        "run_directory": str(run_dir.resolve()),
        "checkpoint": str(checkpoint_path.resolve()),
        "dataset_format": "batches/*.npz; each batch contains masks, movement counts and paths",
    }
    atomic_json_write(run_dir / "resumable_report.json", report)

    connection.close()

    print("\n" + "=" * 72)
    print("RESUMABLE GENERATION SUMMARY")
    print("=" * 72)
    print(f"Status: {report['status']}")
    print(f"Enumeration complete: {completed}")
    print(f"Yielded: {totals['yielded']:,}")
    print(f"Valid: {totals['valid']:,}")
    print(f"Saved unique: {totals['saved_unique']:,}")
    print(f"Invalid: {totals['invalid']}")
    print(f"Duplicates: {totals['duplicates']}")
    if completed:
        print(f"Reload integrity: {integrity['reload_passed']}")
        print(f"Revalidated: {integrity['revalidated']:,}")
    print(f"Run directory: {run_dir.resolve()}")
    print(f"Checkpoint: {checkpoint_path.resolve()}")

    if not completed:
        print("\nResume with:")
        print(
            "python run_resumable_verification.py "
            f'--resume-dir "{run_dir}" --batch-size {args.batch_size}'
        )
        return 2

    return 0 if report["status"] == "PASSED" else 1


if __name__ == "__main__":
    sys.exit(main())
