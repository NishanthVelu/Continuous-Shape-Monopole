from __future__ import annotations

import argparse
import hashlib
import json
import os
import sqlite3
import sys
import time
from datetime import datetime
from dataclasses import asdict, is_dataclass
from pathlib import Path

import numpy as np

from config.geometry_config import GeometryConfig
from run_production_verification import verify_result


TARGET_LAYERS = {(8, 5), (12, 4), (12, 5), (8, 6), (12, 6)}


def atomic_json_write(path: Path, payload: dict) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, default=str)
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)


def digest_mask(mask: np.ndarray) -> str:
    contiguous = np.ascontiguousarray(mask, dtype=np.uint8)
    # Include shape to avoid treating differently shaped byte arrays as equal.
    return hashlib.sha256(
        np.asarray(contiguous.shape, dtype=np.int64).tobytes() + contiguous.tobytes()
    ).hexdigest()


def get_config_signature(config: GeometryConfig) -> dict:
    return asdict(config) if is_dataclass(config) else vars(config)


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def identify_reports(report_path: Path):
    """Return all complete, passed exact-layer entries represented by a report."""
    report = read_json(report_path)
    if report_path.name == "resumable_report.json":
        if report.get("status") != "PASSED" or not report.get("enumeration_complete"):
            return []
        integrity = report.get("dataset_integrity", {})
        if not integrity.get("reload_passed"):
            return []
        layer = (int(report["horizontal_length_mm"]), int(report["exact_vertical_steps"]))
        return [(layer, "resumable", report)]

    if report_path.name == "verification_report.json":
        if report.get("status") != "PASSED":
            return []
        limits = report.get("generation_limits", {})
        exact_v = limits.get("exact_vertical_steps")
        if exact_v is None:
            return []
        integrity = report.get("dataset_integrity", {})
        if not integrity.get("passed"):
            return []
        coverage = report.get("coverage", {})
        per_length = coverage.get("per_horizontal_length", [])
        complete = []
        for item in per_length:
            h = int(item["horizontal_length_mm"])
            layer = (h, int(exact_v))
            if layer not in TARGET_LAYERS:
                continue
            # A combined run may contain one exhaustive layer and another capped
            # layer. Accept only the individually exhaustive layer.
            if item.get("enumeration_complete") and not item.get("result_limit_reached_with_more_available"):
                complete.append((layer, "production", report))
        return complete

    return []


def discover_completed_runs(data_root: Path):
    candidates: dict[tuple[int, int], list[tuple[float, Path, str, dict]]] = {}
    for name in ("verification_report.json", "resumable_report.json"):
        for report_path in data_root.rglob(name):
            if "consolidated_geometry_dataset" in report_path.parts:
                continue
            try:
                identified_runs = identify_reports(report_path)
            except Exception as exc:
                print(f"Skipping unreadable report {report_path}: {exc}")
                continue
            for layer, kind, report in identified_runs:
                if layer not in TARGET_LAYERS:
                    continue
                candidates.setdefault(layer, []).append(
                    (report_path.stat().st_mtime, report_path, kind, report)
                )

    selected = {}
    for layer, entries in candidates.items():
        entries.sort(key=lambda item: item[0], reverse=True)
        selected[layer] = entries[0]
    return selected

def source_dataset_paths(report_path: Path, kind: str, report: dict):
    run_dir = report_path.parent
    if kind == "production":
        dataset_name = report.get("dataset", "verified_geometries.npz")
        dataset_path = run_dir / dataset_name
        if not dataset_path.exists():
            raise FileNotFoundError(f"Missing production dataset: {dataset_path}")
        return [dataset_path]

    batches_dir = run_dir / "batches"
    checkpoint_path = run_dir / "checkpoint.json"
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Missing checkpoint: {checkpoint_path}")
    checkpoint = read_json(checkpoint_path)
    count = int(checkpoint.get("next_batch_index", -1))
    if count < 0:
        raise ValueError(f"Invalid next_batch_index in {checkpoint_path}")
    paths = [batches_dir / f"batch_{i:06d}.npz" for i in range(count)]
    missing = [p for p in paths if not p.exists()]
    if missing:
        raise FileNotFoundError(f"Missing committed batch: {missing[0]}")
    return paths


def iter_npz_records(npz_path: Path, config: GeometryConfig, h: int, v: int, max_v: int):
    with np.load(npz_path, allow_pickle=False) as data:
        required = {"masks", "horizontal_steps", "vertical_steps", "path_xy", "path_offsets"}
        missing = required.difference(data.files)
        if missing:
            raise ValueError(f"{npz_path} is missing arrays: {sorted(missing)}")
        masks = data["masks"]
        horizontal = data["horizontal_steps"]
        vertical = data["vertical_steps"]
        path_xy = data["path_xy"]
        offsets = data["path_offsets"]

        count = len(masks)
        if masks.ndim != 3 or masks.shape[1:] != (config.height_cells, config.width_cells):
            raise ValueError(f"Unexpected mask dimensions in {npz_path}: {masks.shape}")
        if len(horizontal) != count or len(vertical) != count:
            raise ValueError(f"Movement metadata length mismatch in {npz_path}")
        if offsets.ndim != 1 or len(offsets) != count + 1:
            raise ValueError(f"Invalid path_offsets shape in {npz_path}")
        if int(offsets[0]) != 0 or int(offsets[-1]) != len(path_xy) or np.any(np.diff(offsets) < 0):
            raise ValueError(f"Invalid path offsets in {npz_path}")

        for i in range(count):
            start, end = int(offsets[i]), int(offsets[i + 1])
            path = [tuple(map(int, point)) for point in path_xy[start:end]]
            result = {
                "mask": np.asarray(masks[i], dtype=np.uint8),
                "path": path,
                "horizontal_steps": int(horizontal[i]),
                "vertical_steps": int(vertical[i]),
            }
            # Production audit files can contain several horizontal lengths.
            # Select only the requested exact (horizontal, vertical) layer.
            if result["horizontal_steps"] != h or result["vertical_steps"] != v:
                continue
            valid, errors = verify_result(result, config, h, max_v, v)
            if not valid:
                raise ValueError(
                    f"Source geometry failed revalidation in {npz_path}, item {i}: {errors}"
                )
            yield result


def create_seen_db(path: Path):
    con = sqlite3.connect(path)
    con.execute("CREATE TABLE IF NOT EXISTS seen (digest TEXT PRIMARY KEY, first_source TEXT NOT NULL)")
    con.commit()
    return con


def write_shard(output_dir: Path, shard_index: int, records: list[dict]):
    masks = np.stack([r["mask"] for r in records]).astype(np.uint8, copy=False)
    horizontal = np.asarray([r["horizontal_steps"] for r in records], dtype=np.int16)
    vertical = np.asarray([r["vertical_steps"] for r in records], dtype=np.int16)
    source_index = np.asarray([r["source_index"] for r in records], dtype=np.int16)

    flat_path = []
    offsets = [0]
    for record in records:
        flat_path.extend(record["path"])
        offsets.append(len(flat_path))
    path_xy = np.asarray(flat_path, dtype=np.int32).reshape(-1, 2)
    path_offsets = np.asarray(offsets, dtype=np.int64)

    shard_dir = output_dir / "shards"
    shard_dir.mkdir(parents=True, exist_ok=True)
    final_path = shard_dir / f"geometry_shard_{shard_index:06d}.npz"
    temp_path = shard_dir / f"geometry_shard_{shard_index:06d}.tmp.npz"
    with temp_path.open("wb") as f:
        np.savez_compressed(
            f,
            masks=masks,
            horizontal_steps=horizontal,
            vertical_steps=vertical,
            source_index=source_index,
            path_xy=path_xy,
            path_offsets=path_offsets,
        )
        f.flush()
        os.fsync(f.fileno())
    temp_path.replace(final_path)
    return final_path, len(records)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Consolidate completed exact geometry layers and deduplicate masks across layers."
    )
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/consolidated_geometry_dataset"))
    parser.add_argument("--shard-size", type=int, default=5000)
    args = parser.parse_args()

    if args.shard_size < 1:
        raise ValueError("--shard-size must be at least 1")
    if not args.data_root.exists():
        raise FileNotFoundError(args.data_root)
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise FileExistsError(
            f"Output directory is not empty: {args.output_dir}. Choose a new output directory or move the old one."
        )
    args.output_dir.mkdir(parents=True, exist_ok=True)

    config = GeometryConfig()
    config.validate()
    config_signature = get_config_signature(config)
    selected = discover_completed_runs(args.data_root)

    missing_layers = TARGET_LAYERS.difference(selected)
    if missing_layers:
        missing_text = ", ".join(f"H{h}/V{v}" for h, v in sorted(missing_layers))
        raise RuntimeError(
            "Could not find a passed, exhaustive source run for: " + missing_text +
            ". Check that the original verification reports and datasets are still under data/."
        )

    sources = []
    for layer in sorted(TARGET_LAYERS):
        _, report_path, kind, report = selected[layer]
        source_config = report.get("configuration")
        if source_config is not None:
            # JSON normalization handles tuples/lists consistently across reports.
            source_normalized = json.dumps(source_config, sort_keys=True, default=str)
            current_normalized = json.dumps(config_signature, sort_keys=True, default=str)
            if source_normalized != current_normalized:
                raise ValueError(
                    f"GeometryConfig mismatch in source report {report_path}. "
                    "Do not combine datasets generated with different geometry configurations."
                )
        paths = source_dataset_paths(report_path, kind, report)
        sources.append({
            "layer": layer,
            "kind": kind,
            "report_path": str(report_path.resolve()),
            "run_directory": str(report_path.parent.resolve()),
            "dataset_files": [str(p.resolve()) for p in paths],
            "reported_count": int(
                report.get("totals", {}).get("valid_unique", report.get("totals", {}).get("saved_unique", 0))
            ),
            "paths": paths,
            "report": report,
        })

    db = create_seen_db(args.output_dir / "cross_layer_dedup.sqlite3")
    pending = []
    shard_index = 0
    source_summaries = []
    total_input = 0
    total_valid = 0
    total_unique = 0
    total_cross_layer_duplicates = 0
    total_within_source_duplicates = 0
    start_time = time.perf_counter()

    print("=" * 76)
    print("CROSS-LAYER GEOMETRY DATASET CONSOLIDATION")
    print("=" * 76)
    print(f"Grid: {config.width_cells} x {config.height_cells} cells")
    print(f"Target layers: {len(TARGET_LAYERS)}")
    print(f"Shard size: {args.shard_size:,}")

    for source_index, source in enumerate(sources):
        h, v = source["layer"]
        source_name = f"H{h}_V{v}"
        source_input = 0
        source_unique = 0
        source_duplicates = 0
        print(f"\nProcessing {source_name}: {source['run_directory']}")

        for npz_path in source["paths"]:
            for result in iter_npz_records(npz_path, config, h, v, max(v, 6)):
                source_input += 1
                total_input += 1
                total_valid += 1
                mask = result["mask"]
                digest = digest_mask(mask)
                existing = db.execute("SELECT first_source FROM seen WHERE digest = ?", (digest,)).fetchone()
                if existing is not None:
                    source_duplicates += 1
                    total_cross_layer_duplicates += 1
                    continue

                db.execute("INSERT INTO seen(digest, first_source) VALUES (?, ?)", (digest, source_name))
                # Commit periodically; the DB is an audit artifact, not the dataset itself.
                if total_unique % 1000 == 0:
                    db.commit()

                record = {
                    "mask": mask.copy(),
                    "horizontal_steps": h,
                    "vertical_steps": v,
                    "path": result["path"],
                    "source_index": source_index,
                }
                pending.append(record)
                source_unique += 1
                total_unique += 1

                if len(pending) >= args.shard_size:
                    shard_path, shard_count = write_shard(args.output_dir, shard_index, pending)
                    print(f"  Wrote {shard_path.name}: {shard_count:,} unique geometries")
                    shard_index += 1
                    pending = []

        db.commit()
        source_summaries.append({
            "source": source_name,
            "input_geometries": source_input,
            "unique_added": source_unique,
            "duplicate_masks_skipped": source_duplicates,
            "source_run_directory": source["run_directory"],
        })
        print(
            f"  Input={source_input:,}; added={source_unique:,}; "
            f"duplicate masks skipped={source_duplicates:,}"
        )

    if pending:
        shard_path, shard_count = write_shard(args.output_dir, shard_index, pending)
        print(f"\nWrote {shard_path.name}: {shard_count:,} unique geometries")
        shard_index += 1

    db.commit()
    db.close()

    # Reload every output shard and verify array/path consistency and global uniqueness.
    reload_count = 0
    reload_digests = set()
    reload_errors = []
    shard_paths = sorted((args.output_dir / "shards").glob("geometry_shard_*.npz"))
    for shard_path in shard_paths:
        with np.load(shard_path, allow_pickle=False) as shard:
            masks = shard["masks"]
            horizontal = shard["horizontal_steps"]
            vertical = shard["vertical_steps"]
            source_index = shard["source_index"]
            path_xy = shard["path_xy"]
            offsets = shard["path_offsets"]
            n = len(masks)
            if masks.shape != (n, config.height_cells, config.width_cells):
                reload_errors.append(f"Bad mask shape in {shard_path.name}")
                continue
            if not (len(horizontal) == len(vertical) == len(source_index) == n):
                reload_errors.append(f"Bad metadata lengths in {shard_path.name}")
                continue
            if len(offsets) != n + 1 or int(offsets[0]) != 0 or int(offsets[-1]) != len(path_xy) or np.any(np.diff(offsets) < 0):
                reload_errors.append(f"Bad path offsets in {shard_path.name}")
                continue
            for i in range(n):
                d = digest_mask(masks[i])
                if d in reload_digests:
                    reload_errors.append(f"Duplicate mask found after reload in {shard_path.name}, item {i}")
                    break
                reload_digests.add(d)
                a, b = int(offsets[i]), int(offsets[i + 1])
                path = [tuple(map(int, p)) for p in path_xy[a:b]]
                h, v = int(horizontal[i]), int(vertical[i])
                item = {"mask": masks[i], "path": path, "horizontal_steps": h, "vertical_steps": v}
                valid, errors = verify_result(item, config, h, max(v, 6), v)
                if not valid:
                    reload_errors.append(f"Revalidation failed in {shard_path.name}, item {i}: {errors}")
                    break
                reload_count += 1

    elapsed = time.perf_counter() - start_time
    manifest = {
        "status": "PASSED" if not reload_errors and reload_count == total_unique else "FAILED",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "configuration": config_signature,
        "target_layers": [
            {"horizontal_steps_mm": h, "vertical_steps": v} for h, v in sorted(TARGET_LAYERS)
        ],
        "totals": {
            "input_geometries": total_input,
            "valid_geometries_revalidated_from_sources": total_valid,
            "unique_geometries_after_cross_layer_deduplication": total_unique,
            "duplicate_masks_skipped": total_cross_layer_duplicates,
            "reloaded_and_revalidated": reload_count,
            "shard_count": len(shard_paths),
        },
        "per_layer": source_summaries,
        "sources": [
            {
                "layer": f"H{s['layer'][0]}_V{s['layer'][1]}",
                "kind": s["kind"],
                "report_path": s["report_path"],
                "run_directory": s["run_directory"],
                "dataset_files": s["dataset_files"],
            }
            for s in sources
        ],
        "output_format": "sharded NPZ; each shard contains masks, horizontal_steps, vertical_steps, source_index, path_xy, path_offsets",
        "source_index_mapping": [
            {"source_index": i, "layer": f"H{s['layer'][0]}_V{s['layer'][1]}", "run_directory": s["run_directory"]}
            for i, s in enumerate(sources)
        ],
        "reload_integrity": {
            "passed": not reload_errors and reload_count == total_unique,
            "reloaded_and_revalidated": reload_count,
            "errors": reload_errors[:20],
        },
        "elapsed_seconds": round(elapsed, 3),
    }
    atomic_json_write(args.output_dir / "dataset_manifest.json", manifest)

    print("\n" + "=" * 76)
    print("CONSOLIDATION SUMMARY")
    print("=" * 76)
    print(f"Status: {manifest['status']}")
    print(f"Input geometries: {total_input:,}")
    print(f"Cross-layer duplicate masks skipped: {total_cross_layer_duplicates:,}")
    print(f"Consolidated unique geometries: {total_unique:,}")
    print(f"Reloaded and revalidated: {reload_count:,}")
    print(f"Shards: {len(shard_paths)}")
    print(f"Manifest: {(args.output_dir / 'dataset_manifest.json').resolve()}")
    print(f"Output directory: {args.output_dir.resolve()}")
    print(f"Elapsed: {elapsed:.1f} seconds")

    return 0 if manifest["status"] == "PASSED" else 1


if __name__ == "__main__":
    sys.exit(main())
