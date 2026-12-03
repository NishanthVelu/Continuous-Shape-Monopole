#!/usr/bin/env python3
"""
Independent, read-only integrity audit for a sharded consolidated geometry dataset.

Expected shard keys:
    masks, horizontal_steps, vertical_steps, source_index, path_xy, path_offsets

The script does not modify the manifest, shards, or deduplication database.
It writes only integrity_report.json and a temporary SQLite digest index in
the requested report directory (the temporary index is removed on success).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sqlite3
import sys
import time
import traceback
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np


REQUIRED_KEYS = {
    "masks",
    "horizontal_steps",
    "vertical_steps",
    "source_index",
    "path_xy",
    "path_offsets",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Independently audit consolidated geometry NPZ shards."
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=Path("data/consolidated_geometry_dataset"),
        help="Directory containing shards/ and dataset_manifest.json.",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="Manifest path (default: <dataset-dir>/dataset_manifest.json).",
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=None,
        help="Report JSON path (default: <dataset-dir>/integrity_report.json).",
    )
    parser.add_argument(
        "--expected-shard-size",
        type=int,
        default=5000,
        help="Expected maximum/full shard size (default: 5000).",
    )
    parser.add_argument(
        "--skip-geometry-reconstruction",
        action="store_true",
        help="Skip per-geometry path-to-mask reconstruction (not recommended).",
    )
    return parser.parse_args()


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            block = handle.read(chunk_size)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def fail(errors: list[str], message: str) -> None:
    if len(errors) < 100:
        errors.append(message)


def load_manifest(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        manifest = json.load(handle)
    if not isinstance(manifest, dict):
        raise ValueError("Manifest root must be a JSON object.")
    return manifest


def expected_layer_map(manifest: dict[str, Any]) -> dict[int, dict[str, Any]]:
    mapping = manifest.get("source_index_mapping")
    if not isinstance(mapping, list) or not mapping:
        raise ValueError("Manifest is missing source_index_mapping.")

    per_layer = {
        str(item.get("source", "")): item
        for item in manifest.get("per_layer", [])
        if isinstance(item, dict)
    }

    result: dict[int, dict[str, Any]] = {}
    for item in mapping:
        if not isinstance(item, dict):
            raise ValueError("Invalid source_index_mapping entry.")
        idx = int(item["source_index"])
        layer = str(item["layer"])
        layer_stats = per_layer.get(layer, {})
        result[idx] = {
            "layer": layer,
            "horizontal_steps_mm": int(
                layer_stats.get(
                    "horizontal_steps_mm",
                    layer_stats.get("horizontal_length_mm", -1),
                )
            ),
            "vertical_steps": int(
                layer_stats.get("vertical_steps", -1)
            ),
            "expected_count": int(layer_stats.get("input_geometries", -1)),
        }

    if sorted(result) != list(range(len(result))):
        raise ValueError("source_index values must be contiguous from zero.")

    # Current manifest stores the per-layer parameter values in target_layers,
    # while per_layer stores counts. Join them by layer order, which the
    # consolidation manifest preserves in both arrays.
    target_layers = manifest.get("target_layers", [])
    if len(target_layers) != len(result):
        raise ValueError("target_layers and source_index_mapping counts differ.")

    for idx, target in enumerate(target_layers):
        result[idx]["horizontal_steps_mm"] = int(target["horizontal_steps_mm"])
        result[idx]["vertical_steps"] = int(target["vertical_steps"])
    return result


def validate_single_geometry(
    mask: np.ndarray,
    path_xy: np.ndarray,
    horizontal_meta: int,
    vertical_meta: int,
    expected_horizontal: int,
    expected_vertical: int,
    config: dict[str, Any],
) -> list[str]:
    """Return geometry-level errors; no project imports are required."""
    errors: list[str] = []

    width_mm = int(config["grid_width_mm"])
    height_mm = int(config["grid_height_mm"])
    cell_mm = int(config["cell_size_mm"])
    width = width_mm // cell_mm
    height = height_mm // cell_mm

    if mask.shape != (height, width):
        return [f"mask shape {mask.shape} != {(height, width)}"]

    if not np.issubdtype(mask.dtype, np.number) and mask.dtype != np.bool_:
        return [f"mask dtype is not numeric/bool: {mask.dtype}"]

    if not np.all((mask == 0) | (mask == 1)):
        return ["mask contains values other than 0 and 1"]

    if path_xy.ndim != 2 or path_xy.shape[1] != 2:
        return [f"path array shape invalid: {path_xy.shape}"]
    if not np.issubdtype(path_xy.dtype, np.integer):
        return [f"path coordinates are not integer typed: {path_xy.dtype}"]
    if len(path_xy) < 1:
        return ["path is empty"]

    path = [(int(point[0]), int(point[1])) for point in path_xy]

    if len(path) != len(set(path)):
        errors.append("path contains repeated coordinates")

    left_forbidden = int(config["left_forbidden_width_mm"]) // cell_mm
    bottom_forbidden = int(config["bottom_forbidden_height_mm"]) // cell_mm
    feed_x = int(config["feed_x_cell"])
    fixed_length = int(config["vertical_length_mm"]) // cell_mm
    fixed_y_start = bottom_forbidden
    fixed_y_end = fixed_y_start + fixed_length - 1
    anchor = (feed_x, fixed_y_end)

    if path[0] != anchor:
        errors.append(f"path must start at anchor {anchor}; got {path[0]}")

    fixed_cells = {(feed_x, y) for y in range(fixed_y_start, fixed_y_end + 1)}

    horizontal_count = 0
    vertical_count = 0
    for index, (x, y) in enumerate(path):
        if not (0 <= x < width and 0 <= y < height):
            errors.append(f"path coordinate out of bounds: {(x, y)}")
            break
        if x < left_forbidden or y < bottom_forbidden:
            errors.append(f"path enters forbidden region at {(x, y)}")
            break
        if (x, y) in fixed_cells and (x, y) != anchor:
            errors.append(f"path re-enters fixed conductor at {(x, y)}")

        if index:
            px, py = path[index - 1]
            dx, dy = x - px, y - py
            if abs(dx) + abs(dy) != 1:
                errors.append(
                    f"non-orthogonal/non-adjacent path step at index {index}: "
                    f"{(px, py)} -> {(x, y)}"
                )
            if dx != 0:
                horizontal_count += 1
            if dy != 0:
                vertical_count += 1

    if horizontal_count != expected_horizontal:
        errors.append(
            f"path horizontal count {horizontal_count} != expected "
            f"{expected_horizontal}"
        )
    if vertical_count != expected_vertical:
        errors.append(
            f"path vertical count {vertical_count} != expected "
            f"{expected_vertical}"
        )
    if horizontal_meta != horizontal_count:
        errors.append(
            f"horizontal_steps metadata {horizontal_meta} != path count "
            f"{horizontal_count}"
        )
    if vertical_meta != vertical_count:
        errors.append(
            f"vertical_steps metadata {vertical_meta} != path count "
            f"{vertical_count}"
        )

    # Reject orthogonal self-touching between non-consecutive path vertices.
    path_index = {point: i for i, point in enumerate(path)}
    for i, (x, y) in enumerate(path):
        for neighbor in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
            j = path_index.get(neighbor)
            if j is not None and abs(i - j) > 1:
                errors.append(
                    f"path self-touches at indices {i} and {j}"
                )
                break
        if errors and errors[-1].startswith("path self-touches"):
            break

    # Reconstruct the complete conductor mask from fixed section + path.
    reconstructed = np.zeros((height, width), dtype=np.uint8)
    reconstructed[fixed_y_start:fixed_y_end + 1, feed_x] = 1
    for x, y in path:
        if 0 <= x < width and 0 <= y < height:
            reconstructed[y, x] = 1

    if not np.array_equal(mask.astype(np.uint8, copy=False), reconstructed):
        errors.append("stored mask does not exactly match fixed conductor + path")

    return errors


def main() -> int:
    args = parse_args()
    started = time.perf_counter()

    dataset_dir = args.dataset_dir.resolve()
    manifest_path = (
        args.manifest.resolve()
        if args.manifest is not None
        else dataset_dir / "dataset_manifest.json"
    )
    shards_dir = dataset_dir / "shards"
    report_path = (
        args.report.resolve()
        if args.report is not None
        else dataset_dir / "integrity_report.json"
    )

    report: dict[str, Any] = {
        "audit": "independent_consolidated_geometry_integrity_audit",
        "created_at": datetime.now().astimezone().isoformat(),
        "status": "FAILED",
        "dataset_directory": str(dataset_dir),
        "manifest_path": str(manifest_path),
        "shards_directory": str(shards_dir),
        "checks": {},
        "totals": {},
        "per_shard": [],
        "errors": [],
        "warnings": [],
    }

    temp_db = report_path.with_name(report_path.stem + "_digest_index.tmp.sqlite3")
    conn: sqlite3.Connection | None = None

    try:
        if not manifest_path.is_file():
            raise FileNotFoundError(f"Manifest not found: {manifest_path}")
        if not shards_dir.is_dir():
            raise FileNotFoundError(f"Shards directory not found: {shards_dir}")

        manifest = load_manifest(manifest_path)
        config = manifest.get("configuration")
        if not isinstance(config, dict):
            raise ValueError("Manifest configuration is missing.")

        layer_map = expected_layer_map(manifest)
        expected_totals = manifest.get("totals", {})
        expected_total = int(
            expected_totals.get(
                "unique_geometries_after_cross_layer_deduplication", -1
            )
        )
        expected_shards = int(expected_totals.get("shard_count", -1))
        expected_width = int(config["grid_width_mm"]) // int(config["cell_size_mm"])
        expected_height = int(config["grid_height_mm"]) // int(config["cell_size_mm"])

        shard_files = sorted(shards_dir.glob("geometry_shard_*.npz"))
        report["checks"]["manifest_status_passed"] = manifest.get("status") == "PASSED"
        report["checks"]["shard_directory_exists"] = True
        report["checks"]["manifest_shard_count_matches"] = (
            len(shard_files) == expected_shards
        )
        report["checks"]["manifest_grid_dimensions_valid"] = (
            expected_width > 0 and expected_height > 0
        )

        if not shard_files:
            raise ValueError("No geometry_shard_*.npz files found.")

        conn = sqlite3.connect(str(temp_db))
        conn.execute(
            "CREATE TABLE seen_masks (digest TEXT PRIMARY KEY, "
            "first_shard TEXT NOT NULL, first_local_index INTEGER NOT NULL)"
        )

        total_geometries = 0
        total_path_points = 0
        duplicate_masks = 0
        malformed_geometries = 0
        file_hashes: list[dict[str, Any]] = []
        per_layer_counts: Counter[int] = Counter()
        per_layer_errors: Counter[int] = Counter()
        shard_errors: list[str] = []

        for shard_number, shard_path in enumerate(shard_files):
            shard_record: dict[str, Any] = {
                "file": shard_path.name,
                "sha256": None,
                "status": "FAILED",
                "geometry_count": 0,
                "errors": [],
            }

            try:
                shard_record["sha256"] = sha256_file(shard_path)
                file_hashes.append(
                    {"file": shard_path.name, "sha256": shard_record["sha256"]}
                )

                with np.load(shard_path, allow_pickle=False) as archive:
                    keys = set(archive.files)
                    missing = sorted(REQUIRED_KEYS - keys)
                    extra = sorted(keys - REQUIRED_KEYS)
                    if missing:
                        raise ValueError(f"missing arrays: {missing}")
                    if extra:
                        shard_record["warnings"] = [
                            f"unexpected arrays present: {extra}"
                        ]

                    masks = archive["masks"]
                    horizontal = archive["horizontal_steps"]
                    vertical = archive["vertical_steps"]
                    source_index = archive["source_index"]
                    path_xy = archive["path_xy"]
                    offsets = archive["path_offsets"]

                    if masks.ndim != 3 or masks.shape[1:] != (
                        expected_height,
                        expected_width,
                    ):
                        raise ValueError(
                            f"masks shape {masks.shape}; expected "
                            f"(N, {expected_height}, {expected_width})"
                        )

                    count = int(masks.shape[0])
                    shard_record["geometry_count"] = count

                    for name, array in (
                        ("horizontal_steps", horizontal),
                        ("vertical_steps", vertical),
                        ("source_index", source_index),
                    ):
                        if array.ndim != 1 or len(array) != count:
                            raise ValueError(
                                f"{name} must be 1D with length {count}; "
                                f"got shape {array.shape}"
                            )
                        if not np.issubdtype(array.dtype, np.integer):
                            raise ValueError(
                                f"{name} must have integer dtype; got {array.dtype}"
                            )

                    if offsets.ndim != 1 or len(offsets) != count + 1:
                        raise ValueError(
                            f"path_offsets shape {offsets.shape}; expected {(count + 1,)}"
                        )
                    if not np.issubdtype(offsets.dtype, np.integer):
                        raise ValueError("path_offsets must have integer dtype")
                    if path_xy.ndim != 2 or path_xy.shape[1] != 2:
                        raise ValueError(
                            f"path_xy shape {path_xy.shape}; expected (P, 2)"
                        )
                    if not np.issubdtype(path_xy.dtype, np.integer):
                        raise ValueError("path_xy must have integer dtype")
                    if (
                        int(offsets[0]) != 0
                        or int(offsets[-1]) != len(path_xy)
                        or np.any(np.diff(offsets) < 0)
                    ):
                        raise ValueError("path_offsets are not valid monotonic offsets")

                    if count > args.expected_shard_size:
                        raise ValueError(
                            f"shard has {count} geometries, exceeding "
                            f"expected size {args.expected_shard_size}"
                        )
                    if shard_number < len(shard_files) - 1 and count != args.expected_shard_size:
                        shard_record["warnings"] = shard_record.get("warnings", []) + [
                            "non-final shard is not exactly the configured shard size"
                        ]

                    for local_index in range(count):
                        total_geometries += 1
                        global_index = total_geometries - 1
                        h_meta = int(horizontal[local_index])
                        v_meta = int(vertical[local_index])
                        source_id = int(source_index[local_index])
                        per_layer_counts[source_id] += 1

                        if source_id not in layer_map:
                            malformed_geometries += 1
                            fail(
                                shard_record["errors"],
                                f"geometry {local_index}: unknown source_index {source_id}",
                            )
                            continue

                        layer = layer_map[source_id]
                        if h_meta != layer["horizontal_steps_mm"]:
                            malformed_geometries += 1
                            fail(
                                shard_record["errors"],
                                f"geometry {local_index}: horizontal metadata "
                                f"{h_meta} != layer value {layer['horizontal_steps_mm']}",
                            )
                        if v_meta != layer["vertical_steps"]:
                            malformed_geometries += 1
                            fail(
                                shard_record["errors"],
                                f"geometry {local_index}: vertical metadata "
                                f"{v_meta} != layer value {layer['vertical_steps']}",
                            )

                        start = int(offsets[local_index])
                        end = int(offsets[local_index + 1])
                        total_path_points += end - start
                        one_path = path_xy[start:end]

                        if not args.skip_geometry_reconstruction:
                            geometry_errors = validate_single_geometry(
                                masks[local_index],
                                one_path,
                                h_meta,
                                v_meta,
                                layer["horizontal_steps_mm"],
                                layer["vertical_steps"],
                                config,
                            )
                            if geometry_errors:
                                malformed_geometries += 1
                                per_layer_errors[source_id] += 1
                                for message in geometry_errors[:5]:
                                    fail(
                                        shard_record["errors"],
                                        f"geometry {local_index}: {message}",
                                    )

                        # Canonicalize only the mask representation for hashing.
                        canonical = np.ascontiguousarray(
                            masks[local_index].astype(np.uint8, copy=False)
                        )
                        digest = hashlib.sha256(canonical.tobytes()).hexdigest()
                        try:
                            conn.execute(
                                "INSERT INTO seen_masks VALUES (?, ?, ?)",
                                (digest, shard_path.name, local_index),
                            )
                        except sqlite3.IntegrityError:
                            duplicate_masks += 1
                            fail(
                                shard_record["errors"],
                                f"duplicate mask digest at geometry {local_index}",
                            )

                conn.commit()
                shard_record["status"] = (
                    "PASSED" if not shard_record["errors"] else "FAILED"
                )

            except Exception as exc:
                fail(
                    shard_record["errors"],
                    f"{type(exc).__name__}: {exc}",
                )
                shard_errors.append(shard_path.name)

            report["per_shard"].append(shard_record)

        conn.commit()

        per_layer_report = []
        for source_id, layer in sorted(layer_map.items()):
            actual = int(per_layer_counts[source_id])
            expected = int(layer["expected_count"])
            per_layer_report.append(
                {
                    "source_index": source_id,
                    "layer": layer["layer"],
                    "expected_count": expected,
                    "actual_count": actual,
                    "geometry_errors": int(per_layer_errors[source_id]),
                    "count_matches": actual == expected,
                }
            )

        all_shards_passed = all(
            item["status"] == "PASSED" for item in report["per_shard"]
        )
        layer_counts_passed = all(item["count_matches"] for item in per_layer_report)
        total_matches = total_geometries == expected_total
        no_duplicates = duplicate_masks == 0
        geometry_passed = malformed_geometries == 0
        all_shards_have_hash = all(item["sha256"] for item in report["per_shard"])

        report["checks"].update(
            {
                "all_shards_readable_and_schema_valid": all_shards_passed,
                "all_shards_have_sha256": all_shards_have_hash,
                "total_geometry_count_matches_manifest": total_matches,
                "per_layer_counts_match_manifest": layer_counts_passed,
                "no_duplicate_masks": no_duplicates,
                "all_geometry_paths_reconstruct_masks": (
                    True if args.skip_geometry_reconstruction else geometry_passed
                ),
                "path_metadata_and_layer_constraints_valid": (
                    True if args.skip_geometry_reconstruction else geometry_passed
                ),
            }
        )

        report["totals"] = {
            "expected_geometries": expected_total,
            "audited_geometries": total_geometries,
            "duplicate_masks": duplicate_masks,
            "geometries_with_errors": malformed_geometries,
            "path_points": total_path_points,
            "expected_shards": expected_shards,
            "audited_shards": len(shard_files),
            "sha256_shards": len(file_hashes),
        }
        report["per_layer"] = per_layer_report
        report["shard_sha256"] = file_hashes
        report["geometry_reconstruction_skipped"] = bool(
            args.skip_geometry_reconstruction
        )

        checks_passed = all(
            value is True for value in report["checks"].values()
        )
        report["status"] = "PASSED" if checks_passed else "FAILED"

    except Exception as exc:
        fail(report["errors"], f"{type(exc).__name__}: {exc}")
        report["traceback"] = traceback.format_exc()

    finally:
        if conn is not None:
            conn.close()
        if temp_db.exists():
            try:
                temp_db.unlink()
            except OSError:
                report["warnings"].append(
                    f"Could not remove temporary digest index: {temp_db}"
                )

        report["elapsed_seconds"] = round(time.perf_counter() - started, 3)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        temp_report = report_path.with_suffix(report_path.suffix + ".tmp")
        with temp_report.open("w", encoding="utf-8") as handle:
            json.dump(report, handle, indent=2)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_report, report_path)

    print("=" * 76)
    print("INDEPENDENT CONSOLIDATED DATASET INTEGRITY AUDIT")
    print("=" * 76)
    print(f"Status: {report['status']}")
    for key, value in report.get("totals", {}).items():
        print(f"{key.replace('_', ' ').title()}: {value}")
    print("\nChecks:")
    for key, value in report.get("checks", {}).items():
        print(f"  {'PASS' if value else 'FAIL'}  {key}")
    if report.get("errors"):
        print("\nErrors:")
        for error in report["errors"]:
            print(f"  - {error}")
    failed_shards = [
        item for item in report.get("per_shard", [])
        if item["status"] != "PASSED"
    ]
    if failed_shards:
        print("\nFailed shards (first 10):")
        for item in failed_shards[:10]:
            print(f"  {item['file']}: {item['errors'][:3]}")
    print(f"\nReport: {report_path}")
    print(f"Elapsed: {report['elapsed_seconds']} seconds")

    return 0 if report["status"] == "PASSED" else 1


if __name__ == "__main__":
    raise SystemExit(main())
