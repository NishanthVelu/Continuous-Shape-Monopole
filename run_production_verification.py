from __future__ import annotations

import argparse
import json
import sys
import time
import tracemalloc
from collections import Counter
from dataclasses import asdict, is_dataclass
from datetime import datetime
from pathlib import Path

import numpy as np

from config.geometry_config import GeometryConfig
from src.geometry.enumerator import iter_geometries
from src.geometry.validator import validate_geometry


def parse_args():
    parser = argparse.ArgumentParser(
        description="Production geometry generation, coverage and integrity audit."
    )

    parser.add_argument(
        "--horizontal-lengths",
        nargs="+",
        type=int,
        default=[4, 8, 12],
    )

    parser.add_argument(
        "--max-vertical-steps",
        type=int,
        default=6,
    )

    parser.add_argument(
        "--exact-vertical-steps",
        type=int,
        default=None,
        help="Enumerate only geometries with this exact vertical movement count.",
    )

    parser.add_argument(
        "--max-results-per-length",
        type=int,
        default=1000,
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/production_verification"),
    )

    return parser.parse_args()


def verify_result(
    result,
    config,
    horizontal_length_mm,
    max_vertical_steps,
    exact_vertical_steps=None,
):
    """Validate geometry structure, movement budgets and mask/path agreement."""

    mask = np.asarray(result["mask"])
    path = result["path"]

    errors = []

    expected_shape = (config.height_cells, config.width_cells)

    if mask.shape != expected_shape:
        errors.append(
            f"Incorrect mask shape: {mask.shape}; expected {expected_shape}."
        )
        return False, errors

    if not np.all(np.isin(mask, [0, 1])):
        errors.append("Mask contains values other than 0 and 1.")

    if result["horizontal_steps"] != horizontal_length_mm:
        errors.append("Horizontal movement count does not match requested budget.")

    if result["vertical_steps"] > max_vertical_steps:
        errors.append("Vertical movement count exceeds configured limit.")

    actual_vertical_steps = sum(
        path[index][1] != path[index - 1][1]
        for index in range(1, len(path))
    )

    if actual_vertical_steps != result["vertical_steps"]:
        errors.append(
            "Reported vertical movement count does not match the path."
        )

    if (
        exact_vertical_steps is not None
        and actual_vertical_steps != exact_vertical_steps
    ):
        errors.append(
            f"Expected exactly {exact_vertical_steps} vertical steps, "
            f"found {actual_vertical_steps}."
        )

    if len(path) != len(set(path)):
        errors.append("Path contains repeated coordinates.")

    for x, y in path:
        if not (0 <= x < config.width_cells and 0 <= y < config.height_cells):
            errors.append(f"Path coordinate outside grid: {(x, y)}")
            break

        # The extension path begins at the fixed radiator's physical top edge
        # (Y=12 mm); internally its seed is the last occupied cell (x=10,y=11).
        # Only the fixed radiator overlaps the bottom forbidden strip.
        if (x < config.left_forbidden_width_cells
                or y < config.bottom_forbidden_height_cells):
            errors.append(f"Path enters forbidden region at {(x, y)}")
            break

    if errors:
        return False, errors

    validation = validate_geometry(
        mask,
        config,
        expected_horizontal_length_mm=horizontal_length_mm,
        path=path,
    )

    if not validation.get("valid", False):
        errors.extend(
            validation.get("errors", ["Project validator rejected geometry."])
        )

    return len(errors) == 0, errors


def verify_saved_dataset(
    dataset_path,
    expected_masks,
    expected_horizontal,
    expected_vertical,
    expected_paths,
    expected_offsets,
    config,
    max_vertical_steps,
    exact_vertical_steps=None,
):
    """Reload the NPZ and independently check its structure and geometries."""

    start = time.perf_counter()

    with np.load(dataset_path, allow_pickle=False) as saved:
        masks = saved["masks"].copy()
        horizontal = saved["horizontal_steps"].copy()
        vertical = saved["vertical_steps"].copy()
        paths = saved["path_xy"].copy()
        offsets = saved["path_offsets"].copy()

    checks = {
        "mask_array_matches_original": np.array_equal(masks, expected_masks),
        "horizontal_steps_match_original": np.array_equal(
            horizontal, expected_horizontal
        ),
        "vertical_steps_match_original": np.array_equal(
            vertical, expected_vertical
        ),
        "path_coordinates_match_original": np.array_equal(
            paths, expected_paths
        ),
        "path_offsets_match_original": np.array_equal(
            offsets, expected_offsets
        ),
    }

    expected_count = len(masks)

    if masks.shape != (
        expected_count,
        config.height_cells,
        config.width_cells,
    ):
        checks["mask_dimensions_correct"] = False
    else:
        checks["mask_dimensions_correct"] = True

    checks["metadata_lengths_correct"] = (
        len(horizontal) == expected_count
        and len(vertical) == expected_count
    )

    checks["path_offsets_valid"] = (
        len(offsets) == expected_count + 1
        and len(offsets) > 0
        and offsets[0] == 0
        and offsets[-1] == len(paths)
        and np.all(np.diff(offsets) >= 0)
    )

    revalidated = 0
    revalidation_errors = []

    if checks["path_offsets_valid"] and checks["metadata_lengths_correct"]:
        for index in range(expected_count):
            start_index = int(offsets[index])
            end_index = int(offsets[index + 1])

            path = [
                tuple(map(int, point))
                for point in paths[start_index:end_index]
            ]

            result = {
                "mask": masks[index],
                "path": path,
                "horizontal_steps": int(horizontal[index]),
                "vertical_steps": int(vertical[index]),
            }

            is_valid, errors = verify_result(
                result,
                config,
                int(horizontal[index]),
                max_vertical_steps,
                exact_vertical_steps,
            )

            if not is_valid:
                revalidation_errors.append(
                    {
                        "geometry_index": index,
                        "errors": errors,
                    }
                )
            else:
                revalidated += 1

    checks["all_saved_geometries_revalidated"] = (
        revalidated == expected_count and not revalidation_errors
    )

    elapsed = time.perf_counter() - start

    return {
        "passed": all(checks.values()),
        "checks": checks,
        "geometries_revalidated": revalidated,
        "revalidation_errors": revalidation_errors[:20],
        "reload_and_revalidation_seconds": round(elapsed, 6),
    }


def main():
    args = parse_args()

    if args.max_vertical_steps < 0:
        raise ValueError("--max-vertical-steps cannot be negative.")

    if args.exact_vertical_steps is not None:
        if not 0 <= args.exact_vertical_steps <= args.max_vertical_steps:
            raise ValueError(
                "--exact-vertical-steps must be between 0 and "
                "--max-vertical-steps."
            )

    if args.max_results_per_length < 1:
        raise ValueError("--max-results-per-length must be at least 1.")

    if not args.horizontal_lengths:
        raise ValueError("At least one horizontal length is required.")

    if len(set(args.horizontal_lengths)) != len(args.horizontal_lengths):
        raise ValueError("Horizontal lengths must not contain duplicates.")

    config = GeometryConfig()
    config.validate()

    for length_mm in args.horizontal_lengths:
        config.validate_horizontal_length(length_mm)

    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = args.output_dir / f"run_{run_id}"
    run_dir.mkdir(parents=True, exist_ok=True)

    masks = []
    horizontal_steps_list = []
    vertical_steps_list = []
    flattened_paths = []
    path_offsets = [0]

    seen_masks = set()

    total_yielded = 0
    total_valid_candidates = 0
    total_valid_unique = 0
    total_invalid = 0
    total_duplicates = 0

    per_length_results = []

    tracemalloc.start()
    overall_start = time.perf_counter()

    print("\n" + "=" * 72)
    print("PRODUCTION GEOMETRY COVERAGE AND INTEGRITY AUDIT")
    print("=" * 72)
    print(f"Grid: {config.width_cells} x {config.height_cells} cells")
    print(f"Horizontal lengths: {args.horizontal_lengths}")
    print(f"Maximum vertical steps: {args.max_vertical_steps}")
    print(f"Exact vertical steps: {args.exact_vertical_steps}")
    print(f"Result cap per length: {args.max_results_per_length}")
    print(f"Output: {run_dir.resolve()}")

    for length_mm in args.horizontal_lengths:

        print("\n" + "-" * 72)
        print(f"Horizontal movement budget: {length_mm} mm")
        print("-" * 72)

        # Do not apply max_results inside the enumerator.
        # This lets us check whether another result exists after the cap.
        iterator = iter_geometries(
            config,
            horizontal_length_mm=length_mm,
            max_results=None,
            max_vertical_steps=args.max_vertical_steps,
            exact_vertical_steps=args.exact_vertical_steps,
        )

        yielded = 0
        valid_candidates = 0
        valid_unique = 0
        invalid = 0
        duplicates = 0

        vertical_distribution = Counter()
        unique_vertical_distribution = Counter()

        enumeration_seconds = 0.0
        validation_seconds = 0.0
        enumeration_exhausted = False
        additional_result_available = False

        while yielded < args.max_results_per_length:

            next_start = time.perf_counter()

            try:
                result = next(iterator)
            except StopIteration:
                enumeration_seconds += time.perf_counter() - next_start
                enumeration_exhausted = True
                break

            enumeration_seconds += time.perf_counter() - next_start

            yielded += 1
            total_yielded += 1

            vertical_steps = int(result["vertical_steps"])
            vertical_distribution[str(vertical_steps)] += 1

            validation_start = time.perf_counter()

            is_valid, errors = verify_result(
                result,
                config,
                length_mm,
                args.max_vertical_steps,
                args.exact_vertical_steps,
            )

            validation_seconds += time.perf_counter() - validation_start

            if not is_valid:
                invalid += 1
                total_invalid += 1

                print(
                    f"INVALID geometry #{yielded}: "
                    + "; ".join(errors)
                )
                continue

            valid_candidates += 1
            total_valid_candidates += 1

            mask = np.asarray(result["mask"], dtype=np.uint8)
            mask_key = mask.tobytes()

            if mask_key in seen_masks:
                duplicates += 1
                total_duplicates += 1
                continue

            seen_masks.add(mask_key)

            path = [tuple(point) for point in result["path"]]

            masks.append(mask.copy())
            horizontal_steps_list.append(int(result["horizontal_steps"]))
            vertical_steps_list.append(vertical_steps)

            for x, y in path:
                flattened_paths.append((int(x), int(y)))

            path_offsets.append(len(flattened_paths))

            unique_vertical_distribution[str(vertical_steps)] += 1

            valid_unique += 1
            total_valid_unique += 1

        # Probe one extra result to establish whether the search
        # actually ended or was stopped by the configured result cap.
        if not enumeration_exhausted:
            next_start = time.perf_counter()

            try:
                next(iterator)
                additional_result_available = True
            except StopIteration:
                enumeration_exhausted = True

            enumeration_seconds += time.perf_counter() - next_start

        limit_reached = (
            yielded >= args.max_results_per_length
            and additional_result_available
        )

        result_record = {
            "horizontal_length_mm": length_mm,
            "yielded_and_inspected": yielded,
            "valid_candidates": valid_candidates,
            "valid_unique": valid_unique,
            "invalid": invalid,
            "duplicates": duplicates,
            "vertical_step_distribution": dict(
                sorted(vertical_distribution.items(), key=lambda item: int(item[0]))
            ),
            "unique_vertical_step_distribution": dict(
                sorted(
                    unique_vertical_distribution.items(),
                    key=lambda item: int(item[0]),
                )
            ),
            "enumeration_seconds": round(enumeration_seconds, 6),
            "validation_seconds": round(validation_seconds, 6),
            "enumeration_complete": enumeration_exhausted,
            "result_limit_reached_with_more_available": limit_reached,
        }

        per_length_results.append(result_record)

        print(f"Yielded and inspected: {yielded}")
        print(f"Valid candidates: {valid_candidates}")
        print(f"Valid unique geometries: {valid_unique}")
        print(f"Invalid: {invalid}")
        print(f"Duplicates: {duplicates}")
        print(f"Vertical-step distribution: {dict(vertical_distribution)}")
        print(f"Unique vertical-step distribution: {dict(unique_vertical_distribution)}")
        print(f"Enumeration time: {enumeration_seconds:.4f} seconds")
        print(f"Validation time: {validation_seconds:.4f} seconds")
        print(f"Enumeration complete: {enumeration_exhausted}")
        print(f"More results available after cap: {additional_result_available}")

    # Prepare dataset arrays.
    if masks:
        mask_array = np.stack(masks).astype(np.uint8)
    else:
        mask_array = np.empty(
            (0, config.height_cells, config.width_cells),
            dtype=np.uint8,
        )

    horizontal_array = np.asarray(horizontal_steps_list, dtype=np.int32)
    vertical_array = np.asarray(vertical_steps_list, dtype=np.int32)
    path_array = np.asarray(flattened_paths, dtype=np.int32).reshape(-1, 2)
    offsets_array = np.asarray(path_offsets, dtype=np.int64)

    dataset_path = run_dir / "verified_geometries.npz"

    save_start = time.perf_counter()

    np.savez_compressed(
        dataset_path,
        masks=mask_array,
        horizontal_steps=horizontal_array,
        vertical_steps=vertical_array,
        path_xy=path_array,
        path_offsets=offsets_array,
    )

    save_seconds = time.perf_counter() - save_start

    # Reload the dataset and validate the saved geometries again.
    reload_report = verify_saved_dataset(
        dataset_path,
        mask_array,
        horizontal_array,
        vertical_array,
        path_array,
        offsets_array,
        config,
        args.max_vertical_steps,
        args.exact_vertical_steps,
    )

    total_seconds = time.perf_counter() - overall_start

    current_memory, peak_memory = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    config_data = (
        asdict(config) if is_dataclass(config) else vars(config)
    )

    all_searches_complete = all(
        item["enumeration_complete"]
        for item in per_length_results
    )

    report = {
        "run_id": run_id,
        "status": (
            "PASSED"
            if total_invalid == 0 and reload_report["passed"]
            else "FAILED"
        ),
        "grid_cells": {
            "width": config.width_cells,
            "height": config.height_cells,
        },
        "configuration": config_data,
        "generation_limits": {
            "horizontal_lengths_mm": args.horizontal_lengths,
            "max_vertical_steps": args.max_vertical_steps,
            "exact_vertical_steps": args.exact_vertical_steps,
            "max_results_per_length": args.max_results_per_length,
        },
        "totals": {
            "yielded_and_inspected": total_yielded,
            "valid_candidates": total_valid_candidates,
            "valid_unique": total_valid_unique,
            "invalid": total_invalid,
            "duplicates": total_duplicates,
        },
        "coverage": {
            "all_horizontal_length_searches_complete": all_searches_complete,
            "all_result_caps_clear": not any(
                item["result_limit_reached_with_more_available"]
                for item in per_length_results
            ),
            "per_horizontal_length": per_length_results,
        },
        "dataset_integrity": reload_report,
        "timing": {
            "dataset_save_seconds": round(save_seconds, 6),
            "dataset_reload_and_revalidation_seconds": (
                reload_report["reload_and_revalidation_seconds"]
            ),
            "total_seconds": round(total_seconds, 6),
        },
        "memory": {
            "current_tracemalloc_mb": round(
                current_memory / (1024 ** 2), 3
            ),
            "peak_tracemalloc_mb": round(
                peak_memory / (1024 ** 2), 3
            ),
            "note": (
                "Python allocation tracing; this is not a complete measure "
                "of process RAM or all native NumPy allocations."
            ),
        },
        "dataset": dataset_path.name,
        "dataset_geometries": int(len(mask_array)),
    }

    report_path = run_dir / "verification_report.json"

    with report_path.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=4, default=str)

    print("\n" + "=" * 72)
    print("FINAL AUDIT SUMMARY")
    print("=" * 72)
    print(f"Status: {report['status']}")
    print(f"Yielded and inspected: {total_yielded}")
    print(f"Valid candidates: {total_valid_candidates}")
    print(f"Valid unique geometries: {total_valid_unique}")
    print(f"Invalid: {total_invalid}")
    print(f"Duplicates: {total_duplicates}")
    print(f"All searches complete: {all_searches_complete}")
    print(f"Dataset reload integrity: {reload_report['passed']}")
    print(f"Dataset geometries revalidated: {reload_report['geometries_revalidated']}")
    print(f"Dataset save time: {save_seconds:.4f} seconds")
    print(
        "Dataset reload/revalidation time: "
        f"{reload_report['reload_and_revalidation_seconds']:.4f} seconds"
    )
    print(f"Total time: {total_seconds:.4f} seconds")
    print(f"Peak traced Python memory: {peak_memory / (1024 ** 2):.3f} MB")
    print(f"\nDataset: {dataset_path.resolve()}")
    print(f"Report:  {report_path.resolve()}")

    if not all_searches_complete:
        print(
            "\nCOVERAGE NOTE: At least one search had more results "
            "available after reaching its configured cap."
        )

    if not reload_report["passed"]:
        print("\nDATASET INTEGRITY CHECK FAILED.")
        print(json.dumps(reload_report, indent=2))

    if total_invalid or not reload_report["passed"]:
        return 1

    print("\nGeometry validation and dataset integrity checks passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
