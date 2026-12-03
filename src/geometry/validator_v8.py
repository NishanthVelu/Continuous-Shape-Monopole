from __future__ import annotations

import numpy as np

from config.geometry_config import GeometryConfig
from src.geometry.connected_enumerator_v8 import validate_extension, graph_metrics


def validate_v8_geometry(extension_mask, config: GeometryConfig, expected_pixels: int):
    """Public validator entry point for Rule Version 8."""
    return validate_extension(extension_mask, config, expected_pixels)


def describe_topology(full_mask: np.ndarray) -> dict:
    """Return branch-point and independent-cycle statistics."""
    return graph_metrics(full_mask)
