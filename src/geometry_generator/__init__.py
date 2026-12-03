"""Official geometry generation API for Continuous Shape Monopole."""

from .generator import GeometryGenerator
from .validator import (
    create_fixed_va,
    create_forbidden_mask,
    is_connected,
    validate_geometry,
)

__all__ = [
    "GeometryGenerator",
    "create_fixed_va",
    "create_forbidden_mask",
    "is_connected",
    "validate_geometry",
]
