
import numpy as np


def create_forbidden_mask(config):
    """
    Create the fixed L-shaped forbidden region.

    Left strip:
        x = 0 to left_forbidden_width_cells - 1

    Bottom strip:
        y = 0 to bottom_forbidden_height_cells - 1
    """

    config.validate()

    mask = np.zeros(
        (config.height_cells, config.width_cells),
        dtype=bool
    )

    # Leftmost forbidden strip
    mask[:, :config.left_forbidden_width_cells] = True

    # Bottommost forbidden strip
    mask[:config.bottom_forbidden_height_cells, :] = True

    return mask


def create_fixed_antenna_mask(config):
    """
    Create the fixed 12 mm vertical antenna.

    The first antenna pixel starts immediately above
    the bottom forbidden region.
    """

    config.validate()

    mask = np.zeros(
        (config.height_cells, config.width_cells),
        dtype=np.uint8
    )

    x = config.feed_x_cell

    y_start = config.vertical_start_y
    y_end = config.vertical_end_y

    mask[y_start:y_end + 1, x] = 1

    return mask


def create_base_geometry(config):
    """Construct the complete initial geometry."""

    forbidden_mask = create_forbidden_mask(config)

    fixed_mask = create_fixed_antenna_mask(config)

    # The fixed 12 mm radiator intentionally occupies y=0..11.
    # The bottom 2 mm forbidden strip is a restriction on NEW extension
    # cells, not on the pre-existing fixed antenna. Keep both masks separate;
    # available_mask excludes either occupied or forbidden cells.
    available_mask = ~(forbidden_mask | (fixed_mask == 1))

    return {
        "forbidden_mask": forbidden_mask,
        "fixed_mask": fixed_mask,
        "available_mask": available_mask,
        "anchor": config.anchor,
        "feed_point": config.feed_point,
    }
