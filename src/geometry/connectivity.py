
from collections import deque
import numpy as np


NEIGHBOURS = (
    (1, 0),
    (-1, 0),
    (0, 1),
    (0, -1),
)


def get_neighbours(x, y, width, height):
    for dx, dy in NEIGHBOURS:
        nx = x + dx
        ny = y + dy

        if 0 <= nx < width and 0 <= ny < height:
            yield nx, ny


def is_connected(mask):
    """Check whether all occupied pixels form one connected component."""

    mask = np.asarray(mask)

    if mask.ndim != 2:
        return False

    occupied = np.argwhere(mask == 1)

    if len(occupied) == 0:
        return False

    height, width = mask.shape

    start_y, start_x = occupied[0]

    visited = {(int(start_x), int(start_y))}

    queue = deque([(int(start_x), int(start_y))])

    while queue:
        x, y = queue.popleft()

        for nx, ny in get_neighbours(x, y, width, height):

            if mask[ny, nx] != 1:
                continue

            if (nx, ny) in visited:
                continue

            visited.add((nx, ny))
            queue.append((nx, ny))

    return len(visited) == len(occupied)


def is_unbranched_path(mask):
    """
    Check whether occupied pixels form a single simple path.

    A valid path must:
    - Be connected.
    - Have exactly two endpoints.
    - Have no node with degree greater than two.
    """

    mask = np.asarray(mask)

    if not is_connected(mask):
        return False

    height, width = mask.shape
    degrees = []

    for y, x in np.argwhere(mask == 1):

        degree = sum(
            mask[ny, nx] == 1
            for nx, ny in get_neighbours(
                int(x), int(y), width, height
            )
        )

        degrees.append(int(degree))

    endpoints = sum(degree == 1 for degree in degrees)

    if any(degree > 2 for degree in degrees):
        return False

    return endpoints == 2
