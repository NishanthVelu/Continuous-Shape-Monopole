from dataclasses import dataclass


@dataclass(frozen=True)
class GeometryConfig:
    # Grid
    grid_width_mm: int = 80
    grid_height_mm: int = 20
    cell_size_mm: int = 1

    # Fixed vertical antenna
    vertical_x: int = 31
    vertical_length_mm: int = 12

    # VA connection coordinate: (x, y), zero-based cell indices
    connection_x: int = 31
    connection_y: int = 13

    # Forbidden regions
    left_forbidden_width_mm: int = 2
    right_forbidden_width_mm: int = 2

    # HA constraints
    min_ha_thickness_mm: int = 1
    max_ha_thickness_mm: int = 4
    max_ha_length_mm: int = 50

    @property
    def width_cells(self):
        return self.grid_width_mm // self.cell_size_mm

    @property
    def height_cells(self):
        return self.grid_height_mm // self.cell_size_mm

    @property
    def vertical_length_cells(self):
        return self.vertical_length_mm // self.cell_size_mm

    @property
    def vertical_top_y(self):
        return self.height_cells - self.vertical_length_cells

    @property
    def vertical_bottom_y(self):
        return self.height_cells - 1

    @property
    def left_forbidden_cells(self):
        return self.left_forbidden_width_mm // self.cell_size_mm

    @property
    def right_forbidden_start_x(self):
        return self.width_cells - (
            self.right_forbidden_width_mm // self.cell_size_mm
        )

    def validate_config(self):
        if self.grid_width_mm % self.cell_size_mm:
            raise ValueError("Grid width must be divisible by cell size.")

        if self.grid_height_mm % self.cell_size_mm:
            raise ValueError("Grid height must be divisible by cell size.")

        if self.vertical_length_mm > self.grid_height_mm:
            raise ValueError("VA length cannot exceed grid height.")

        if self.connection_x != self.vertical_x:
            raise ValueError("Connection X must match the VA column.")

        if not (
            self.vertical_top_y <= self.connection_y
            <= self.vertical_bottom_y
        ):
            raise ValueError("Connection point must lie on the VA.")

        if not (
            0 <= self.connection_x < self.width_cells
            and 0 <= self.connection_y < self.height_cells
        ):
            raise ValueError("Connection point is outside the grid.")

        if self.min_ha_thickness_mm < 1:
            raise ValueError("Minimum HA thickness must be at least 1 mm.")

        if self.max_ha_thickness_mm < self.min_ha_thickness_mm:
            raise ValueError("Invalid HA thickness range.")

        if self.max_ha_length_mm < 1:
            raise ValueError("Maximum HA length must be positive.")


CONFIG = GeometryConfig()
CONFIG.validate_config()