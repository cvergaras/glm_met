"""Climate projection support: change factors, ensemble cases and water-year tiling.

Used when a requested simulation period runs past the end of the observed
record. See `glm_met.sources.projection.ProjectionSource` for how the pieces
fit together.
"""

from .deltas import ChangeFactors, observed_epoch_offsets
from .futures import ClimateFutures, region_for, select_factors
from .wateryear import tile_water_year, water_year_start_for

__all__ = [
    'ChangeFactors',
    'ClimateFutures',
    'observed_epoch_offsets',
    'region_for',
    'select_factors',
    'tile_water_year',
    'water_year_start_for',
]
