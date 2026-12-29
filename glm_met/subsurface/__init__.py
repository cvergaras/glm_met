"""Subsurface (aquifer/soil) temperature data, for GLM sediment or groundwater-
model initial conditions -- separate from the met.csv forcing built by
glm_met.sources.

Phase 1 (this module): point extraction from Benz et al. (2024)'s published
subsurface temperature rasters. See glm_met.subsurface.benz.
Phase 2 (not yet implemented): reconstruct a continuous depth profile from
first principles (Benz et al.'s own periodic heat-conduction model), anchored
to a met source's own fetched surface/soil temperature time series instead of
their precomputed rasters.
"""
from .benz import LAYERS, fetch_benz_layers

__all__ = ['fetch_benz_layers', 'LAYERS']
