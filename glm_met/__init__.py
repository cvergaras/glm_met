"""Build GLM meteorological forcing files from Open-Meteo, SILO, BARRA-C2 or Google Earth Engine."""

__version__ = '0.2.0'


def fetch_met(lat, lon, start, end, tz_offset=0, source='openmeteo',
              rain_units='m/day', keep_cloud=False, snow_units=None, **options):
    """Fetch meteorological data and return a GLM-ready DataFrame.

    Parameters mirror the CLI: source is 'openmeteo' (default), 'silo'
    (needs email=...), 'barra' (Australia only, no account needed),
    'barra-silo' (BARRA-C2 with SILO rain and snow totals; needs email=...) or
    'gee' (needs project=...); start/end are 'YYYY-MM-DD' strings;
    tz_offset is the GLM timezone (hours from UTC). snow_units is 'depth' (what
    GLM reads; default for barra-silo) or 'water-equivalent' (default otherwise).
    """
    from .core import finalize
    from .sources import get_source

    src = get_source(source, **options)
    df = src.fetch(lat, lon, start, end, tz_offset)
    if snow_units is None:
        snow_units = 'depth' if source == 'barra-silo' else 'water-equivalent'
    return finalize(df, rain_units=rain_units, keep_cloud=keep_cloud,
                    snow_units=snow_units)


__all__ = ['fetch_met', '__version__']
