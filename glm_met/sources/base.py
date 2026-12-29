import abc
from datetime import date, timedelta


class MetSource(abc.ABC):
    """A meteorological data source.

    Implementations return a pandas DataFrame with the normalized GLM schema:
    time (naive local time), AirTemp (degC), ShortWave (W/m2), LongWave (W/m2),
    RelHum (%), WindSpeed (m/s), Rain (m/day), Snow (m/day water-equivalent),
    and optionally SoilTemp (degC) and Cloud (fraction 0-1).
    """

    name = None
    timestep = 'hourly'
    # Days by which the source trails real time. Reanalyses are produced in
    # batches, so 'today' is never available: ERA5 runs about five days behind,
    # BARRA-C2 about five months. Subclasses override.
    production_lag_days = 0
    # Where an hourly flux or accumulation (radiation, rain) is stamped: 'end'
    # when the value at HH is the mean over the preceding hour (Open-Meteo,
    # ERA5), 'start' when it covers the hour that follows. Projections that
    # splice other data on match this so the diurnal cycle does not jump.
    flux_stamp = 'end'

    @abc.abstractmethod
    def fetch(self, lat, lon, start, end, tz_offset):
        """Fetch data for a point and date range (YYYY-MM-DD strings)."""

    def available_until(self):
        """Last date this source can supply observations for.

        Anything after this has to come from a projection rather than a
        reanalysis, so it is the date the projection splice happens at.
        """
        return date.today() - timedelta(days=self.production_lag_days)
