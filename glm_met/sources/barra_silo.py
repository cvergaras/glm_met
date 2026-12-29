"""BARRA-C2 hourly data with precipitation amounts from SILO."""

import pandas as pd

from ..precip import disaggregate_daily, print_summary
from .barra import BarraSource
from .base import MetSource
from .silo import _fetch_silo_daily, print_nearest_stations

# Mean difference from SILO above which the grid cell is suspect, usually
# because its elevation differs from the site's.
TEMP_WARN_C = 1.0
SHORTWAVE_WARN = 0.10


class BarraSiloSource(MetSource):
    """BARRA-C2 for everything except how much rain and snow falls.

    BARRA-C2 does not assimilate rain gauges and can be far too wet (about 50%
    at Mt Goldsworthy over 1985-2014). SILO's daily totals are interpolated
    from gauges, so they set the amount, and BARRA the hour and the phase.
    """

    name = 'barra-silo'
    timestep = 'hourly'
    production_lag_days = BarraSource.production_lag_days
    flux_stamp = BarraSource.flux_stamp

    def __init__(self, email, workers=None):
        self.email = email
        self.barra = BarraSource(workers=workers)
        self.processing = {}

    def fetch(self, lat, lon, start, end, tz_offset):
        start_ts, end_ts = pd.Timestamp(start), pd.Timestamp(end)
        # A day either side, so the 9 am gauge days at both ends are whole.
        pad_start = (start_ts - pd.Timedelta(days=1)).strftime('%Y-%m-%d')
        pad_end = (end_ts + pd.Timedelta(days=1)).strftime('%Y-%m-%d')
        base = self.barra.fetch(lat, lon, pad_start, pad_end, tz_offset)
        print_nearest_stations(lat, lon)
        daily = _fetch_silo_daily(lat, lon, pad_start, pad_end, self.email)

        df, summary = disaggregate_daily(base, daily['rain_m'] * 1000.0,
                                         self.flux_stamp)
        print_summary(summary, 'BARRA-C2')
        self.processing = {
            'precipitation': 'SILO daily totals (9 am to 9 am) on BARRA-C2 '
                             'hourly timing and snow share',
            'other_variables': 'BARRA-C2',
            'summary': summary,
            'silo_check': self._check(base, daily),
        }
        keep = ((df['time'] >= start_ts)
                & (df['time'] <= end_ts + pd.Timedelta(hours=23)))
        return df[keep].reset_index(drop=True)

    @staticmethod
    def _check(base, daily):
        """Compare the variables SILO also has, which are not adjusted."""
        by_day = base.groupby(base['time'].dt.normalize())
        temp = by_day['AirTemp'].agg(['max', 'min']).mean(axis=1)
        pair = pd.concat({'barra': temp, 'silo': daily['temp_mean']}, axis=1).dropna()
        sun = pd.concat({'barra': by_day['ShortWave'].mean(),
                         'silo': daily['rad_wm2']}, axis=1).dropna()
        if pair.empty or sun.empty:
            return None
        offset = float((pair['barra'] - pair['silo']).mean())
        ratio = float(sun['barra'].mean() / sun['silo'].mean())
        print(f"[INFO] BARRA-C2 against SILO (not adjusted): air temperature "
              f"{offset:+.2f} degC, shortwave {100 * (ratio - 1):+.0f}%")
        if abs(offset) > TEMP_WARN_C:
            print("[WARN] BARRA-C2 temperature is far from SILO's here. Check the "
                  "elevation of the site against both grids: it also decides "
                  "whether precipitation falls as snow.")
        if abs(ratio - 1) > SHORTWAVE_WARN:
            print("[WARN] BARRA-C2 shortwave is far from SILO's here.")
        return {'air_temperature_offset_degC': round(offset, 2),
                'shortwave_ratio': round(ratio, 3)}
