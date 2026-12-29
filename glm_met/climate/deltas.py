"""Monthly change factors and their application to a met series.

Delta change ("change factor") scaling is the method CSIRO and the Bureau use
to build their application-ready projection datasets: take observations, and
shift or scale them by the change a climate model projects between a reference
period and a future one. It is used here for the same reason they use it --
raw GCM/RCM output has neither the site-scale realism nor the complete
variable set GLM's surface flux scheme needs.

Factors are monthly, so the seasonal structure of the change survives: warming
is not uniform through the year, and neither is the rainfall response.
"""

import json
import os
import time

import numpy as np
import pandas as pd
import requests

# How each variable responds to its factor. Temperature shifts; the rest scale,
# because a multiplicative change keeps them non-negative and preserves the
# shape of their distribution.
VARIABLE_MODES = {
    'AirTemp': 'add',
    'Rain': 'mul',
    'ShortWave': 'mul',
    'RelHum': 'mul',
    'WindSpeed': 'mul',
}

# The reference period the published factors are computed against. This is the
# window CSIRO/BOM use for their application-ready products.
REFERENCE_PERIOD = (1985, 2014)

# Time-slice window centres, and the global warming levels the ACS/NCRA
# products publish 20-year windows for.
PERIOD_CENTRES = {2050: (2035, 2064), 2085: (2070, 2099)}
WARMING_LEVELS = (1.5, 2.0, 3.0, 4.0)

# CMIP6 scenarios end here; the ScenarioMIP extensions that run to 2300 have no
# Australian downscaling, so there is nothing to interpolate towards past this.
PROJECTION_END_YEAR = 2100

# Approximate central year each global warming level is reached, by scenario.
# Warming levels are defined by temperature, not date, so the year a level
# arrives depends on the emissions pathway and carries real spread across
# models; these are central estimates used only to pace the ramp from
# present-day conditions towards the target window. SSP1-2.6 does not reach
# 3 degC, so it has no entry.
GWL_CENTRAL_YEAR = {
    'ssp126': {1.5: 2032, 2.0: 2060},
    'ssp245': {1.5: 2030, 2.0: 2046, 3.0: 2075},
    'ssp370': {1.5: 2028, 2.0: 2042, 3.0: 2064, 4.0: 2088},
}


def target_centre_year(scenario, warming_level=None, period=None):
    """Year the requested target window is centred on."""
    if period is not None:
        start, end = PERIOD_CENTRES[period]
        return (start + end) // 2
    table = GWL_CENTRAL_YEAR.get(str(scenario).lower(), {})
    if warming_level not in table:
        raise SystemExit(
            f"[ERROR] Scenario {scenario!r} does not reach a warming level of "
            f"{warming_level} degC; available: {sorted(table)}")
    return table[warming_level]

# Plausible band for a multiplicative variable's realised change between the
# reference period and now. Radiation, humidity and wind have not shifted by
# tens of percent over two decades; a fitted trend that says otherwise is noise.
MULTIPLICATIVE_EPOCH_BAND = (0.85, 1.15)

CACHE_DIR = os.path.expanduser('~/.cache/glm_met/change_factors')
ARCHIVE_DAILY_URL = 'https://archive-api.open-meteo.com/v1/archive'


class ChangeFactors:
    """Monthly change factors for one model, scenario and target period.

    `table` is indexed 1-12 (calendar month) with one column per variable, and
    carries the mode of each variable in `modes`.
    """

    def __init__(self, table, meta=None):
        table = table.reindex(range(1, 13))
        if table.isna().any().any():
            missing = table.index[table.isna().any(axis=1)].tolist()
            raise ValueError(f"Change factors missing for months {missing}")
        self.table = table
        self.meta = dict(meta or {})

    @property
    def model(self):
        return self.meta.get('model')

    def __repr__(self):
        return (f"ChangeFactors(model={self.model!r}, "
                f"scenario={self.meta.get('scenario')!r}, "
                f"warming_level={self.meta.get('warming_level')!r})")

    @classmethod
    def from_long(cls, df, meta=None):
        """Build from a long table with month/variable/mode/value columns."""
        required = {'month', 'variable', 'value'}
        missing = required - set(df.columns)
        if missing:
            raise ValueError(f"Change factor table is missing columns: {sorted(missing)}")
        wide = df.pivot_table(index='month', columns='variable', values='value',
                              aggfunc='mean')
        wide.index = wide.index.astype(int)
        return cls(wide, meta=meta)

    @classmethod
    def neutral(cls, variables=None, meta=None):
        """Factors that change nothing -- the identity, useful as a baseline."""
        variables = list(VARIABLE_MODES if variables is None else variables)
        data = {v: [0.0 if VARIABLE_MODES.get(v) == 'add' else 1.0] * 12
                for v in variables}
        return cls(pd.DataFrame(data, index=range(1, 13)), meta=meta)

    def rereference(self, epoch):
        """Re-express factors relative to a later baseline than they were published against.

        Published factors are the change from 1985-2014. We apply them to a
        recent observed water year, which already contains the warming realised
        between then and now. Applying the published number unchanged would
        count that warming twice and inflate every run, so the already-realised
        part is removed here.

        `epoch` is a ChangeFactors holding the observed change from the same
        reference period to the repeated year's epoch.
        """
        out = self.table.copy()
        for column in out.columns:
            if column not in epoch.table.columns:
                continue
            if VARIABLE_MODES.get(column) == 'add':
                out[column] = out[column] - epoch.table[column]
            else:
                denom = epoch.table[column].replace(0, np.nan)
                out[column] = (out[column] / denom).fillna(out[column])
        meta = dict(self.meta)
        meta['rereferenced'] = True
        meta['epoch_offsets'] = {c: round(float(epoch.table[c].mean()), 4)
                                 for c in epoch.table.columns}
        return ChangeFactors(out, meta=meta)

    def blend(self, other, weight):
        """Linear blend towards `other`, for interpolating between windows.

        Only ever used between two windows of the *same* model, so it does not
        mix models against each other.
        """
        weight = float(np.clip(weight, 0.0, 1.0))
        columns = [c for c in self.table.columns if c in other.table.columns]
        out = self.table.copy()
        for column in columns:
            out[column] = (self.table[column] * (1 - weight)
                           + other.table[column] * weight)
        meta = dict(self.meta)
        meta['blend_weight'] = weight
        return ChangeFactors(out, meta=meta)

    def apply(self, df, time_col='time'):
        """Apply the factors to a met frame, month by month.

        Physical clipping is deliberately not done here: `core.finalize()`
        already clips RelHum to 0-100 and radiation and rain to non-negative,
        and duplicating it would hide which stage introduced a bad value.
        """
        out = df.copy()
        months = pd.DatetimeIndex(out[time_col]).month
        for column in self.table.columns:
            if column not in out.columns:
                continue
            factors = self.table[column].reindex(months).to_numpy()
            if VARIABLE_MODES.get(column) == 'add':
                out[column] = out[column].to_numpy() + factors
            else:
                out[column] = out[column].to_numpy() * factors
        return out

    def summary(self):
        """One-line-per-variable description, for logging what was applied."""
        lines = []
        for column in self.table.columns:
            values = self.table[column]
            if VARIABLE_MODES.get(column) == 'add':
                lines.append(f"{column}: {values.mean():+.2f} degC "
                             f"(monthly {values.min():+.2f} to {values.max():+.2f})")
            else:
                pct = (values - 1.0) * 100
                lines.append(f"{column}: {pct.mean():+.1f}% "
                             f"(monthly {pct.min():+.1f}% to {pct.max():+.1f}%)")
        return lines


def target_window(warming_level=None, period=None):
    """Resolve a requested warming level or time slice to a (start, end) year."""
    if warming_level is not None and period is not None:
        raise ValueError("Give either a warming level or a period, not both")
    if period is not None:
        if period not in PERIOD_CENTRES:
            raise ValueError(f"Unknown period {period!r}; "
                             f"choose from {sorted(PERIOD_CENTRES)}")
        return PERIOD_CENTRES[period]
    if warming_level is None:
        raise ValueError("Give a warming level or a period")
    if warming_level not in WARMING_LEVELS:
        raise ValueError(f"Unknown warming level {warming_level!r}; "
                         f"choose from {list(WARMING_LEVELS)}")
    # GWL windows are not fixed calendar years -- they depend on the model and
    # scenario. The table carries them; this is only the fallback label.
    return None


def _cache_path(key):
    os.makedirs(CACHE_DIR, exist_ok=True)
    return os.path.join(CACHE_DIR, f"{key}.json")


def observed_epoch_offsets(lat, lon, epoch_year, reference=REFERENCE_PERIOD,
                           cache=True):
    """Observed monthly change between the reference period and a recent epoch.

    This is the correction subtracted in `ChangeFactors.rereference`.

    It is measured as a fitted linear trend across the whole observed record,
    not as the difference between two period means. A single decade of monthly
    means is dominated by interannual variability rather than by any trend --
    at a Western Australian site the decade-versus-reference rainfall ratio
    swings between 0.44 and 1.82 by month, which is noise, and dividing the
    published change factor by it would inject that noise straight into the
    projection. A trend fitted over forty years uses every year of data and is
    far more stable.

    `epoch_year` is the year of the water year being repeated: the trend is
    evaluated there, because that is the climate the factors get applied to.

    Taken from daily reanalysis rather than the hourly source in use: a
    climatological trend does not need hourly resolution, and one daily request
    covers forty years where the hourly path would take hundreds.
    """
    key = (f"epoch_{lat:.3f}_{lon:.3f}_{reference[0]}-{reference[1]}"
           f"_{epoch_year}_trend")
    path = _cache_path(key)
    if cache and os.path.exists(path):
        with open(path) as handle:
            stored = json.load(handle)
        table = pd.DataFrame(stored['table'])
        return ChangeFactors(table.set_index('month'), meta=stored.get('meta'))

    daily = _fetch_daily_climatology(lat, lon, reference[0], epoch_year)
    if daily.empty:
        raise ValueError("No observed climatology available to re-reference against")

    reference_centre = (reference[0] + reference[1]) / 2.0
    epoch_centre = float(epoch_year)
    span = epoch_centre - reference_centre

    table = pd.DataFrame(index=range(1, 13))
    clamped = []
    for column in daily.columns:
        offsets = []
        for month in range(1, 13):
            monthly = daily[daily.index.month == month][column]
            annual = monthly.groupby(monthly.index.year).mean().dropna()
            additive = VARIABLE_MODES.get(column) == 'add'
            if len(annual) < 10:
                offsets.append(0.0 if additive else 1.0)
                continue
            slope, intercept = np.polyfit(annual.index.to_numpy(dtype=float),
                                          annual.to_numpy(dtype=float), 1)
            if additive:
                offsets.append(slope * span)
            else:
                level = slope * reference_centre + intercept
                if not np.isfinite(level) or level <= 0:
                    offsets.append(1.0)
                    continue
                ratio = (slope * epoch_centre + intercept) / level
                # A trend fit is far steadier than a decade mean, but a noisy
                # variable can still extrapolate to something implausible.
                # Realised change over ~20 years is small for every
                # multiplicative variable here, so anything outside this band
                # is fit noise rather than signal.
                if not MULTIPLICATIVE_EPOCH_BAND[0] <= ratio <= MULTIPLICATIVE_EPOCH_BAND[1]:
                    clamped.append(f"{column}/{month}")
                    ratio = float(np.clip(ratio, *MULTIPLICATIVE_EPOCH_BAND))
                offsets.append(ratio)
        table[column] = offsets

    if clamped:
        print(f"[WARN] Clamped {len(clamped)} noisy observed epoch trends to "
              f"{MULTIPLICATIVE_EPOCH_BAND} (e.g. {', '.join(clamped[:4])})")

    factors = ChangeFactors(table, meta={'kind': 'observed_epoch_trend',
                                         'reference': list(reference),
                                         'epoch_year': int(epoch_year),
                                         'span_years': span,
                                         'clamped': len(clamped)})
    if cache:
        with open(path, 'w') as handle:
            json.dump({'table': factors.table.reset_index(names='month')
                                .to_dict(orient='list'),
                       'meta': factors.meta}, handle)
    return factors


def _fetch_daily_climatology(lat, lon, start_year, end_year, retries=3):
    """Daily means from the Open-Meteo ERA5 archive, as a DataFrame by date."""
    params = {
        'latitude': lat,
        'longitude': lon,
        'start_date': f"{start_year}-01-01",
        'end_date': f"{end_year}-12-31",
        'daily': ','.join(['temperature_2m_mean', 'precipitation_sum',
                           'shortwave_radiation_sum', 'wind_speed_10m_mean',
                           'relative_humidity_2m_mean']),
        'timezone': 'UTC',
    }
    for attempt in range(retries):
        try:
            resp = requests.get(ARCHIVE_DAILY_URL, params=params, timeout=180)
        except requests.ConnectionError as exc:
            if attempt == retries - 1:
                raise SystemExit(f"[ERROR] Could not reach Open-Meteo: {exc}")
            time.sleep(2 ** attempt)
            continue
        if resp.status_code in (429, 500, 502, 503, 504) and attempt < retries - 1:
            time.sleep(2 ** attempt)
            continue
        if not resp.ok:
            raise SystemExit(f"[ERROR] Open-Meteo climatology request failed: {resp.text}")
        payload = resp.json()
        break
    else:
        raise SystemExit("[ERROR] Open-Meteo climatology request failed after retries")

    daily = payload.get('daily') or {}
    if not daily.get('time'):
        raise SystemExit("[ERROR] Open-Meteo returned no daily climatology data")
    index = pd.DatetimeIndex(pd.to_datetime(daily['time']))
    frame = pd.DataFrame(index=index)
    frame['AirTemp'] = daily.get('temperature_2m_mean')
    # mm/day -> m/day, to match the internal rain convention
    frame['Rain'] = np.asarray(daily.get('precipitation_sum'), dtype=float) / 1000.0
    # MJ/m2/day -> daily-mean W/m2
    frame['ShortWave'] = (np.asarray(daily.get('shortwave_radiation_sum'), dtype=float)
                          * 1e6 / 86400.0)
    frame['WindSpeed'] = np.asarray(daily.get('wind_speed_10m_mean'), dtype=float) / 3.6
    frame['RelHum'] = daily.get('relative_humidity_2m_mean')
    return frame.dropna(how='all')
