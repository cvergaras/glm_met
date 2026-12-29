import gzip
import os
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, timedelta
from io import StringIO

import pandas as pd
import requests
from dateutil.relativedelta import relativedelta

from ..utils import longwave_incoming
from .base import MetSource

NCSS_URL = (
    "https://thredds.nci.org.au/thredds/ncss/grid/ob53/output/reanalysis/AUST-04/"
    "BOM/ERA5/historical/hres/BARRA-C2/v1/{freq}/{var}/latest/"
    "{var}_AUST-04_ERA5_historical_hres_BOM_BARRA-C2_v1_{freq}_{ym}-{ym}.nc"
)

# On-the-hour instantaneous fields.
INSTANT_VARS = ["tas", "hurs", "sfcWind"]
# Hourly-mean fields, timestamped at HH:30 (the midpoint of the hour they average).
MEAN_VARS = ["pr", "prsn", "rsds", "rlds"]
# True sub-surface soil temperature ('tsl') isn't published hourly, only 3-hourly,
# at fixed depths (0.05, 0.225, 0.675, 2.0 m); use the shallowest level and
# interpolate onto the hourly grid, matching the ~0-7cm layer other sources report.
SOIL_VAR = "tsl"
SOIL_FREQ = "3hr"
SOIL_DEPTH_M = 0.05

# Each month needs one NCSS request per variable, and they are pure network
# wait, so they are fetched concurrently. Kept modest: NCI's THREDDS is a
# shared public service, and past roughly this many parallel requests it
# starts returning 503s that the retry path then has to absorb anyway.
DEFAULT_WORKERS = 8
MAX_WORKERS = 16

# A long run needs thousands of requests (one per variable-month), so a single
# slow read must not be able to discard the ones that already succeeded.
# Responses are cached on disk and re-runs resume from there.
CACHE_DIR = os.path.expanduser('~/.cache/glm_met/barra')
REQUEST_TIMEOUT = 180
REQUEST_RETRIES = 5
# Sentinel for a month NCI has no file for, so it is not re-requested forever.
_MISSING = '\x00missing'


def _cache_path(var, lat, lon, year, month, freq):
    name = f"{var}_{freq}_{lat:.4f}_{lon:.4f}_{year:04d}{month:02d}.csv.gz"
    return os.path.join(CACHE_DIR, name)


def _cache_read(path):
    if not os.path.exists(path):
        return None
    try:
        with gzip.open(path, 'rt') as handle:
            return handle.read()
    except (OSError, EOFError):
        # A cache entry truncated by an interrupted run: drop it and refetch.
        try:
            os.remove(path)
        except OSError:
            pass
        return None


def _cache_write(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    # Write then rename, so an interrupted run cannot leave a half-written
    # entry that a later run would read as complete.
    temporary = f"{path}.{os.getpid()}.{threading.get_ident()}.tmp"
    try:
        with gzip.open(temporary, 'wt') as handle:
            handle.write(text)
        os.replace(temporary, path)
    except OSError:
        try:
            os.remove(temporary)
        except OSError:
            pass

# requests.Session is not documented as thread-safe, so give each worker its
# own. Connection reuse matters here: without it every one of the ~200
# requests pays a fresh TLS handshake.
_local = threading.local()


def _session():
    session = getattr(_local, 'session', None)
    if session is None:
        session = requests.Session()
        _local.session = session
    return session


def _worker_count(requested=None):
    if requested is None:
        requested = int(os.environ.get('GLM_MET_BARRA_WORKERS', DEFAULT_WORKERS))
    return max(1, min(int(requested), MAX_WORKERS))

# BARRA-C2's AUST-04 domain (Su et al. 2024, Bureau Research Report 097).
LAT_RANGE = (-46.71, -4.01)
LON_RANGE = (107.02, 160.9)


def _fetch_var_month(var, lat, lon, year, month, freq="1hr",
                     retries=REQUEST_RETRIES):
    """Fetch one variable for one calendar month via NCSS 'grid as point'."""
    ym = f"{year:04d}{month:02d}"
    url = NCSS_URL.format(var=var, freq=freq, ym=ym)
    month_start = date(year, month, 1)
    month_end = month_start + relativedelta(months=1) - timedelta(seconds=1)
    params = {
        "var": var,
        "latitude": lat,
        "longitude": lon,
        "time_start": month_start.isoformat() + "T00:00:00Z",
        "time_end": month_end.isoformat() + "T23:59:59Z",
        "accept": "csv",
    }
    cache_file = _cache_path(var, lat, lon, year, month, freq)
    text = _cache_read(cache_file)
    if text is not None:
        if text == _MISSING:
            return None
        return _parse_ncss_csv(text)

    last_error = None
    for attempt in range(retries):
        try:
            resp = _session().get(url, params=params, timeout=REQUEST_TIMEOUT)
        except (requests.ConnectionError, requests.Timeout) as exc:
            # Read timeouts are routine against a busy public THREDDS server
            # and must be retried, not raised: one of them killing a run of
            # thousands of requests would discard everything already fetched.
            last_error = exc
            _local.session = None  # a timed-out connection may be unusable
            if attempt < retries - 1:
                time.sleep(2 ** attempt + random.uniform(0, 1))
            continue
        if resp.status_code in (429, 500, 502, 503, 504):
            last_error = f"HTTP {resp.status_code}"
            if attempt < retries - 1:
                time.sleep(2 ** attempt + random.uniform(0, 1))
            continue
        if resp.status_code == 404:
            # No file for this month (e.g. requested month outside BARRA-C2's coverage).
            _cache_write(cache_file, _MISSING)
            return None
        if not resp.ok:
            raise SystemExit(f"[ERROR] BARRA-C2 request failed for {var} {ym}: {resp.text}")
        _cache_write(cache_file, resp.text)
        return _parse_ncss_csv(resp.text)

    raise SystemExit(
        f"[ERROR] BARRA-C2 request for {var} {ym} failed after {retries} attempts "
        f"({last_error}). Everything fetched so far is cached in {CACHE_DIR}, so "
        "re-running resumes from where this stopped rather than starting over.")


def _parse_ncss_csv(text):
    df = pd.read_csv(StringIO(text), parse_dates=["time"])
    df["time"] = df["time"].dt.tz_localize(None)
    return df


def _fetch_soil_month(lat, lon, year, month):
    """Fetch the shallowest 'tsl' level for one month, at its native 3-hourly cadence."""
    df = _fetch_var_month(SOIL_VAR, lat, lon, year, month, freq=SOIL_FREQ)
    if df is None:
        return None
    value_col = next(c for c in df.columns if c == SOIL_VAR or c.startswith(SOIL_VAR + "["))
    alt_col = next(c for c in df.columns if c == "alt" or c.startswith("alt["))
    df = df[(df[alt_col] - SOIL_DEPTH_M).abs() < 0.01]
    return df[["time", value_col]].rename(columns={value_col: SOIL_VAR})


def _fetch_one(var, lat, lon, year, month):
    """Fetch a single variable-month, normalised onto the hourly grid."""
    if var == SOIL_VAR:
        # Left sparse (3-hourly) here; interpolated to hourly once the whole
        # period is concatenated, so month boundaries interpolate cleanly
        # instead of leaving a few NaN hours at each edge.
        soil = _fetch_soil_month(lat, lon, year, month)
        return None if soil is None else soil.set_index("time")

    df = _fetch_var_month(var, lat, lon, year, month)
    if df is None:
        return None
    # NCSS CSV headers carry a unit suffix, e.g. 'tas[unit="K"]'.
    value_col = next(c for c in df.columns if c == var or c.startswith(var + "["))
    df = df[["time", value_col]].rename(columns={value_col: var}).copy()
    if var in MEAN_VARS:
        # Align the HH:30 mean timestamp back onto the HH:00 hourly grid.
        df["time"] = df["time"].dt.floor("h")
    return df.set_index("time")


def _fetch_months(lat, lon, months, workers=None):
    """Fetch every variable for every month, concurrently, and merge per month.

    One request per variable-month is unavoidable given how BARRA-C2 is
    published, but they are independent and almost entirely network wait, so
    running them serially leaves the connection idle. Results are reassembled
    by month afterwards, so output does not depend on completion order.
    """
    workers = _worker_count(workers)
    variables = INSTANT_VARS + MEAN_VARS + [SOIL_VAR]
    tasks = [(var, m.year, m.month) for m in months for var in variables]
    if not tasks:
        return []

    cached = sum(1 for var, year, month in tasks
                 if os.path.exists(_cache_path(
                     var, lat, lon, year, month,
                     SOIL_FREQ if var == SOIL_VAR else "1hr")))
    print(f"[INFO] Fetching BARRA-C2: {len(months)} months x {len(variables)} "
          f"variables = {len(tasks)} requests, {workers} at a time")
    if cached:
        print(f"[INFO]   {cached} already cached, {len(tasks) - cached} to fetch "
              f"({CACHE_DIR})")

    results = {}
    done = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(_fetch_one, var, lat, lon, year, month):
                   (var, year, month) for var, year, month in tasks}
        for future in as_completed(futures):
            var, year, month = futures[future]
            results[(year, month, var)] = future.result()
            done += 1
            if done % 20 == 0 or done == len(tasks):
                print(f"[INFO]   {done}/{len(tasks)} requests complete")

    frames = []
    for m in months:
        merged = None
        for var in variables:
            df = results.get((m.year, m.month, var))
            if df is None:
                continue
            merged = df if merged is None else merged.join(df, how="outer")
        if merged is not None:
            frames.append(merged.reset_index())
    return frames


def _fetch_month(lat, lon, year, month):
    """Fetch all variables for one month and merge them onto a common hourly index."""
    frames = _fetch_months(lat, lon, [date(year, month, 1)])
    return frames[0] if frames else None


def fill_longwave_gaps(df, window_days=30):
    """LongWave with BARRA-C2's own gaps filled; returns a Series.

    BARRA-C2 has stretches with no downward longwave at some cells (e.g. 108 h
    in late May 2018 in the Pilbara) while the other fields are present. A gap
    is filled with the clear-sky estimate from air temperature and humidity,
    scaled by BARRA's own longwave-to-clear-sky ratio over the surrounding
    month, so the filled hours carry the local cloudiness and model bias.
    """
    lw = df['LongWave'].astype(float)
    missing = lw.isna()
    if not missing.any():
        return lw
    clear = pd.Series(longwave_incoming(df['AirTemp'], df['RelHum'], 0.0),
                      index=df.index)
    ratio = (lw / clear).where(clear > 0)
    hours = window_days * 24
    local = ratio.rolling(hours, center=True, min_periods=48).median()
    local = local.fillna(ratio.median())
    filled = lw.fillna(clear * local)
    print(f"[INFO] BARRA-C2 LongWave missing for {int(missing.sum())} h; filled "
          "from air temperature and humidity, scaled to the surrounding month")
    return filled


class BarraSource(MetSource):
    """BARRA-C2 hourly convective-scale (~4.4 km) reanalysis for Australia.

    Fetched by point extraction from the Bureau of Meteorology's BARRA-C2 grids,
    served publicly (no login required) via NCI's THREDDS NetCDF Subset Service.
    Unlike Open-Meteo/ERA5, BARRA-C2 provides relative humidity and incoming
    longwave radiation directly rather than as estimates. WindSpeed comes from
    the model's 'sfcWind' field; SoilTemp is the shallowest (0.05 m) 'tsl'
    level, only published 3-hourly, linearly interpolated onto the hourly grid.
    """

    name = 'barra'
    timestep = 'hourly'
    # BARRA-C2 is produced in batches roughly five months behind real time.
    production_lag_days = 150
    # HH:30 interval means are floored to HH, so they cover the hour after.
    flux_stamp = 'start'

    def __init__(self, workers=None):
        self.workers = workers

    def fetch(self, lat, lon, start, end, tz_offset):
        if not (LAT_RANGE[0] <= lat <= LAT_RANGE[1]
                and LON_RANGE[0] <= lon <= LON_RANGE[1]):
            raise SystemExit(
                f"[ERROR] BARRA-C2 only covers Australia (lat {LAT_RANGE}, "
                f"lon {LON_RANGE}); got lat={lat}, lon={lon}. "
                "Use --source openmeteo instead."
            )

        # Request UTC with a day of padding on each side so the requested
        # local-time window is fully covered after the timezone shift.
        start_d = pd.to_datetime(start).date() - timedelta(days=1)
        end_d = min(pd.to_datetime(end).date() + timedelta(days=1), date.today())

        months = []
        cursor = date(start_d.year, start_d.month, 1)
        stop = date(end_d.year, end_d.month, 1)
        while cursor <= stop:
            months.append(cursor)
            cursor += relativedelta(months=1)

        frames = _fetch_months(lat, lon, months, workers=self.workers)
        if not frames:
            raise SystemExit("[ERROR] No BARRA-C2 data returned for the requested period.")

        raw = pd.concat(frames, ignore_index=True).drop_duplicates('time').sort_values('time')
        raw = raw.reset_index(drop=True)
        # 3-hourly soil temperature -> hourly, interpolated over the full period so
        # month-boundary hours aren't left as NaN.
        raw[SOIL_VAR] = raw.set_index('time')[SOIL_VAR].interpolate(
            method='index', limit_direction='both').values

        df = pd.DataFrame({'time': raw['time']})
        df['AirTemp'] = raw['tas'] - 273.15
        df['ShortWave'] = raw['rsds']
        df['LongWave'] = raw['rlds']
        df['RelHum'] = raw['hurs'].clip(0, 100)
        df['WindSpeed'] = raw['sfcWind']
        # kg m-2 s-1 -> m/day: * 3600 s/h (mm in the hour) * 24 / 1000 (mm -> m)
        df['Rain'] = ((raw['pr'] - raw['prsn']).clip(lower=0)) * 86.4
        df['Snow'] = raw['prsn'] * 86.4
        df['SoilTemp'] = raw[SOIL_VAR] - 273.15
        df['LongWave'] = fill_longwave_gaps(df)

        df['time'] = df['time'] + pd.Timedelta(hours=tz_offset)
        window_start = pd.to_datetime(start)
        window_end = pd.to_datetime(end) + pd.Timedelta(hours=23)
        df = df[(df['time'] >= window_start) & (df['time'] <= window_end)]
        return df.reset_index(drop=True)
