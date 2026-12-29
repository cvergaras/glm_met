"""NARCliM2.0 regional climate projections as GLM forcing.

NARCliM2.0 (NSW Government; Di Virgilio et al. 2025, GMD 18, 671-702) is a
WRF regional climate model driven by five CMIP6 global models, in two physics
configurations, run 1951-2100 under SSP1-2.6, SSP2-4.5 and SSP3-7.0 on two
grids: ~18 km over Australasia (AUS-18) and ~4 km over south-east Australia
(NARCliM2-0-SEAus-04). Its hourly output is published on NCI's public THREDDS
server (project zz63, CC BY 4.0, no login).

Unlike the delta-change projection, this is the model's own weather: new
storms, new droughts, and changes in variability as well as in the mean. It is
also biased, so it is corrected here against the same observational source
used for the observed part of the met file (see climate/biascorrect.py), which
also keeps the file free of a step where the record hands over.

Two server quirks shape the code:

* Point extraction through NCSS is unreliable on these rotated-pole grids --
  the published 1-D 'rlon' coordinate is wrong (NCI ships correction files),
  and NCSS returns data from the wrong column while reporting the requested
  coordinates. Shortwave fetched that way at a Pilbara site peaked 3.5 hours
  before solar noon. So the nearest cell is found here from the 2-D lat/lon
  arrays and the data is read by array index through OPeNDAP.
* Two driving models use model calendars (NorESM2-MM 365-day, UKESM1-0-LL
  360-day). Their days are stretched onto the real calendar by repeating whole
  days, never single hours, so the diurnal cycle is never broken.
"""

import os
import random
import threading
import time
from collections import namedtuple
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd
import requests

from ..climate.biascorrect import (apply_soil_offsets, bias_correct,
                                   soil_air_offsets)
from ..climate.deltas import PERIOD_CENTRES, REFERENCE_PERIOD
from ..climate.wateryear import splice
from ..precip import (MIN_SNOW_MM_PER_YEAR, calibrate_snow_threshold,
                      snow_mm_per_year, split_phase)
from .base import MetSource

DODS_ROOT = ("https://thredds.nci.org.au/thredds/dodsC/zz63/NARCliM2-0/"
             "output-CMIP6/DD")
FILE_PATH = ("{domain}/NSW-Government/{gcm}/{experiment}/{variant}/{rcm}/v1-r1/"
             "{freq}/{var}/latest/{var}_{domain}_{gcm}_{experiment}_{variant}_"
             "NSW-Government_{rcm}_v1-r1_{freq}_{span}.nc")

# Driving GCM -> (variant label, calendar), from the NARCliM2.0 README.
GCMS = {
    'ACCESS-ESM1-5': ('r6i1p1f1', 'standard'),
    'EC-Earth3-Veg': ('r1i1p1f1', 'standard'),
    'MPI-ESM1-2-HR': ('r1i1p1f1', 'standard'),
    'NorESM2-MM': ('r1i1p1f1', 'noleap'),
    'UKESM1-0-LL': ('r1i1p1f2', '360_day'),
}
# The two WRF configurations differ only in boundary-layer physics.
RCMS = ('NARCliM2-0-WRF412R3', 'NARCliM2-0-WRF412R5')
SCENARIOS = ('ssp126', 'ssp245', 'ssp370')
HISTORICAL_YEARS = (1951, 2014)
FUTURE_YEARS = (2015, 2100)

# Preferred first: the convection-permitting grid where it reaches.
DOMAINS = ('NARCliM2-0-SEAus-04', 'AUS-18')
DOMAIN_ALIASES = {'seaus-04': 'NARCliM2-0-SEAus-04',
                  'narclim2-0-seaus-04': 'NARCliM2-0-SEAus-04',
                  'aus-18': 'AUS-18'}
# Furthest a site may be from its nearest cell centre (about half a cell
# diagonal), and how many cells to keep clear of the lateral boundary, where
# the regional model is relaxed towards its driving model.
MAX_CELL_DISTANCE_KM = {'NARCliM2-0-SEAus-04': 3.5, 'AUS-18': 14.0}
BOUNDARY_CELLS = 10

# Hourly NARCliM variable -> GLM column. Mean variables are published as the
# mean over [HH, HH+1) stamped HH:30; the stamp is read from the data itself.
HOURLY_VARS = {
    'tas': 'AirTemp',
    'rsds': 'ShortWave',
    'rlds': 'LongWave',
    'hurs': 'RelHum',
    'sfcWind': 'WindSpeed',
    'pr': 'Rain',
}

# The radiation fields are stamped HH:30 and labelled 'time: mean' over
# [HH, HH+1), but they are centred on HH:00: fitted against the sun's position,
# the AUS-18 shortwave at Mt Goldsworthy is best matched by an hour centred
# 30 min before its stamp (BARRA-C2 at the same site matches its own label).
# They behave like WRF's instantaneous radiation written at the output time,
# so each hour's mean is taken as the average of the values either side of it.
# Rain is an accumulation, so its HH:30 stamp is taken at its word.
CENTRED_ON_THE_HOUR = ('rsds', 'rlds')

CACHE_DIR = os.path.expanduser('~/.cache/glm_met/narclim')
DEFAULT_WORKERS = 8
MAX_WORKERS = 16
REQUEST_TIMEOUT = 300
REQUEST_RETRIES = 5
_MISSING = '\x00missing'
_FILL_THRESHOLD = 1e19

GridCell = namedtuple('GridCell', 'domain j i lat lon distance_km')

_local = threading.local()


def _session():
    session = getattr(_local, 'session', None)
    if session is None:
        session = requests.Session()
        _local.session = session
    return session


def _worker_count(requested=None):
    if requested is None:
        requested = int(os.environ.get('GLM_MET_NARCLIM_WORKERS', DEFAULT_WORKERS))
    return max(1, min(int(requested), MAX_WORKERS))


def _cache_read(path):
    import gzip
    if not os.path.exists(path):
        return None
    try:
        with gzip.open(path, 'rt') as handle:
            return handle.read()
    except (OSError, EOFError):
        try:
            os.remove(path)
        except OSError:
            pass
        return None


def _cache_write(path, text):
    import gzip
    os.makedirs(os.path.dirname(path), exist_ok=True)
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


def normalise_domain(domain):
    if domain in (None, 'auto'):
        return 'auto'
    key = str(domain).lower()
    if key in DOMAIN_ALIASES:
        return DOMAIN_ALIASES[key]
    raise SystemExit(f"[ERROR] Unknown NARCliM domain {domain!r}; "
                     f"choose from auto, SEAus-04, AUS-18")


def short_rcm(rcm):
    return rcm.replace('NARCliM2-0-WRF412', '')


def member_name(gcm, rcm):
    return f"{gcm}/{short_rcm(rcm)}"


def parse_member(name):
    """Resolve 'ACCESS-ESM1-5/R3' (or the full RCM id) to (gcm, rcm)."""
    text = str(name).strip()
    if '/' not in text:
        raise SystemExit(
            f"[ERROR] NARCliM members are named GCM/RCM, e.g. "
            f"'ACCESS-ESM1-5/R3'; got {name!r}. Available: "
            f"{[member_name(g, r) for g in GCMS for r in RCMS]}")
    gcm_text, rcm_text = text.split('/', 1)
    gcm = next((g for g in GCMS if g.lower() == gcm_text.lower()), None)
    rcm = next((r for r in RCMS if r.lower() == rcm_text.lower()
                or short_rcm(r).lower() == rcm_text.lower()), None)
    if gcm is None or rcm is None:
        raise SystemExit(
            f"[ERROR] Unknown NARCliM member {name!r}. Available: "
            f"{[member_name(g, r) for g in GCMS for r in RCMS]}")
    return gcm, rcm


def _span(freq, year):
    if freq == '1hr':
        return f"{year}010100-{year}123123"
    if freq == 'mon':
        return f"{year}01-{year}12"
    raise ValueError(f"Unsupported frequency {freq!r}")


def file_url(domain, gcm, rcm, experiment, freq, var, year):
    variant = GCMS[gcm][0]
    path = FILE_PATH.format(domain=domain, gcm=gcm, experiment=experiment,
                            variant=variant, rcm=rcm, freq=freq, var=var,
                            span=_span(freq, year))
    return f"{DODS_ROOT}/{path}"


def _steps_in_year(freq, year, calendar):
    if freq == 'mon':
        return 12
    if calendar == '360_day':
        days = 360
    elif calendar == 'noleap':
        days = 365
    else:
        days = 366 if pd.Timestamp(year=year, month=1, day=1).is_leap_year else 365
    return days * 24


def _bracket(*ranges):
    return ''.join(f"%5B{r}%5D" for r in ranges)


def _get(url, retries=REQUEST_RETRIES):
    """GET with retries. Returns (status, text); 4xx other than 429 returned as-is."""
    last_error = None
    for attempt in range(retries):
        try:
            resp = _session().get(url, timeout=REQUEST_TIMEOUT)
        except (requests.ConnectionError, requests.Timeout) as exc:
            last_error = exc
            _local.session = None
            if attempt < retries - 1:
                time.sleep(2 ** attempt + random.uniform(0, 1))
            continue
        if resp.status_code in (429, 500, 502, 503, 504):
            last_error = f"HTTP {resp.status_code}"
            if attempt < retries - 1:
                time.sleep(2 ** attempt + random.uniform(0, 1))
            continue
        return resp.status_code, resp.text
    raise SystemExit(
        f"[ERROR] NARCliM request failed after {retries} attempts "
        f"({last_error}): {url}\nEverything fetched so far is cached in "
        f"{CACHE_DIR}, so re-running resumes from where this stopped.")


def _ascii_lines_after(lines, header):
    start = next((k for k, line in enumerate(lines) if line.startswith(header)), None)
    if start is None:
        return start, []
    return start, lines[start + 1:]


def parse_point_ascii(text, var):
    """Values and time coordinate from an OPeNDAP .ascii response for one cell."""
    if 'Error {' in text[:200]:
        raise ValueError(text.strip()[:300])
    lines = text.splitlines()
    _, body = _ascii_lines_after(lines, f"{var}.{var}[")
    values = []
    for line in body:
        if not line.startswith('['):
            break
        values.append(float(line.rsplit(',', 1)[1]))
    values = np.array(values, dtype=float)
    values[np.abs(values) >= _FILL_THRESHOLD] = np.nan
    _, tbody = _ascii_lines_after(lines, f"{var}.time[")
    times = (np.array([float(v) for v in tbody[0].split(',')])
             if tbody else None)
    return values, times


def parse_grid_ascii(text, name):
    """A 2-D array from an OPeNDAP .ascii response (rows '[j], v0, v1, ...')."""
    lines = text.splitlines()
    _, body = _ascii_lines_after(lines, f"{name}.{name}[")
    rows = []
    for line in body:
        if not line.startswith('['):
            break
        rows.append([float(v) for v in line.split(',')[1:]])
    return np.array(rows, dtype=float)


# --- grid ------------------------------------------------------------------

_grid_lock = threading.Lock()
_grids = {}


def _grid_reference_url(domain):
    return file_url(domain, 'ACCESS-ESM1-5', RCMS[0], 'historical', 'mon',
                    'tas', 2000)


def load_grid(domain):
    """2-D cell-centre latitude and longitude for a domain, cached on disk."""
    with _grid_lock:
        if domain in _grids:
            return _grids[domain]
        path = os.path.join(CACHE_DIR, f"grid_{domain}.npz")
        if os.path.exists(path):
            data = np.load(path)
            _grids[domain] = (data['lat'], data['lon'])
            return _grids[domain]
        print(f"[INFO] Downloading the {domain} grid (once; cached in {CACHE_DIR})")
        status, text = _get(_grid_reference_url(domain) + '.ascii?lat,lon')
        if status != 200:
            raise SystemExit(f"[ERROR] Could not read the {domain} grid "
                             f"(HTTP {status})")
        lat = parse_grid_ascii(text, 'lat')
        lon = parse_grid_ascii(text, 'lon')
        if lat.size == 0 or lat.shape != lon.shape:
            raise SystemExit(f"[ERROR] Could not parse the {domain} grid")
        os.makedirs(CACHE_DIR, exist_ok=True)
        np.savez_compressed(path, lat=lat, lon=lon)
        _grids[domain] = (lat, lon)
        return _grids[domain]


def nearest_cell(lat, lon, grid_lat, grid_lon):
    """Index and great-circle distance (km) of the nearest cell centre."""
    phi1, phi2 = np.radians(lat), np.radians(grid_lat)
    dlon = np.radians(((grid_lon - lon) + 180.0) % 360.0 - 180.0)
    dphi = phi2 - phi1
    a = (np.sin(dphi / 2) ** 2
         + np.cos(phi1) * np.cos(phi2) * np.sin(dlon / 2) ** 2)
    distance = 2 * 6371.0 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))
    j, i = np.unravel_index(np.argmin(distance), distance.shape)
    return int(j), int(i), float(distance[j, i])


def locate(lat, lon, domain='auto'):
    """Pick the domain and grid cell for a site.

    'auto' uses the 4 km south-east Australia grid where the site lies well
    inside it, and the 18 km Australasian grid otherwise.
    """
    domain = normalise_domain(domain)
    candidates = DOMAINS if domain == 'auto' else (domain,)
    reasons = []
    for name in candidates:
        grid_lat, grid_lon = load_grid(name)
        j, i, distance = nearest_cell(lat, lon, grid_lat, grid_lon)
        ny, nx = grid_lat.shape
        interior = (BOUNDARY_CELLS <= j < ny - BOUNDARY_CELLS
                    and BOUNDARY_CELLS <= i < nx - BOUNDARY_CELLS)
        if distance <= MAX_CELL_DISTANCE_KM[name] and interior:
            return GridCell(name, j, i, float(grid_lat[j, i]),
                            float(grid_lon[j, i]), distance)
        reasons.append(f"{name}: nearest cell {distance:.0f} km away"
                       + ("" if interior else ", inside the boundary zone"))
    raise SystemExit(f"[ERROR] lat={lat}, lon={lon} is not covered by NARCliM2.0 "
                     f"({'; '.join(reasons)})")


# --- fetching --------------------------------------------------------------

def _cache_path(cell, gcm, rcm, experiment, freq, var, year):
    name = (f"{cell.domain}_{gcm}_{short_rcm(rcm)}_{experiment}_{freq}_{var}_"
            f"{year}_{cell.j}_{cell.i}.txt.gz")
    return os.path.join(CACHE_DIR, name)


def fetch_point_year(cell, gcm, rcm, experiment, freq, var, year):
    """One variable-year at one cell: (values, times) or None if not published."""
    cache_file = _cache_path(cell, gcm, rcm, experiment, freq, var, year)
    text = _cache_read(cache_file)
    if text is None:
        url = file_url(cell.domain, gcm, rcm, experiment, freq, var, year)
        steps = _steps_in_year(freq, year, GCMS[gcm][1])
        query = f".ascii?{var}{_bracket(f'0:{steps - 1}', cell.j, cell.i)}"
        status, text = _get(url + query)
        if status == 400:
            # The file is not the length its calendar implies: ask for its size.
            dds_status, dds = _get(url + '.dds')
            if dds_status == 200 and 'time = ' in dds:
                steps = int(dds.split('time = ', 1)[1].split(']', 1)[0])
                status, text = _get(
                    url + f".ascii?{var}{_bracket(f'0:{steps - 1}', cell.j, cell.i)}")
        if status == 404:
            _cache_write(cache_file, _MISSING)
            return None
        if status != 200:
            raise SystemExit(f"[ERROR] NARCliM request for {var} {year} "
                             f"({experiment}, {member_name(gcm, rcm)}) failed: "
                             f"HTTP {status}: {text[:200]}")
        _cache_write(cache_file, text)
    if text == _MISSING:
        return None
    return parse_point_ascii(text, var)


def _run_tasks(tasks, cell, workers=None, label='NARCliM'):
    """Fetch (gcm, rcm, experiment, freq, var, year) tasks concurrently."""
    workers = _worker_count(workers)
    cached = sum(1 for task in tasks if os.path.exists(_cache_path(cell, *task)))
    print(f"[INFO] Fetching {label}: {len(tasks)} files, {workers} at a time"
          + (f" ({cached} already cached)" if cached else ""))
    results = {}
    done = 0
    step = max(1, len(tasks) // 20)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(fetch_point_year, cell, *task): task
                   for task in tasks}
        for future in as_completed(futures):
            results[futures[future]] = future.result()
            done += 1
            if done % step == 0 or done == len(tasks):
                print(f"[INFO]   {done}/{len(tasks)} complete")
    return results


def to_real_calendar(values, year, model_days_per_year=None):
    """Map one model year of hourly values onto the real calendar.

    Model calendars with 360 or 365 days are stretched to the real year by
    repeating whole days at even intervals, so every hour keeps its place in
    the diurnal cycle. Returns (hour offsets from Jan 1 00:00, values).
    """
    n_days = len(values) // 24
    real_days = 366 if pd.Timestamp(year=year, month=1, day=1).is_leap_year else 365
    if n_days == real_days:
        index = np.arange(n_days * 24)
    else:
        day_map = np.floor(np.arange(real_days) * n_days / real_days).astype(int)
        index = (day_map[:, None] * 24 + np.arange(24)[None, :]).ravel()
    return np.arange(real_days * 24), values[:n_days * 24][index]


def _half_past(times):
    return (times is not None and len(times) > 0
            and abs((times[0] * 24.0) % 1.0 - 0.5) < 0.1)


def recentre_to_hour_means(values):
    """Hourly means over [HH, HH+1) from values centred on each HH:00.

    The last hour of the year has no following value and keeps its own.
    """
    values = np.asarray(values, dtype=float)
    if len(values) < 2:
        return values
    following = np.append(values[1:], values[-1])
    return 0.5 * (values + following)


def _stamp_offset_hours(times, flux_stamp):
    """Hours to add to the hour index so values carry the base source's stamp.

    Point values (stamped HH:00) stay where they are. Interval means stamped
    HH:30 cover [HH, HH+1): they are put at the interval end (HH+1) for sources
    whose fluxes are 'mean of the preceding hour' (Open-Meteo, ERA5) or at its
    start for those stamped at the start (BARRA-C2 after flooring).
    """
    if _half_past(times):
        return 1 if flux_stamp == 'end' else 0
    return 0


def assemble_hourly(results, gcm, rcm, experiment, years, flux_stamp='end'):
    """Join fetched variable-years into one hourly UTC frame of GLM columns."""
    columns = {}
    for var, column in HOURLY_VARS.items():
        pieces = []
        for year in years:
            got = results.get((gcm, rcm, experiment, '1hr', var, year))
            if got is None:
                continue
            values, times = got
            if var in CENTRED_ON_THE_HOUR and _half_past(times):
                values = recentre_to_hour_means(values)
            hours, mapped = to_real_calendar(values, year)
            offset = _stamp_offset_hours(times, flux_stamp)
            stamps = (pd.Timestamp(year=year, month=1, day=1)
                      + pd.to_timedelta(hours + offset, unit='h'))
            pieces.append(pd.Series(mapped, index=stamps))
        if pieces:
            series = pd.concat(pieces)
            columns[column] = series[~series.index.duplicated(keep='first')]
    if not columns:
        return pd.DataFrame(columns=['time'] + list(HOURLY_VARS.values()))
    frame = pd.DataFrame(columns).sort_index()
    frame.index.name = 'time'
    if 'AirTemp' in frame:
        frame['AirTemp'] = frame['AirTemp'] - 273.15
    if 'Rain' in frame:
        # kg m-2 s-1 -> m/day
        frame['Rain'] = frame['Rain'].clip(lower=0) * 86.4
    return frame.reset_index()


def hourly_tasks(gcm, rcm, experiment, years):
    return [(gcm, rcm, experiment, '1hr', var, year)
            for year in years for var in HOURLY_VARS]


# --- ensemble --------------------------------------------------------------

def narclim_ensemble(cell, scenario, window=PERIOD_CENTRES[2085],
                     reference=REFERENCE_PERIOD, workers=None):
    """Rank the ten NARCliM runs into the Climate Futures matrix for a site.

    Uses monthly-mean temperature and rainfall at the site's own cell, so the
    choice of dry, median and wet member reflects local change rather than a
    national average.
    """
    from ..climate.deltas import ChangeFactors
    from ..climate.futures import ClimateFutures, EnsembleMember

    ref_years = range(reference[0], reference[1] + 1)
    win_years = range(window[0], window[1] + 1)
    tasks = []
    for gcm in GCMS:
        for rcm in RCMS:
            for var in ('tas', 'pr'):
                tasks += [(gcm, rcm, 'historical', 'mon', var, y) for y in ref_years]
                tasks += [(gcm, rcm, scenario, 'mon', var, y) for y in win_years]
    results = _run_tasks(tasks, cell, workers, label='NARCliM monthly means')

    def monthly(gcm, rcm, experiment, var, years):
        rows = []
        for year in years:
            got = results.get((gcm, rcm, experiment, 'mon', var, year))
            if got is None:
                return None
            rows.append(got[0][:12])
        return np.array(rows)  # years x 12

    members = []
    for gcm in GCMS:
        for rcm in RCMS:
            parts = {key: monthly(gcm, rcm, exp, var, years)
                     for key, exp, var, years in (
                         ('th', 'historical', 'tas', ref_years),
                         ('tf', scenario, 'tas', win_years),
                         ('ph', 'historical', 'pr', ref_years),
                         ('pf', scenario, 'pr', win_years))}
            if any(v is None for v in parts.values()):
                print(f"[WARN] {member_name(gcm, rcm)}: incomplete monthly data "
                      f"for {scenario}; left out of the ensemble")
                continue
            d_temp = np.nanmean(parts['tf'], axis=0) - np.nanmean(parts['th'], axis=0)
            hist_rain = np.nanmean(parts['ph'], axis=0)
            fut_rain = np.nanmean(parts['pf'], axis=0)
            with np.errstate(divide='ignore', invalid='ignore'):
                ratio = np.where(hist_rain > 0, fut_rain / hist_rain, 1.0)
            table = pd.DataFrame({'AirTemp': d_temp, 'Rain': ratio},
                                 index=range(1, 13))
            name = member_name(gcm, rcm)
            member = EnsembleMember(name, ChangeFactors(table, meta={
                'model': name, 'scenario': scenario, 'source': 'NARCliM2.0'}))
            # Classify on the annual totals: a mean of monthly ratios lets a
            # dry-season month with almost no rain dominate the answer.
            member.delta_temp = float(np.nanmean(parts['tf']) - np.nanmean(parts['th']))
            member.rain_pct = float((np.nanmean(parts['pf'])
                                     / np.nanmean(parts['ph']) - 1.0) * 100.0)
            members.append(member)
    if not members:
        raise SystemExit(f"[ERROR] No NARCliM2.0 members have {scenario} data "
                         f"for {window[0]}-{window[1]} at this site")
    return ClimateFutures(members, meta={
        'scenario': scenario, 'warming_level': None,
        'period': f"{window[0]}-{window[1]}", 'region': cell.domain,
        'source': 'NARCliM2.0 monthly means', 'indicative': False})


# --- projection source -----------------------------------------------------

class NarclimProjectionSource(MetSource):
    """Observations, continued with bias-corrected NARCliM2.0 hourly output."""

    name = 'narclim-projection'

    def __init__(self, base, gcm, rcm, scenario, domain='auto',
                 reference=REFERENCE_PERIOD, seam_blend_days=5.0,
                 diagnostic_window=PERIOD_CENTRES[2085], workers=None):
        if scenario not in SCENARIOS:
            raise SystemExit(f"[ERROR] NARCliM2.0 scenarios are {SCENARIOS}; "
                             f"got {scenario!r}")
        self.base = base
        self.gcm, self.rcm = gcm, rcm
        self.scenario = scenario
        self.domain = normalise_domain(domain)
        self.reference = reference
        self.seam_blend_days = seam_blend_days
        self.diagnostic_window = diagnostic_window
        self.workers = workers
        self.timestep = base.timestep
        self.provenance = {}

    def available_until(self):
        return self.base.available_until()

    def fetch(self, lat, lon, start, end, tz_offset):
        start_ts, end_ts = pd.Timestamp(start), pd.Timestamp(end)
        splice_date = pd.Timestamp(self.base.available_until())
        if end_ts <= splice_date:
            return self.base.fetch(lat, lon, start, end, tz_offset)
        if self.timestep != 'hourly':
            raise SystemExit("[ERROR] NARCliM projection needs an hourly "
                             "observational source")
        if end_ts.year > FUTURE_YEARS[1]:
            raise SystemExit(
                f"[ERROR] NARCliM2.0 ends in {FUTURE_YEARS[1]}; requested end "
                f"{end_ts.date()}. Use --projection-method delta with "
                "--allow-extrapolation to hold the climate constant beyond it.")

        cell = locate(lat, lon, self.domain)
        print(f"[INFO] NARCliM2.0 {member_name(self.gcm, self.rcm)} {self.scenario}: "
              f"{cell.domain} cell ({cell.j}, {cell.i}) at {cell.lat:.3f}, "
              f"{cell.lon:.3f}, {cell.distance_km:.1f} km from the site")

        ref0, ref1 = self.reference
        observed_start = min(start_ts, pd.Timestamp(year=ref0, month=1, day=1))
        print(f"[INFO] Observations {observed_start.date()} to {splice_date.date()} "
              f"(bias-correction reference {ref0}-{ref1}, then the output's "
              "observed part)")
        observed = self.base.fetch(lat, lon, observed_start.strftime('%Y-%m-%d'),
                                   splice_date.strftime('%Y-%m-%d'), tz_offset)
        if observed.empty:
            raise SystemExit("[ERROR] No observed data returned")

        flux_stamp = getattr(self.base, 'flux_stamp', 'end')
        hist_years = list(range(ref0, ref1 + 1))
        fut_years = list(range(FUTURE_YEARS[0], end_ts.year + 1))
        tasks = (hourly_tasks(self.gcm, self.rcm, 'historical', hist_years)
                 + hourly_tasks(self.gcm, self.rcm, self.scenario, fut_years))
        results = _run_tasks(tasks, cell, self.workers,
                             label=f"NARCliM2.0 hourly ({member_name(self.gcm, self.rcm)})")
        hist = assemble_hourly(results, self.gcm, self.rcm, 'historical',
                               hist_years, flux_stamp)
        fut = assemble_hourly(results, self.gcm, self.rcm, self.scenario,
                              fut_years, flux_stamp)
        if hist.empty or fut.empty:
            raise SystemExit("[ERROR] NARCliM2.0 returned no hourly data for "
                             f"{member_name(self.gcm, self.rcm)} {self.scenario}")
        shift = pd.Timedelta(hours=tz_offset)
        hist['time'] = pd.DatetimeIndex(hist['time']) + shift
        fut['time'] = pd.DatetimeIndex(fut['time']) + shift

        obs_times = pd.DatetimeIndex(observed['time'])
        obs_ref = observed[(obs_times.year >= ref0) & (obs_times.year <= ref1)]
        hist_ref = hist[pd.DatetimeIndex(hist['time']).year.isin(hist_years)]
        if obs_ref.empty:
            raise SystemExit(f"[ERROR] The observations do not cover the "
                             f"{ref0}-{ref1} reference period")

        print("[INFO] Bias-correcting with quantile delta mapping (per calendar "
              "month, 30-year moving windows)")
        # NARCliM's 'pr' is total precipitation, so it is corrected against
        # rain plus snow and split into the two afterwards.
        snow_mm = snow_mm_per_year(obs_ref)
        obs_phases = obs_ref
        if 'Snow' in obs_ref.columns:
            obs_ref = obs_ref.assign(Rain=obs_ref['Rain'] + obs_ref['Snow'])
        corrected = bias_correct(obs_ref, hist_ref, fut)

        offsets = (soil_air_offsets(obs_ref) if 'SoilTemp' in observed.columns
                   else None)
        if offsets is not None:
            corrected = apply_soil_offsets(corrected, offsets)
        if 'Snow' in observed.columns:
            corrected['Snow'] = 0.0

        self.provenance = self._summarise(cell, obs_ref, hist_ref, fut, corrected,
                                          offsets, splice_date)
        if snow_mm >= MIN_SNOW_MM_PER_YEAR:
            corrected = self._split_snow(obs_phases, obs_ref, hist_ref, corrected,
                                         snow_mm)
        processing = getattr(self.base, 'processing', None)
        if processing:
            self.provenance['observations'] = processing

        last_obs = obs_times.max()
        projected = corrected[pd.DatetimeIndex(corrected['time']) > last_obs]
        observed = observed[obs_times >= start_ts]
        # A column the model cannot supply (Open-Meteo's Cloud) would be blank
        # for the projected years; drop it rather than write a half-empty one.
        for column in [c for c in observed.columns if c not in projected.columns]:
            print(f"[INFO] Dropping {column}: NARCliM2.0 does not provide it")
            observed = observed.drop(columns=column)
        combined = splice(observed, projected.reset_index(drop=True),
                          blend_days=self.seam_blend_days)
        times = pd.DatetimeIndex(combined['time'])
        combined = combined[(times >= start_ts)
                            & (times <= end_ts + pd.Timedelta(hours=23))]
        return combined.reset_index(drop=True)

    def _split_snow(self, obs_phases, obs_total, hist_ref, corrected, snow_mm):
        """Split corrected precipitation into rain and snow by wet-bulb temperature.

        The threshold is the one that reproduces the observed snowfall from
        observed weather, so future snow declines as the air warms. Splitting
        the corrected model over the reference period too shows whether the
        model's cold and wet hours coincide as they do in the observations.
        """
        threshold = calibrate_snow_threshold(obs_phases)
        past = split_phase(bias_correct(obs_total, hist_ref, hist_ref), threshold)
        corrected = split_phase(corrected, threshold)
        years = pd.DatetimeIndex(corrected['time']).year
        w0, w1 = self.diagnostic_window
        future_mm = snow_mm_per_year(corrected[(years >= w0) & (years <= w1)])
        past_mm = snow_mm_per_year(past)
        print(f"[INFO] Snow (mm water equivalent/yr): observed {snow_mm:.0f}, "
              f"model {self.reference[0]}-{self.reference[1]} {past_mm:.0f}, "
              f"{w0}-{w1} {future_mm:.0f} (wet-bulb threshold {threshold:+.2f} degC)")
        if abs(past_mm / snow_mm - 1.0) > 0.25:
            print("[WARN] The corrected model's past snowfall is more than 25% "
                  "from the observed one; treat projected snow with caution.")
        self.provenance['snow'] = {
            'method': 'corrected total precipitation split by wet-bulb '
                      'temperature (Stull 2011), threshold fitted to the '
                      'observed snowfall',
            'wet_bulb_threshold_degC': round(threshold, 2),
            'observed_mm_we_per_yr': round(snow_mm, 1),
            'model_reference_mm_we_per_yr': round(past_mm, 1),
            'model_future_mm_we_per_yr': round(future_mm, 1),
        }
        return corrected

    def _summarise(self, cell, obs_ref, hist_ref, fut, corrected, offsets,
                   splice_date):
        """Model bias, and the projected change before and after correction.

        Quantile delta mapping is meant to remove the first and keep the
        second; printing both is the check that it did.
        """
        w0, w1 = self.diagnostic_window
        years = pd.DatetimeIndex(fut['time']).year
        in_window = (years >= w0) & (years <= w1)
        rows = {}
        print(f"[INFO] {'variable':<10} {'obs':>9} {'model':>9} {'bias':>9}   "
              f"change {w0}-{w1}: {'raw':>8} {'corrected':>9}")
        for column in ('AirTemp', 'ShortWave', 'LongWave', 'RelHum',
                       'WindSpeed', 'Rain'):
            if column not in fut or column not in obs_ref:
                continue
            o = float(obs_ref[column].mean())
            h = float(hist_ref[column].mean())
            f_raw = float(fut.loc[in_window, column].mean())
            f_cor = float(corrected.loc[in_window, column].mean())
            if column == 'Rain':
                scale = 365.25 * 1000.0  # m/day -> mm/yr
                bias = (h / o - 1) * 100 if o else np.nan
                raw = (f_raw / h - 1) * 100 if h else np.nan
                cor = (f_cor / o - 1) * 100 if o else np.nan
                print(f"[INFO] {'Rain mm/yr':<10} {o * scale:>9.0f} {h * scale:>9.0f} "
                      f"{bias:>+8.0f}%   {'':>19}{raw:>+7.1f}% {cor:>+8.1f}%")
                rows[column] = {'obs_mean_mm_per_yr': round(o * scale, 1),
                                'model_mean_mm_per_yr': round(h * scale, 1),
                                'model_bias_pct': round(bias, 1),
                                'raw_change_pct': round(raw, 1),
                                'corrected_change_pct': round(cor, 1)}
            else:
                print(f"[INFO] {column:<10} {o:>9.2f} {h:>9.2f} {h - o:>+9.2f}   "
                      f"{'':>19}{f_raw - h:>+8.2f} {f_cor - o:>+9.2f}")
                rows[column] = {'obs_mean': round(o, 3), 'model_mean': round(h, 3),
                                'model_bias': round(h - o, 3),
                                'raw_change': round(f_raw - h, 3),
                                'corrected_change': round(f_cor - o, 3)}
        return {
            'method': 'narclim',
            'member': member_name(self.gcm, self.rcm),
            'driving_gcm': self.gcm,
            'rcm': self.rcm,
            'calendar': GCMS[self.gcm][1],
            'scenario': self.scenario,
            'domain': cell.domain,
            'grid_cell': {'j': cell.j, 'i': cell.i, 'latitude': round(cell.lat, 4),
                          'longitude': round(cell.lon, 4),
                          'distance_km': round(cell.distance_km, 2)},
            'reference_period': list(self.reference),
            'observations_end': splice_date.date().isoformat(),
            'diagnostic_window': [w0, w1],
            'bias_correction': 'quantile delta mapping (Cannon et al. 2015), '
                               'per calendar month, 30-year moving windows; '
                               'ShortWave per month and hour of day, additive, '
                               'capped at the observed maximum',
            'radiation_timing': 'rsds/rlds stamped HH:30 but centred on HH:00; '
                                're-centred to hourly means before use',
            'soil_temperature': ('AirTemp plus the observed mean SoilTemp-AirTemp '
                                 f'offset by month and hour, {self.reference[0]}-'
                                 f'{self.reference[1]}') if offsets is not None
                                else None,
            'variables': rows,
        }
