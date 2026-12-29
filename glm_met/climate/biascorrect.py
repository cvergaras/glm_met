"""Bias correction of regional climate model output against observations.

Raw regional climate model output is biased: its weather is internally
consistent but does not match the observed climate at a site. A model that is
1.5 degC too cool or 40% too wet over 1985-2014 will be just as wrong in 2080,
and a lake model driven by it inherits that bias as if it were climate change.

Quantile delta mapping (QDM; Cannon, Sobie & Murdock 2015, J. Climate 28,
6938-6959) corrects the bias while keeping the model's own projected change at
every quantile, not just in the mean. That matters here: the reason to use a
model's weather instead of rescaled observations is that it can change the
*shape* of the distribution -- more intense rain, longer hot spells -- and plain
quantile mapping would map those changes back onto the observed distribution.

For each calendar month (and, for shortwave, each hour of the day) and each
future value x:

    tau   = F_fut(x)                      its quantile in the future window
    delta = x - F_hist^-1(tau)            additive variables, or
          = x / F_hist^-1(tau)            multiplicative ones
    x'    = F_obs^-1(tau) + delta         (or  F_obs^-1(tau) * delta)

The future distribution F_fut is taken over a 30-year window centred on each
decade, so the correction follows the model's changing climate rather than
pinning it to one epoch.

Rain, which has a hard zero, is split into an occurrence and an intensity.
Regional models drizzle: they rain lightly far more often than observed, and correcting the intensities alone would leave
the wet-hour frequency wrong -- the main error in how a lake is filled. So the
corrected wet-hour frequency is the observed one scaled by the model's own
relative change (p_obs * p_fut / p_hist), the lightest model wet hours above
that fraction are set dry, and QDM is applied to the wet hours only. This is
the usual occurrence/intensity treatment (cf. ISIMIP3BASD, Lange 2019),
without the random jitter of the original QDM, which in testing turned
observed-dry hours wet whenever the model's intensity ratio exceeded one.

Shortwave is mapped per hour of the day instead, and additively: its zeros
are the night, set by the sun rather than the weather, pooling a month's
hours would mix the diurnal cycle into the distribution being corrected, and
a multiplicative change is unstable in its cloudy tail.

The correction is univariate: each variable is mapped on its own, so the
day-to-day co-variation between, say, temperature and humidity is the model's,
but their joint distribution is not separately corrected.
"""

import numpy as np
import pandas as pd

# How each GLM variable is corrected.
#   kind  -- 'add' for variables whose change is a shift, 'mul' for those whose
#            change is a ratio and that cannot go negative.
#   trace -- for 'mul' variables, the value below which the quantity is treated
#            as zero (dry hours, night). Occurrence and intensity are then
#            corrected separately (see the module docstring).
#   lower/upper -- physical bounds clipped after correction.
#   by_hour -- map each (calendar month, hour of day) separately instead of
#            pooling the month's hours.
#   cap_at_observed_max -- never exceed the largest observed value of the
#            group (month, or month and hour).
QDM_SPECS = {
    'AirTemp': {'kind': 'add'},
    'LongWave': {'kind': 'add', 'lower': 0.0},
    'RelHum': {'kind': 'add', 'lower': 0.0, 'upper': 100.0},
    'WindSpeed': {'kind': 'mul', 'trace': 0.01, 'lower': 0.0},
    # Shortwave's zeros are the night, not a weather state, so it gets no
    # occurrence split (which would drop daylight hours whenever the model
    # has fewer lit hours than the observations). Instead it is mapped per
    # hour of day, which also corrects the shape of the diurnal cycle, and
    # additively: it is bounded above as well as below, and a ratio taken in
    # the cloudy tail (where the model's change can be 2-3x) and applied to a
    # near-clear observed value produced irradiances above the solar constant.
    # Capped at the observed maximum for the month and hour -- the clear-sky
    # irradiance, which a cloudier or clearer future cannot exceed.
    'ShortWave': {'kind': 'add', 'lower': 0.0, 'by_hour': True,
                  'cap_at_observed_max': True},
    # 0.05 mm/h, in the internal m/day convention.
    'Rain': {'kind': 'mul', 'trace': 0.05 * 24.0 / 1000.0, 'lower': 0.0},
}

WINDOW_YEARS = 30
BLOCK_YEARS = 10
# Fewer wet values than this in a calendar month and the model's intensity
# change cannot be estimated; the observed intensities are used unchanged.
MIN_WET_VALUES = 5


def _mid_rank_cdf(sorted_sample, values):
    """Empirical non-exceedance probability of each value within a sample.

    Uses the mid-rank so that ties (common in rounded
    observations) land in the middle of their run rather than at one end, and
    clips away from 0 and 1 so the inverse never has to extrapolate.
    """
    n = len(sorted_sample)
    left = np.searchsorted(sorted_sample, values, side='left')
    right = np.searchsorted(sorted_sample, values, side='right')
    tau = (left + right) / (2.0 * n)
    return np.clip(tau, 0.5 / n, 1.0 - 0.5 / n)


def _occurrence_intensity(om, hm, sample, x, trace):
    """QDM for a variable with a hard zero, one month and one block.

    `om`/`hm` are the observed and modelled reference values, `sample` the
    future window the block's quantiles are taken in, and `x` the block.
    """
    out = np.zeros(len(x))
    o_wet = np.sort(om[om >= trace])
    h_wet = np.sort(hm[hm >= trace])
    s_wet = np.sort(sample[sample >= trace])
    wet = x >= trace
    if len(o_wet) == 0 or len(s_wet) == 0 or not wet.any():
        return out
    p_obs = len(o_wet) / len(om)
    p_fut = len(s_wet) / len(sample)
    if len(h_wet) >= MIN_WET_VALUES:
        p_hist = len(h_wet) / len(hm)
        # The model's relative change in how often it rains, applied to the
        # observed frequency -- but never more wet hours than the model has.
        p_out = min(p_obs * p_fut / p_hist, p_fut)
    else:
        p_out = min(p_obs, p_fut)
    keep = p_out / p_fut

    v = _mid_rank_cdf(s_wet, x[wet])
    if len(h_wet) >= MIN_WET_VALUES:
        with np.errstate(divide='ignore', invalid='ignore'):
            delta = x[wet] / np.quantile(h_wet, v)
        delta = np.where(np.isfinite(delta), delta, 1.0)
    else:
        delta = np.ones(len(v))
    # Only the heaviest `keep` share of the model's wet hours stay wet; their
    # position within that share picks the observed intensity.
    v_kept = (v - (1.0 - keep)) / keep
    kept = v_kept > 0
    values = np.zeros(len(v))
    values[kept] = (np.quantile(o_wet, np.clip(v_kept[kept], 0.0, 1.0))
                    * delta[kept])
    out[wet] = values
    return out


def _windows(first_year, last_year, block=BLOCK_YEARS, window=WINDOW_YEARS):
    """Yield (block_start, block_end, window_start, window_end) covering the years.

    Each block of `block` years is corrected using the distribution of a
    `window`-year span centred on it, shifted inwards at the ends of the record
    so it always holds as many years as are available.
    """
    span = last_year - first_year + 1
    width = min(window, span)
    for b0 in range(first_year, last_year + 1, block):
        b1 = min(b0 + block - 1, last_year)
        centre = (b0 + b1) / 2.0
        w0 = int(np.floor(centre - (width - 1) / 2.0))
        w0 = max(first_year, min(w0, last_year - width + 1))
        yield b0, b1, w0, w0 + width - 1


def _group_keys(index, by_hour):
    times = pd.DatetimeIndex(index)
    return times.month * 100 + times.hour if by_hour else times.month


def quantile_delta_mapping(obs, hist, fut, kind='add', trace=None,
                           lower=None, upper=None, block=BLOCK_YEARS,
                           window=WINDOW_YEARS, by_hour=False,
                           cap_at_observed_max=False):
    """Bias-correct one variable with quantile delta mapping.

    `obs`, `hist` and `fut` are pandas Series indexed by timestamp: the
    observations and the model over the same reference period, and the model
    over the period to correct. Returns a Series aligned with `fut`. With
    `by_hour`, each hour of each calendar month is mapped on its own; with
    `cap_at_observed_max`, no value exceeds the group's observed maximum.
    """
    if kind not in ('add', 'mul'):
        raise ValueError(f"kind must be 'add' or 'mul', got {kind!r}")
    o = obs.to_numpy(dtype=float)
    h = hist.to_numpy(dtype=float)
    f = fut.to_numpy(dtype=float)

    o_key = _group_keys(obs.index, by_hour)
    h_key = _group_keys(hist.index, by_hour)
    f_key = _group_keys(fut.index, by_hour)
    f_year = pd.DatetimeIndex(fut.index).year
    out = np.full(len(f), np.nan)
    finite_f = np.isfinite(f)

    for key in np.unique(f_key):
        om = o[(o_key == key) & np.isfinite(o)]
        hm = h[(h_key == key) & np.isfinite(h)]
        in_month = (f_key == key) & finite_f
        if not in_month.any():
            continue
        if len(om) < 10 or len(hm) < 10:
            group = (f"month {key // 100}, hour {key % 100}" if by_hour
                     else f"month {key}")
            raise ValueError(
                f"Too few reference values to bias-correct {group} "
                f"({len(om)} observed, {len(hm)} modelled)")
        for b0, b1, w0, w1 in _windows(int(f_year.min()), int(f_year.max()),
                                       block, window):
            target = in_month & (f_year >= b0) & (f_year <= b1)
            if not target.any():
                continue
            sample = np.sort(f[in_month & (f_year >= w0) & (f_year <= w1)])
            x = f[target]
            if kind == 'mul' and trace is not None:
                out[target] = _occurrence_intensity(om, hm, sample, x, trace)
                continue
            tau = _mid_rank_cdf(sample, x)
            q_obs = np.quantile(om, tau)
            q_hist = np.quantile(hm, tau)
            if kind == 'add':
                corrected = q_obs + (x - q_hist)
            else:
                with np.errstate(divide='ignore', invalid='ignore'):
                    corrected = q_obs * (x / q_hist)
                corrected = np.where(np.isfinite(corrected), corrected, q_obs)
            if cap_at_observed_max:
                corrected = np.minimum(corrected, om.max())
            out[target] = corrected

    if lower is not None or upper is not None:
        out = np.clip(out, lower, upper)
    return pd.Series(out, index=fut.index, name=fut.name)


def bias_correct(obs, hist, fut, specs=QDM_SPECS, **kwargs):
    """Apply QDM to every variable that the three frames share.

    All three are DataFrames with a 'time' column. Returns a copy of `fut` with
    the corrected columns replaced.
    """
    def indexed(df):
        return df.set_index(pd.DatetimeIndex(df['time']))

    o, h, f = indexed(obs), indexed(hist), indexed(fut)
    result = fut.copy()
    for column, spec in specs.items():
        if column not in o or column not in h or column not in f:
            continue
        corrected = quantile_delta_mapping(
            o[column], h[column], f[column], kind=spec['kind'],
            trace=spec.get('trace'), lower=spec.get('lower'),
            upper=spec.get('upper'), by_hour=spec.get('by_hour', False),
            cap_at_observed_max=spec.get('cap_at_observed_max', False),
            **kwargs)
        result[column] = corrected.to_numpy()
    return result


def soil_air_offsets(observed):
    """Mean soil-minus-air temperature by calendar month and hour of day.

    Soil temperature has no projection of its own in the regional models
    used here, and it cannot be left at its observed values while the air
    warms. Near the surface it follows air temperature with a lag and an
    offset that depend on the season and the time of day (the soil is warmer
    than the air at night and in winter, cooler at midday in summer), so the
    observed offset is learned per (month, hour) and added to the projected
    air temperature. This keeps the observed soil-air relationship -- and so
    the sign and size of the ground heat flux GLM sees -- while letting the
    soil warm with the air.
    """
    df = observed.dropna(subset=['AirTemp', 'SoilTemp'])
    if df.empty:
        return None
    times = pd.DatetimeIndex(df['time'])
    difference = (df['SoilTemp'] - df['AirTemp']).to_numpy(dtype=float)
    offsets = pd.Series(difference).groupby(
        [times.month, times.hour]).mean()
    offsets.index = offsets.index.set_names(['month', 'hour'])
    return offsets


def apply_soil_offsets(df, offsets):
    """Set SoilTemp to AirTemp plus the observed (month, hour) offset."""
    out = df.copy()
    times = pd.DatetimeIndex(out['time'])
    keys = pd.MultiIndex.from_arrays([times.month, times.hour],
                                     names=['month', 'hour'])
    offset = offsets.reindex(keys).to_numpy(dtype=float)
    # An hour never seen in the observations (e.g. a coarser observed
    # timestep) falls back to that month's mean offset.
    if np.isnan(offset).any():
        monthly = offsets.groupby(level='month').mean()
        fallback = monthly.reindex(times.month).to_numpy(dtype=float)
        offset = np.where(np.isnan(offset), fallback, offset)
    out['SoilTemp'] = out['AirTemp'].to_numpy(dtype=float) + offset
    return out
