"""Hourly rain and snow from daily gauge-based totals.

SILO's daily rainfall is anchored to rain gauges but is daily and does not
separate snow. A reanalysis is hourly and separates snow, but its amounts are
the model's own. Here the daily product sets how much falls and the
reanalysis sets when, and in which phase.
"""

import numpy as np
import pandas as pd

# A gauge day runs from 9 am to 9 am local time and is labelled with the date
# it ends on.
GAUGE_HOUR = 9
# Below this daily total (mm) the hourly source is treated as dry: its timing
# is a trace of drizzle, not a usable storm pattern.
DRY_BASE_MM = 0.2
# A day must hold this much in the hourly source (mm) to lend its pattern.
MIN_DONOR_MM = 1.0
DONOR_POOL = 10
# Half-width (degC of wet-bulb) of the band where rain and snow mix.
SNOW_BAND_C = 1.0
DEFAULT_SNOW_THRESHOLD_C = 0.5
# Mean annual snowfall (mm water equivalent) below which snow is ignored.
MIN_SNOW_MM_PER_YEAR = 1.0
MM_PER_HOUR = 1000.0 / 24.0  # an hourly m/day rate -> mm fallen in that hour


def wet_bulb_c(temp_c, rel_hum_pct):
    """Wet-bulb temperature (degC) from screen-level data; Stull (2011)."""
    t = np.asarray(temp_c, dtype=float)
    rh = np.clip(np.asarray(rel_hum_pct, dtype=float), 5.0, 99.0)
    return (t * np.arctan(0.151977 * np.sqrt(rh + 8.313659))
            + np.arctan(t + rh) - np.arctan(rh - 1.676331)
            + 0.00391838 * rh ** 1.5 * np.arctan(0.023101 * rh) - 4.686035)


def snow_fraction(temp_c, rel_hum_pct, threshold_c=DEFAULT_SNOW_THRESHOLD_C):
    """Share of precipitation falling as snow: 1 below the band, 0 above it."""
    tw = wet_bulb_c(temp_c, rel_hum_pct)
    return np.clip((threshold_c + SNOW_BAND_C - tw) / (2.0 * SNOW_BAND_C), 0.0, 1.0)


def snow_mm_per_year(df):
    """Mean annual snowfall of an hourly frame, mm water equivalent."""
    if 'Snow' not in df or len(df) == 0:
        return 0.0
    return float(df['Snow'].sum() * MM_PER_HOUR / (len(df) / (24 * 365.25)))


def calibrate_snow_threshold(df):
    """Wet-bulb threshold at which the split reproduces the frame's snowfall.

    Falls back to DEFAULT_SNOW_THRESHOLD_C where it hardly ever snows.
    """
    if snow_mm_per_year(df) < MIN_SNOW_MM_PER_YEAR:
        return DEFAULT_SNOW_THRESHOLD_C
    total = (df['Rain'] + df['Snow']).to_numpy(dtype=float)
    ok = (np.isfinite(total) & (total > 0) & df['AirTemp'].notna().to_numpy()
          & df['RelHum'].notna().to_numpy())
    total = total[ok]
    temp, rh = df['AirTemp'].to_numpy()[ok], df['RelHum'].to_numpy()[ok]
    target = float(df['Snow'].to_numpy(dtype=float)[ok].sum())
    low, high = -5.0, 6.0
    for _ in range(40):  # snowfall rises monotonically with the threshold
        mid = 0.5 * (low + high)
        if (total * snow_fraction(temp, rh, mid)).sum() < target:
            low = mid
        else:
            high = mid
    return 0.5 * (low + high)


def split_phase(df, threshold_c):
    """Split a frame's Rain (holding total precipitation) into Rain and Snow."""
    out = df.copy()
    share = snow_fraction(out['AirTemp'], out['RelHum'], threshold_c)
    total = out['Rain'].to_numpy(dtype=float)
    out['Snow'] = total * share
    out['Rain'] = total - out['Snow']
    return out


def gauge_day(times, flux_stamp):
    """Gauge-day label of each hourly row, and the row's position in that day.

    With 'start' stamps the row at HH covers [HH, HH+1), so a gauge day is the
    rows 09:00-08:00; with 'end' stamps it is 10:00-09:00.
    """
    first_hour = GAUGE_HOUR if flux_stamp == 'start' else GAUGE_HOUR + 1
    shifted = pd.DatetimeIndex(times) + pd.Timedelta(hours=24 - first_hour)
    return shifted.normalize(), np.asarray(shifted.hour)


def disaggregate_daily(base, daily_mm, flux_stamp='end'):
    """Hourly Rain and Snow whose gauge-day totals match `daily_mm`.

    `base` is an hourly frame (time, Rain, Snow, AirTemp, RelHum; m/day), and
    `daily_mm` a Series of daily totals (rain plus melted snow) by gauge day.

    * Both wet: the base hours are scaled to the daily total and keep their
      own snow share.
    * Daily wet, base dry: the hourly pattern is borrowed from a base day in
      the same calendar month with a similar daily total, and its phase set
      by that hour's actual wet-bulb temperature.
    * Daily dry: zero.
    * No daily value: base left as it is.

    Returns (frame, summary).
    """
    out = base.copy()
    snow = (base['Snow'] if 'Snow' in base else pd.Series(0.0, index=base.index))
    snow = snow.fillna(0.0).clip(lower=0).to_numpy(dtype=float)
    total = base['Rain'].fillna(0.0).clip(lower=0).to_numpy(dtype=float) + snow
    with np.errstate(divide='ignore', invalid='ignore'):
        share = np.where(total > 0, snow / total, 0.0)

    labels, position = gauge_day(base['time'], flux_stamp)
    days, code = np.unique(labels.to_numpy(), return_inverse=True)
    days = pd.DatetimeIndex(days)
    pattern = np.zeros((len(days), 24))
    pattern[code, position] = total * MM_PER_HOUR
    present = np.zeros((len(days), 24), dtype=bool)
    present[code, position] = True
    hours = present.sum(axis=1)
    base_mm = pattern.sum(axis=1)
    target = daily_mm.reindex(days).to_numpy(dtype=float)
    known = np.isfinite(target)
    # The record's first and last gauge days are partly outside it; only the
    # share of the total for the hours held can be placed.
    goal = np.where(known, target * hours / 24.0, np.nan)

    result = pattern.copy()
    result[known & (goal <= 0)] = 0.0
    wet = known & (goal > 0)
    scaled = wet & (base_mm > DRY_BASE_MM)
    result[scaled] *= (goal[scaled] / base_mm[scaled])[:, None]

    borrowed = np.flatnonzero(wet & ~scaled)
    can_lend = wet & (base_mm >= MIN_DONOR_MM) & (hours == 24)
    months = np.asarray(days.month)
    for d in borrowed:
        pool = np.flatnonzero(can_lend & (months == months[d]))
        if len(pool) == 0:
            pool = np.flatnonzero(can_lend)
        shape = None
        if len(pool):
            order = np.argsort(np.abs(target[pool] - target[d]), kind='stable')
            pool = pool[order[:DONOR_POOL]]
            # Deterministic, but not always the same donor for equal totals.
            shape = pattern[pool[days[d].toordinal() % len(pool)]] * present[d]
        if shape is None or shape.sum() <= 0:
            shape = present[d].astype(float)
        result[d] = shape / shape.sum() * goal[d]

    hourly = result[code, position] / MM_PER_HOUR
    threshold = calibrate_snow_threshold(base)
    from_borrowed = np.isin(code, borrowed)
    if from_borrowed.any():
        if snow_mm_per_year(base) >= MIN_SNOW_MM_PER_YEAR:
            by_temp = snow_fraction(base['AirTemp'], base['RelHum'], threshold)
            share = np.where(from_borrowed, np.nan_to_num(by_temp), share)
        else:
            share = np.where(from_borrowed, 0.0, share)
    out['Snow'] = hourly * share
    out['Rain'] = hourly - out['Snow']

    placed = float(np.nansum(goal))
    years = max(known.sum() / 365.25, 1e-9)
    summary = {
        'days_matched': int(known.sum()),
        'days_without_daily_value': int((~known).sum()),
        'daily_total_mm_per_yr': round(placed / years, 1),
        'hourly_source_mm_per_yr': round(float(base_mm[known].sum()) / years, 1),
        'days_scaled': int(scaled.sum()),
        'days_with_borrowed_pattern': int(len(borrowed)),
        'share_of_total_borrowed': (round(float(goal[borrowed].sum()) / placed, 3)
                                    if placed > 0 else 0.0),
        'snow_mm_we_per_yr': round(snow_mm_per_year(out), 1),
        'snow_wet_bulb_threshold_degC': round(threshold, 2),
    }
    return out, summary


def print_summary(summary, hourly_name):
    print(f"[INFO] Precipitation: SILO {summary['daily_total_mm_per_yr']:.0f} mm/yr "
          f"vs {hourly_name} {summary['hourly_source_mm_per_yr']:.0f} mm/yr; "
          f"{summary['days_scaled']} wet days scaled, "
          f"{summary['days_with_borrowed_pattern']} given a borrowed hourly pattern "
          f"({summary['share_of_total_borrowed']:.0%} of the total)")
    if summary['snow_mm_we_per_yr'] >= MIN_SNOW_MM_PER_YEAR:
        print(f"[INFO]   of which snow {summary['snow_mm_we_per_yr']:.0f} mm "
              "water equivalent/yr")
    if summary['days_without_daily_value']:
        print(f"[WARN] {summary['days_without_daily_value']} days have no SILO "
              f"value; {hourly_name} precipitation kept there")
