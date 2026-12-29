"""Water-year handling for the projected segment of a met series.

The projected part of a met file is built by repeating a single observed water
year forward. A *water* year rather than a calendar year, so the join between
repetitions lands where the lake carries least memory of the preceding year:
the winter mixing minimum in the temperate south, the end of the dry season in
the monsoonal north. Splicing on 1 January would cut through peak
stratification, which is the worst possible place to introduce a step.
"""

import numpy as np
import pandas as pd

# Water-year start as (month, day).
SOUTHERN_WATER_YEAR = (7, 1)    # 1 July, around the winter mixing minimum
NORTHERN_WATER_YEAR = (10, 1)   # 1 October, ahead of the monsoonal wet season
TROPIC_OF_CAPRICORN = -23.5

# Columns whose seam discontinuity is smoothed. Rain and Snow are deliberately
# excluded: crossfading precipitation invents drizzle that never fell and
# changes the water balance. ShortWave is excluded because the wrap falls at
# local midnight, where it is zero on both sides anyway.
BLEND_COLUMNS = ('AirTemp', 'RelHum', 'WindSpeed', 'LongWave', 'SoilTemp')


def water_year_start_for(lat):
    """Default water-year start (month, day) for a latitude.

    North of the Tropic of Capricorn the year is organised around the monsoon,
    so it starts before the wet season; south of it, around winter mixing.
    """
    return NORTHERN_WATER_YEAR if lat > TROPIC_OF_CAPRICORN else SOUTHERN_WATER_YEAR


def parse_water_year_start(text):
    """Parse a 'MM-DD' water-year start into (month, day)."""
    try:
        month, day = (int(part) for part in str(text).split('-'))
        pd.Timestamp(year=2001, month=month, day=day)
    except (ValueError, TypeError):
        raise ValueError(f"Water-year start must be MM-DD, got {text!r}")
    return month, day


def water_year_of(timestamp, start_md):
    """Label of the water year containing `timestamp`.

    The label is the calendar year the water year *starts* in, so with a 1 July
    start, 2024-08-01 and 2025-03-01 are both in water year 2024.
    """
    ts = pd.Timestamp(timestamp)
    month, day = start_md
    return ts.year if (ts.month, ts.day) >= (month, day) else ts.year - 1


def water_year_bounds(label, start_md):
    """(start, end) timestamps of the water year with the given label.

    End is exclusive: the first instant of the following water year.
    """
    month, day = start_md
    start = pd.Timestamp(year=label, month=month, day=day)
    end = pd.Timestamp(year=label + 1, month=month, day=day)
    return start, end


def infer_timestep(times):
    """Modal spacing of a time series, as a Timedelta."""
    times = pd.DatetimeIndex(times)
    if len(times) < 2:
        raise ValueError("Need at least two timestamps to infer a timestep")
    return times.to_series().diff().dropna().mode().iloc[0]


def last_complete_water_year(df, start_md, time_col='time'):
    """Label of the last water year fully covered by `df`.

    Partial years are rejected: repeating a water year that is missing its last
    three months would silently drop a season from every projected year.
    """
    times = pd.DatetimeIndex(df[time_col])
    step = infer_timestep(times)
    first, last = times.min(), times.max()

    label = water_year_of(last, start_md)
    while label >= water_year_of(first, start_md):
        start, end = water_year_bounds(label, start_md)
        if start >= first and (end - step) <= last:
            covered = times[(times >= start) & (times < end)]
            expected = len(pd.date_range(start, end - step, freq=step))
            # Allow one day of slack for leap-day and DST edge cases.
            if len(covered) >= expected - int(pd.Timedelta(days=1) / step):
                return label
        label -= 1
    raise ValueError(
        "The observed record does not contain a complete water year "
        f"(starting {start_md[0]:02d}-{start_md[1]:02d}); got "
        f"{first.date()} to {last.date()}. Fetch a longer observed period."
    )


def extract_water_year(df, label, start_md, time_col='time'):
    """Rows of `df` falling in the given water year."""
    start, end = water_year_bounds(label, start_md)
    times = pd.DatetimeIndex(df[time_col])
    return df[(times >= start) & (times < end)].reset_index(drop=True)


def _template_lookup(template, start_md, time_col='time'):
    """Index the template by position-in-year, for date-based lookup.

    Keyed on (month, day, hour, minute) so tiling is a join rather than an
    offset arithmetic problem, which makes both leap-day directions fall out
    naturally: a 29 February target simply finds no key and is filled from
    28 February, and a 29 February template row is never looked up in a
    non-leap target year.
    """
    times = pd.DatetimeIndex(template[time_col])
    keys = pd.MultiIndex.from_arrays(
        [times.month, times.day, times.hour, times.minute],
        names=['month', 'day', 'hour', 'minute'])
    values = template.drop(columns=[time_col])
    values.index = keys
    return values[~values.index.duplicated(keep='first')]


def _rows_from_lookup(lookup, target_times):
    """Pull one row per target timestamp out of a position-in-year lookup."""
    keys = pd.MultiIndex.from_arrays(
        [target_times.month, target_times.day, target_times.hour,
         target_times.minute],
        names=['month', 'day', 'hour', 'minute'])
    out = lookup.reindex(keys)

    # 29 February in a leap target year with a non-leap template: fall back to
    # 28 February at the same time of day. Without this the row stays NaN and
    # GLM sees a gap in its forcing.
    missing = out.isna().all(axis=1).to_numpy()
    if missing.any():
        is_leap_day = missing & (target_times.month == 2) & (target_times.day == 29)
        fallback_keys = pd.MultiIndex.from_arrays(
            [np.where(is_leap_day, 2, target_times.month),
             np.where(is_leap_day, 28, target_times.day),
             target_times.hour, target_times.minute],
            names=['month', 'day', 'hour', 'minute'])
        filled = lookup.reindex(fallback_keys)
        mask = np.broadcast_to(missing[:, None], out.shape)
        out = pd.DataFrame(np.where(mask, filled.to_numpy(), out.to_numpy()),
                           columns=out.columns, index=out.index)
    return out.reset_index(drop=True)


def tile_water_year(template, start, end, start_md, time_col='time',
                    seam_blend_days=5.0):
    """Repeat one water year of data across [start, end].

    `template` must hold exactly one water year. The output runs on the same
    timestep, carries the same columns, and is continuous across every wrap
    from one repetition to the next.
    """
    template = template.reset_index(drop=True)
    step = infer_timestep(pd.DatetimeIndex(template[time_col]))
    target_times = pd.date_range(pd.Timestamp(start), pd.Timestamp(end), freq=step)
    if len(target_times) == 0:
        return template.iloc[0:0].copy()

    lookup = _template_lookup(template, start_md, time_col=time_col)
    out = _rows_from_lookup(lookup, target_times)
    out.insert(0, time_col, target_times)
    out = _blend_seams(out, template, start_md, time_col, seam_blend_days)
    return out


def _blend_seams(tiled, template, start_md, time_col, blend_days):
    """Ramp out the step where each repetition wraps onto the next.

    Repeating a single year joins that year's last hour to its own first hour,
    so any difference between them repeats as a step every year. A linear ramp
    over the first `blend_days` of each water year starts the series at the
    previous repetition's closing value and eases onto the template.
    """
    if not blend_days or blend_days <= 0 or len(tiled) == 0:
        return tiled

    columns = [c for c in BLEND_COLUMNS if c in template.columns]
    if not columns:
        return tiled

    first_row = template.iloc[0]
    last_row = template.iloc[-1]
    # Offset that removes the wrap step, applied at full strength at the seam.
    offsets = {c: float(last_row[c]) - float(first_row[c]) for c in columns
               if pd.notna(first_row[c]) and pd.notna(last_row[c])}
    if not offsets:
        return tiled

    times = pd.DatetimeIndex(tiled[time_col])
    labels = np.array([water_year_of(t, start_md) for t in times])
    year_start = pd.to_datetime(
        [water_year_bounds(int(label), start_md)[0] for label in labels])
    since_start = (times - year_start).total_seconds() / 86400.0
    progress = np.clip(since_start / float(blend_days), 0.0, 1.0)
    weight = 1.0 - progress  # 1 at the seam, 0 once the ramp completes

    out = tiled.copy()
    for column, offset in offsets.items():
        out[column] = out[column].to_numpy() + offset * weight
    return out


def splice(observed, projected, time_col='time', blend_days=5.0):
    """Join an observed series to a projected one, ramping out any step.

    The projected segment starts from a repeated water year whose opening
    values need not match the last observed values. Left unsmoothed that shows
    up as a jump on the day the record hands over.
    """
    observed = observed.reset_index(drop=True)
    projected = projected.reset_index(drop=True)
    if len(observed) == 0:
        return projected
    if len(projected) == 0:
        return observed

    columns = [c for c in BLEND_COLUMNS
               if c in observed.columns and c in projected.columns]
    if blend_days and blend_days > 0 and columns:
        times = pd.DatetimeIndex(projected[time_col])
        since = (times - times[0]).total_seconds() / 86400.0
        weight = 1.0 - np.clip(since / float(blend_days), 0.0, 1.0)
        last_observed = observed.iloc[-1]
        first_projected = projected.iloc[0]
        for column in columns:
            if pd.isna(last_observed[column]) or pd.isna(first_projected[column]):
                continue
            offset = float(last_observed[column]) - float(first_projected[column])
            projected[column] = projected[column].to_numpy() + offset * weight

    return pd.concat([observed, projected], ignore_index=True)


# Variables whose multi-decade trend is real enough to be worth removing before
# cycling. Rainfall, wind, humidity and radiation trends over thirty years are
# dominated by interannual noise rather than signal, so detrending them would
# subtract noise rather than a trend.
DETREND_COLUMNS = ('AirTemp', 'SoilTemp')


def complete_water_years(df, start_md, time_col='time'):
    """Labels of every water year fully covered by `df`, oldest first."""
    times = pd.DatetimeIndex(df[time_col])
    step = infer_timestep(times)
    first, last = times.min(), times.max()
    labels = []
    for label in range(water_year_of(first, start_md),
                       water_year_of(last, start_md) + 1):
        start, end = water_year_bounds(label, start_md)
        if start < first or (end - step) > last:
            continue
        covered = times[(times >= start) & (times < end)]
        expected = len(pd.date_range(start, end - step, freq=step))
        if len(covered) >= expected - int(pd.Timedelta(days=1) / step):
            labels.append(label)
    return labels


def detrend(df, time_col='time', columns=DETREND_COLUMNS):
    """Remove the linear trend from a multi-year template, keeping its mean.

    Cycling a template that still contains its own warming trend steps the
    climate down every time the cycle wraps back to its first year -- a sawtooth
    of a few tenths of a degree superimposed on the projected change. Removing
    the trend leaves the template stationary so the change factors supply all of
    the trend, and the wrap carries no step.
    """
    out = df.copy()
    times = pd.DatetimeIndex(out[time_col])
    years = np.asarray(times.year, dtype=float) + (
        np.asarray(times.dayofyear, dtype=float) - 1.0) / 365.25
    centre = float(years.mean())
    for column in columns:
        if column not in out.columns:
            continue
        values = out[column].to_numpy(dtype=float)
        if not np.isfinite(values).any():
            continue
        slope, _ = np.polyfit(years[np.isfinite(values)],
                              values[np.isfinite(values)], 1)
        out[column] = values - slope * (years - centre)
    return out


def tile_water_years(template, start, end, start_md, time_col='time',
                     seam_blend_days=5.0, detrend_template=True):
    """Cycle a multi-year template across [start, end], oldest year first.

    Repeating a single water year gives a projection with no interannual
    variability at all: identical rainfall totals every year, an identical
    longest dry spell, and only whatever extremes that one year happened to
    contain. Cycling several years preserves real multi-year drought and wet
    sequences, the spread of annual totals, and the tail of the intensity
    distribution.
    """
    template = template.reset_index(drop=True)
    labels = complete_water_years(template, start_md, time_col=time_col)
    if not labels:
        raise ValueError("The template contains no complete water year")
    if len(labels) == 1:
        return tile_water_year(template, start, end, start_md, time_col=time_col,
                               seam_blend_days=seam_blend_days)

    if detrend_template:
        template = detrend(template, time_col=time_col)

    lookups = {
        label: _template_lookup(
            extract_water_year(template, label, start_md, time_col=time_col),
            start_md, time_col=time_col)
        for label in labels}

    # One grid for the whole span, generated from `start`. Building it per year
    # from the water-year boundary would anchor every year at midnight and lose
    # any sub-hourly phase the source carries -- BARRA-C2 timestamps land on the
    # half hour once a half-hour timezone offset is applied, and a midnight grid
    # then matches nothing at all.
    step = infer_timestep(pd.DatetimeIndex(template[time_col]))
    target_times = pd.date_range(pd.Timestamp(start), pd.Timestamp(end), freq=step)
    if len(target_times) == 0:
        return template.iloc[0:0].copy()

    target_labels = np.array([water_year_of(t, start_md) for t in target_times])
    first_label = int(target_labels.min())

    columns = lookups[labels[0]].columns
    out = pd.DataFrame(index=range(len(target_times)), columns=columns,
                       dtype=float)
    for label in np.unique(target_labels):
        mask = target_labels == label
        source = lookups[labels[(int(label) - first_label) % len(labels)]]
        out.loc[mask, :] = _rows_from_lookup(
            source, target_times[mask]).to_numpy()

    out.insert(0, time_col, target_times)
    return _blend_cycle_seams(out, start_md, time_col, seam_blend_days)


def _blend_cycle_seams(tiled, start_md, time_col, blend_days):
    """Ramp out the step where one cycled year hands over to the next.

    Consecutive years come from different observed years, so their values at
    the boundary do not match. The ramp starts each year at the previous year's
    closing value and eases onto its own.
    """
    if not blend_days or blend_days <= 0 or len(tiled) == 0:
        return tiled
    columns = [c for c in BLEND_COLUMNS if c in tiled.columns]
    if not columns:
        return tiled

    out = tiled.copy()
    times = pd.DatetimeIndex(out[time_col])
    labels = np.array([water_year_of(t, start_md) for t in times])
    for label in np.unique(labels)[1:]:
        mask = labels == label
        first_index = np.flatnonzero(mask)[0]
        if first_index == 0:
            continue
        year_start = water_year_bounds(int(label), start_md)[0]
        since = (times[mask] - year_start).total_seconds() / 86400.0
        weight = 1.0 - np.clip(since / float(blend_days), 0.0, 1.0)
        for column in columns:
            previous = out[column].to_numpy()[first_index - 1]
            current = out[column].to_numpy()[first_index]
            if not (np.isfinite(previous) and np.isfinite(current)):
                continue
            values = out[column].to_numpy()
            values[mask] = values[mask] + (previous - current) * weight
            out[column] = values
    return out
