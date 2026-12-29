import numpy as np
import pandas as pd
import pytest

from glm_met.climate.wateryear import (complete_water_years, extract_water_year,
                                       infer_timestep,
                                       last_complete_water_year,
                                       parse_water_year_start, splice,
                                       tile_water_year, tile_water_years,
                                       water_year_of, water_year_start_for)


def make_series(start, end, freq='h', seed=0):
    times = pd.date_range(start, end, freq=freq)
    rng = np.random.default_rng(seed)
    doy = times.dayofyear.to_numpy()
    return pd.DataFrame({
        'time': times,
        'AirTemp': 15 + 10 * np.sin(2 * np.pi * (doy - 200) / 365)
                   + 3 * np.sin(2 * np.pi * times.hour / 24)
                   + rng.normal(0, 0.5, len(times)),
        'ShortWave': np.maximum(0, 800 * np.sin(np.pi * (times.hour - 6) / 12)),
        'LongWave': 320.0,
        'RelHum': 60.0,
        'WindSpeed': 3.0,
        'Rain': rng.gamma(0.2, 0.005, len(times)),
        'Snow': 0.0,
    })


def test_water_year_start_follows_latitude():
    assert water_year_start_for(-32.0) == (7, 1)     # temperate south
    assert water_year_start_for(-12.5) == (10, 1)    # monsoonal north


def test_water_year_labelling_spans_the_new_year():
    assert water_year_of('2024-08-01', (7, 1)) == 2024
    assert water_year_of('2025-03-01', (7, 1)) == 2024
    assert water_year_of('2025-07-01', (7, 1)) == 2025


def test_parse_water_year_start_rejects_nonsense():
    assert parse_water_year_start('10-01') == (10, 1)
    with pytest.raises(ValueError):
        parse_water_year_start('13-45')


def test_last_complete_water_year_ignores_partial_years():
    df = make_series('2023-01-01', '2025-09-15 23:00')
    assert last_complete_water_year(df, (7, 1)) == 2024


def test_last_complete_water_year_raises_without_a_full_year():
    df = make_series('2024-08-01', '2025-06-30 23:00')
    with pytest.raises(ValueError, match='complete water year'):
        last_complete_water_year(df, (7, 1))


def test_tiling_is_continuous_and_complete():
    template = extract_water_year(make_series('2023-01-01', '2025-01-01'),
                                  2023, (7, 1))
    out = tile_water_year(template, '2026-07-01', '2031-06-30 23:00', (7, 1))
    times = pd.DatetimeIndex(out['time'])
    assert not out.isna().any().any()
    assert infer_timestep(times) == pd.Timedelta(hours=1)
    # no gaps and no duplicates anywhere in the tiled span
    assert len(times) == len(pd.date_range(times[0], times[-1], freq='h'))
    assert times.is_monotonic_increasing and not times.duplicated().any()


def test_leap_day_dropped_when_target_year_is_not_leap():
    # template water year 2023-07 -> 2024-06 contains 29 Feb 2024
    template = extract_water_year(make_series('2023-01-01', '2025-01-01'),
                                  2023, (7, 1))
    times = pd.DatetimeIndex(template['time'])
    assert ((times.month == 2) & (times.day == 29)).any()

    out = tile_water_year(template, '2026-07-01', '2028-06-30 23:00', (7, 1))
    out_times = pd.DatetimeIndex(out['time'])
    assert not ((out_times.year == 2027) & (out_times.month == 2)
                & (out_times.day == 29)).any()
    assert not out.isna().any().any()


def test_leap_day_filled_from_28_feb_when_template_lacks_one():
    # template water year 2024-07 -> 2025-06 has no 29 Feb
    template = extract_water_year(make_series('2024-01-01', '2026-01-01'),
                                  2024, (7, 1))
    times = pd.DatetimeIndex(template['time'])
    assert not ((times.month == 2) & (times.day == 29)).any()

    out = tile_water_year(template, '2027-07-01', '2029-06-30 23:00', (7, 1),
                          seam_blend_days=0)
    out_times = pd.DatetimeIndex(out['time'])
    leap = out[(out_times.year == 2028) & (out_times.month == 2)
               & (out_times.day == 29)]
    prior = out[(out_times.year == 2028) & (out_times.month == 2)
                & (out_times.day == 28)]
    assert len(leap) == 24
    assert not leap.isna().any().any()
    np.testing.assert_allclose(leap['AirTemp'].to_numpy(),
                               prior['AirTemp'].to_numpy())


def test_2100_is_not_a_leap_year():
    # 2100 is divisible by 4 but not 400, so it is not a leap year. Getting
    # this wrong inserts a phantom day right at the projection horizon.
    template = extract_water_year(make_series('2023-01-01', '2025-01-01'),
                                  2023, (7, 1))
    out = tile_water_year(template, '2099-07-01', '2100-06-30 23:00', (7, 1))
    times = pd.DatetimeIndex(out['time'])
    assert not ((times.year == 2100) & (times.month == 2)
                & (times.day == 29)).any()
    assert not out.isna().any().any()


def test_seam_blending_removes_the_wrap_step():
    template = extract_water_year(make_series('2023-01-01', '2025-01-01'),
                                  2023, (7, 1))
    blended = tile_water_year(template, '2026-07-01', '2031-06-30 23:00',
                              (7, 1), seam_blend_days=5)
    raw = tile_water_year(template, '2026-07-01', '2031-06-30 23:00',
                          (7, 1), seam_blend_days=0)

    def wrap_step(df, year):
        times = pd.DatetimeIndex(df['time'])
        seam = pd.Timestamp(year=year, month=7, day=1)
        after = df.loc[times == seam, 'AirTemp'].iloc[0]
        before = df.loc[times == seam - pd.Timedelta(hours=1), 'AirTemp'].iloc[0]
        return abs(after - before)

    for year in (2027, 2028, 2029):
        assert wrap_step(blended, year) < 1e-9
        # the unsmoothed series really does step, so the test above is meaningful
        assert wrap_step(raw, year) > 0.1


def test_blending_leaves_rain_totals_untouched():
    # Crossfading precipitation would invent drizzle and change the water
    # balance, so Rain must pass through unmodified.
    template = extract_water_year(make_series('2023-01-01', '2025-01-01'),
                                  2023, (7, 1))
    blended = tile_water_year(template, '2026-07-01', '2031-06-30 23:00',
                              (7, 1), seam_blend_days=5)
    raw = tile_water_year(template, '2026-07-01', '2031-06-30 23:00',
                          (7, 1), seam_blend_days=0)
    assert blended['Rain'].sum() == pytest.approx(raw['Rain'].sum())
    assert blended['Rain'].min() >= 0


def test_splice_removes_the_handover_step():
    observed = make_series('2024-01-01', '2025-06-30 23:00', seed=1)
    projected = make_series('2025-07-01', '2026-06-30 23:00', seed=2)
    projected['AirTemp'] += 5.0  # force a visible mismatch at the join

    joined = splice(observed, projected, blend_days=5)
    times = pd.DatetimeIndex(joined['time'])
    seam = pd.Timestamp('2025-07-01')
    step = abs(joined.loc[times == seam, 'AirTemp'].iloc[0]
               - joined.loc[times == seam - pd.Timedelta(hours=1), 'AirTemp'].iloc[0])
    assert step < 1e-9
    # observations are never modified by the splice
    pd.testing.assert_frame_equal(
        joined.iloc[:len(observed)].reset_index(drop=True),
        observed.reset_index(drop=True))


def make_offset_series(start, end, seed=3):
    """A series whose timestamps sit on the half hour.

    BARRA-C2 lands here whenever a half-hour timezone offset is applied, as in
    the Northern Territory (UTC+9:30).
    """
    times = pd.date_range(start, end, freq='h')
    rng = np.random.default_rng(seed)
    doy = times.dayofyear.to_numpy()
    return pd.DataFrame({
        'time': times,
        'AirTemp': 27 + 3 * np.sin(2 * np.pi * (doy - 30) / 365)
                   + rng.normal(0, 0.5, len(times)),
        'RelHum': 70.0, 'WindSpeed': 3.0, 'LongWave': 420.0,
        'ShortWave': 100.0, 'Rain': rng.gamma(0.2, 0.01, len(times)),
        'Snow': 0.0, 'SoilTemp': 27.0,
    })


def test_cycling_preserves_sub_hourly_phase():
    # Anchoring each cycled year on its midnight water-year boundary would
    # generate an on-the-hour grid that matches nothing in a half-hour template,
    # emptying every projected row.
    template = make_offset_series('1996-10-01 00:30', '2006-09-30 23:30')
    out = tile_water_years(template, '2026-04-04 23:30', '2040-12-31 22:30',
                           (10, 1))
    times = pd.DatetimeIndex(out['time'])
    assert not out.isna().any().any()
    assert sorted(times.minute.unique()) == [30]
    assert len(times) == len(pd.date_range(times[0], times[-1], freq='h'))


def test_cycling_restores_interannual_variability():
    # The point of cycling: repeating one year gives identical annual totals
    # forever, which is unusable for anything driven by drought sequencing.
    template = make_offset_series('1996-10-01 00:30', '2006-09-30 23:30')
    cycled = tile_water_years(template, '2010-10-01 00:30', '2040-09-30 23:30',
                              (10, 1))
    single = tile_water_year(
        extract_water_year(template, 2000, (10, 1)),
        '2010-10-01 00:30', '2040-09-30 23:30', (10, 1))

    def relative_spread(df):
        # Group by water year: calendar years straddle the Oct-Sep boundary and
        # differ in length across leap years, which would show up as a spread
        # that has nothing to do with the forcing. Reported relative to the
        # mean so the two strategies are comparable.
        labels = [water_year_of(t, (10, 1)) for t in df['time']]
        annual = df.assign(wy=labels).groupby('wy')['Rain'].mean().iloc[1:-1]
        return annual.std() / annual.mean()

    # Repeating one year is not bit-identical year to year: a water year holding
    # 29 February is a day longer, which moves the annual mean by ~0.03%. That
    # is the floor.
    assert relative_spread(single) < 1e-3
    # Cycling should hand back the template's own interannual spread -- that is
    # the whole point, so compare against it rather than an absolute threshold.
    assert relative_spread(cycled) == pytest.approx(relative_spread(template),
                                                    rel=0.3)
    assert relative_spread(cycled) > 50 * relative_spread(single)


def test_cycling_repeats_with_the_template_period():
    template = make_offset_series('1996-10-01 00:30', '2001-09-30 23:30')
    period = len(complete_water_years(template, (10, 1)))
    assert period > 1

    out = tile_water_years(template, '2010-10-01 00:30', '2040-09-30 23:30',
                           (10, 1), seam_blend_days=0)
    labels = [water_year_of(t, (10, 1)) for t in out['time']]
    annual = out.assign(wy=labels).groupby('wy')['Rain'].mean()
    # a water year and the one exactly one cycle later draw the same template
    assert annual.loc[2011] == pytest.approx(annual.loc[2011 + period], rel=1e-9)
    assert annual.loc[2011] != pytest.approx(annual.loc[2011 + 1], rel=1e-6)


def test_detrending_removes_the_wrap_sawtooth():
    # A template carrying its own warming trend steps down every time the cycle
    # wraps back to its first year.
    times = pd.date_range('1996-10-01 00:30', '2016-09-30 23:30', freq='h')
    years = (np.asarray(times.year, dtype=float)
             + (np.asarray(times.dayofyear, dtype=float) - 1) / 365.25)
    template = pd.DataFrame({
        'time': times, 'AirTemp': 27 + 0.5 * (years - 1996),
        'RelHum': 70.0, 'WindSpeed': 3.0, 'LongWave': 420.0,
        'ShortWave': 100.0, 'Rain': 0.001, 'Snow': 0.0, 'SoilTemp': 27.0})

    out = tile_water_years(template, '2030-10-01 00:30', '2090-09-30 23:30',
                           (10, 1), seam_blend_days=0)
    year = pd.DatetimeIndex(out['time']).year
    annual = out.assign(y=year).groupby('y')['AirTemp'].mean()
    # with the trend removed the cycle carries no drift and no reset
    assert annual.max() - annual.min() < 0.05

    drifting = tile_water_years(template, '2030-10-01 00:30', '2090-09-30 23:30',
                                (10, 1), seam_blend_days=0, detrend_template=False)
    annual_drift = drifting.assign(
        y=pd.DatetimeIndex(drifting['time']).year).groupby('y')['AirTemp'].mean()
    assert annual_drift.max() - annual_drift.min() > 5.0
