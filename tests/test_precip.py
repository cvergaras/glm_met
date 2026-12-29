import numpy as np
import pandas as pd
import pytest

from glm_met.core import finalize
from glm_met.precip import (MM_PER_HOUR, calibrate_snow_threshold,
                            disaggregate_daily, gauge_day, snow_fraction,
                            split_phase, wet_bulb_c)


def frame(days=4, temp=15.0, rh=80.0, start='2020-06-01'):
    times = pd.date_range(start, periods=days * 24, freq='h')
    return pd.DataFrame({'time': times, 'AirTemp': temp, 'RelHum': rh,
                         'Rain': 0.0, 'Snow': 0.0})


def put(df, when, mm, column='Rain'):
    df.loc[df['time'] == pd.Timestamp(when), column] = mm / MM_PER_HOUR


def day_totals(df, stamp):
    label, _ = gauge_day(df['time'], stamp)
    return ((df['Rain'] + df['Snow']) * MM_PER_HOUR).groupby(label).sum()


@pytest.mark.parametrize('stamp,first', [('start', 9), ('end', 10)])
def test_gauge_day_runs_9am_to_9am(stamp, first):
    times = pd.date_range('2020-06-01', periods=48, freq='h')
    label, position = gauge_day(times, stamp)
    assert label[first - 1] == pd.Timestamp('2020-06-01')
    assert label[first] == pd.Timestamp('2020-06-02')
    assert position[first] == 0


def test_wet_hours_are_scaled_and_keep_their_timing():
    df = frame()
    for hour, mm in ((14, 10), (15, 24), (16, 6)):
        put(df, f'2020-06-01 {hour}:00', mm)
    daily = pd.Series({pd.Timestamp('2020-06-02'): 20.0})
    out, summary = disaggregate_daily(df, daily, 'start')
    mm = (out['Rain'] * MM_PER_HOUR).to_numpy()
    assert mm[14:17] == pytest.approx([5, 12, 3])
    assert mm.sum() == pytest.approx(20)
    assert summary['days_scaled'] == 1


def test_dry_base_day_borrows_a_storm_pattern_not_drizzle():
    df = frame(days=6)
    put(df, '2020-06-01 15:00', 30)
    put(df, '2020-06-01 16:00', 10)
    days = pd.date_range('2020-06-01', '2020-06-07')
    daily = pd.Series(0.0, index=days)
    daily['2020-06-02'] = 20.0
    daily['2020-06-04'] = 8.0   # the base has nothing on this day
    out, summary = disaggregate_daily(df, daily, 'start')
    assert summary['days_with_borrowed_pattern'] == 1
    mm = pd.Series((out['Rain'] * MM_PER_HOUR).to_numpy(), index=out['time'])
    assert mm['2020-06-03 15:00'] == pytest.approx(6)
    assert mm['2020-06-03 16:00'] == pytest.approx(2)
    assert (mm > 0).sum() == 4


def test_dry_daily_value_removes_rain_and_missing_value_keeps_it():
    df = frame()
    put(df, '2020-06-01 15:00', 5)
    put(df, '2020-06-02 15:00', 7)
    daily = pd.Series({pd.Timestamp('2020-06-02'): 0.0})
    out, _ = disaggregate_daily(df, daily, 'start')
    totals = day_totals(out, 'start')
    assert totals['2020-06-02'] == 0
    assert totals['2020-06-03'] == pytest.approx(7)


def test_totals_are_conserved_with_snow_on_random_weather():
    rng = np.random.default_rng(1)
    df = frame(days=400, start='2020-01-01')
    n = len(df)
    df['AirTemp'] = 3 + 5 * np.sin(np.arange(n) / 700) + rng.normal(0, 2, n)
    total = np.where(rng.random(n) < 0.1, rng.exponential(0.05, n), 0.0)
    share = snow_fraction(df['AirTemp'], df['RelHum'], 0.8)
    df['Snow'], df['Rain'] = total * share, total * (1 - share)
    days = pd.date_range('2020-01-01', periods=402)
    daily = pd.Series(np.where(rng.random(402) < 0.6, rng.exponential(6, 402), 0),
                      index=days)
    for stamp in ('start', 'end'):
        out, _ = disaggregate_daily(df, daily, stamp)
        got = day_totals(out, stamp).iloc[1:-1]
        assert got.to_numpy() == pytest.approx(daily[got.index].to_numpy(), abs=1e-9)
        assert (out['Snow'] >= 0).all() and (out['Rain'] >= -1e-15).all()
        assert out['Snow'].sum() > 0


def test_scaling_keeps_the_base_snow_share():
    df = frame()
    put(df, '2020-06-01 15:00', 0.5, 'Rain')
    put(df, '2020-06-01 15:00', 1.5, 'Snow')
    out, _ = disaggregate_daily(df, pd.Series({pd.Timestamp('2020-06-02'): 4.0}),
                                'start')
    assert out['Snow'].sum() * MM_PER_HOUR == pytest.approx(3.0)
    assert out['Rain'].sum() * MM_PER_HOUR == pytest.approx(1.0)


def test_wet_bulb_matches_stull_reference():
    assert wet_bulb_c(20.0, 50.0) == pytest.approx(13.7, abs=0.05)
    assert wet_bulb_c(5.0, 40.0) < 5.0


def test_threshold_is_recovered_and_warming_reduces_snow():
    rng = np.random.default_rng(2)
    df = frame(days=365)
    n = len(df)
    df['AirTemp'] = rng.normal(2, 4, n)
    df['Rain'] = rng.exponential(0.01, n)
    phases = split_phase(df, 0.9)
    assert calibrate_snow_threshold(phases) == pytest.approx(0.9, abs=0.02)
    assert (phases['Rain'] + phases['Snow']).to_numpy() == pytest.approx(
        df['Rain'].to_numpy())
    warm = split_phase(df.assign(AirTemp=df['AirTemp'] + 2), 0.9)
    assert warm['Snow'].sum() < phases['Snow'].sum()


def test_snow_depth_is_ten_times_water_equivalent(capsys):
    df = frame(days=1)
    df['Snow'] = 0.001
    for column in ('ShortWave', 'LongWave', 'WindSpeed'):
        df[column] = 1.0
    assert finalize(df, snow_units='depth')['Snow'].iloc[0] == pytest.approx(0.01)
    assert 'WARN' not in capsys.readouterr().out
    assert finalize(df)['Snow'].iloc[0] == pytest.approx(0.001)
    assert 'depth' in capsys.readouterr().out
