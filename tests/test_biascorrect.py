import numpy as np
import pandas as pd
import pytest

from glm_met.climate.biascorrect import (apply_soil_offsets, bias_correct,
                                         quantile_delta_mapping,
                                         soil_air_offsets, _windows)


def _hourly(start, end, values_fn, seed=0):
    times = pd.date_range(start, end, freq='h')
    rng = np.random.default_rng(seed)
    return pd.Series(values_fn(times, rng), index=times)


def _temp(offset=0.0, trend_per_year=0.0):
    def make(times, rng):
        seasonal = 10 * np.cos(2 * np.pi * (times.dayofyear - 15) / 365.25)
        diurnal = 5 * np.sin(2 * np.pi * (times.hour - 9) / 24)
        trend = trend_per_year * (times.year - times.year.min())
        return 20 + seasonal + diurnal + trend + offset + rng.normal(0, 2, len(times))
    return make


def test_additive_removes_bias_and_keeps_change():
    obs = _hourly('1985-01-01', '1994-12-31 23:00', _temp(), seed=1)
    hist = _hourly('1985-01-01', '1994-12-31 23:00', _temp(offset=-3.0), seed=2)
    # The model runs 3 degC cold and warms by 2 degC in the future.
    fut = _hourly('2060-01-01', '2069-12-31 23:00', _temp(offset=-1.0), seed=3)
    out = quantile_delta_mapping(obs, hist, fut, kind='add')
    assert out.index.equals(fut.index)
    change = out.mean() - obs.mean()
    assert change == pytest.approx(2.0, abs=0.1)
    # Per month too: the seasonal cycle is the observed one plus the change.
    by_month = (out.groupby(out.index.month).mean()
                - obs.groupby(obs.index.month).mean())
    assert np.allclose(by_month, 2.0, atol=0.25)


def test_identical_model_and_obs_is_a_no_op_in_distribution():
    obs = _hourly('1985-01-01', '1994-12-31 23:00', _temp(), seed=1)
    out = quantile_delta_mapping(obs, obs, obs, kind='add')
    assert np.allclose(np.sort(out.to_numpy()), np.sort(obs.to_numpy()), atol=1e-6)


def _rain(scale, wet_fraction):
    def make(times, rng):
        wet = rng.random(len(times)) < wet_fraction
        return np.where(wet, rng.gamma(0.6, scale, len(times)), 0.0)
    return make


def test_multiplicative_corrects_intensity_and_wet_hour_frequency():
    obs = _hourly('1985-01-01', '2004-12-31 23:00', _rain(0.02, 0.05), seed=4)
    # Drizzly model: too many wet hours, too light.
    hist = _hourly('1985-01-01', '2004-12-31 23:00', _rain(0.01, 0.15), seed=5)
    # Future: the model's rain gets 20% heavier with the same frequency.
    fut = _hourly('2070-01-01', '2089-12-31 23:00', _rain(0.012, 0.15), seed=6)
    out = quantile_delta_mapping(obs, hist, fut, kind='mul', trace=0.0012)
    assert (out >= 0).all()
    wet_obs = (obs >= 0.0012).mean()
    wet_out = (out >= 0.0012).mean()
    assert wet_out == pytest.approx(wet_obs, rel=0.2)
    assert out.mean() / obs.mean() == pytest.approx(1.2, rel=0.15)


def test_bounds_are_enforced():
    obs = _hourly('1985-01-01', '1986-12-31 23:00',
                  lambda t, r: np.clip(r.normal(90, 15, len(t)), 0, 100), seed=7)
    hist = obs - 10
    fut = _hourly('2050-01-01', '2051-12-31 23:00',
                  lambda t, r: np.clip(r.normal(85, 15, len(t)), 0, 100), seed=8)
    out = quantile_delta_mapping(obs, hist, fut, kind='add', lower=0, upper=100)
    assert out.max() <= 100 and out.min() >= 0


def test_moving_windows_cover_every_year_once():
    blocks = list(_windows(2015, 2100))
    covered = [y for b0, b1, _, _ in blocks for y in range(b0, b1 + 1)]
    assert covered == list(range(2015, 2101))
    for b0, b1, w0, w1 in blocks:
        assert w1 - w0 + 1 == 30
        assert w0 <= b0 and b1 <= w1
        assert 2015 <= w0 and w1 <= 2100


def test_bias_correct_only_touches_shared_columns():
    obs = pd.DataFrame({'time': pd.date_range('1985-01-01', periods=2000, freq='h'),
                        'AirTemp': np.linspace(10, 20, 2000)})
    hist = obs.assign(AirTemp=obs['AirTemp'] - 1)
    fut = obs.assign(time=pd.date_range('2050-01-01', periods=2000, freq='h'),
                     Snow=0.5)
    out = bias_correct(obs, hist, fut)
    assert (out['Snow'] == 0.5).all()
    assert out['AirTemp'].mean() == pytest.approx(fut['AirTemp'].mean() + 1, abs=0.05)


def test_soil_offsets_carry_the_observed_relationship():
    times = pd.date_range('1985-01-01', '1986-12-31 23:00', freq='h')
    air = 20 + 5 * np.sin(2 * np.pi * times.hour / 24)
    # Soil warmer than air at night, cooler by day, and warmer in winter.
    offset = -2 * np.sin(2 * np.pi * times.hour / 24) + np.where(times.month == 7, 3, 0)
    observed = pd.DataFrame({'time': times, 'AirTemp': air, 'SoilTemp': air + offset})
    offsets = soil_air_offsets(observed)
    projected = pd.DataFrame({'time': pd.date_range('2080-07-01', periods=48, freq='h'),
                              'AirTemp': 30.0})
    out = apply_soil_offsets(projected, offsets)
    expected = 30 - 2 * np.sin(2 * np.pi * (np.arange(48) % 24) / 24) + 3
    assert np.allclose(out['SoilTemp'], expected, atol=1e-9)


def test_model_drying_in_frequency_carries_through():
    obs = _hourly('1985-01-01', '2004-12-31 23:00', _rain(0.02, 0.05), seed=4)
    hist = _hourly('1985-01-01', '2004-12-31 23:00', _rain(0.01, 0.15), seed=5)
    # Future: a third fewer wet hours, same intensities.
    fut = _hourly('2070-01-01', '2089-12-31 23:00', _rain(0.01, 0.10), seed=6)
    out = quantile_delta_mapping(obs, hist, fut, kind='mul', trace=0.0012)
    wet_ratio = (out >= 0.0012).mean() / (obs >= 0.0012).mean()
    model_ratio = (fut >= 0.0012).mean() / (hist >= 0.0012).mean()
    assert wet_ratio == pytest.approx(model_ratio, rel=0.1)
    # A dry model hour is never made wet.
    assert (out[fut < 0.0012] == 0).all()


def _sun(scale=1.0, peak=12.0):
    def make(times, rng):
        sun = np.clip(np.cos(np.pi * (times.hour + 0.5 - peak) / 12), 0, None)
        cloud = rng.uniform(0.6, 1.0, len(times))
        return 1000 * scale * sun * cloud
    return make


def test_shortwave_by_hour_keeps_daylight_and_the_model_change():
    obs = _hourly('1985-01-01', '1994-12-31 23:00', _sun(), seed=1)
    # The model is 10% too bright and gets 3% brighter.
    hist = _hourly('1985-01-01', '1994-12-31 23:00', _sun(1.10), seed=2)
    fut = _hourly('2060-01-01', '2069-12-31 23:00', _sun(1.10 * 1.03), seed=3)
    out = quantile_delta_mapping(obs, hist, fut, kind='add', lower=0.0,
                                 by_hour=True)
    assert out.mean() - obs.mean() == pytest.approx(
        fut.mean() - hist.mean(), abs=1.0)
    # Night stays dark and the diurnal cycle keeps its timing.
    night = out.index.hour.isin([0, 1, 2, 3, 4, 20, 21, 22, 23])
    assert (out[night] == 0).all()
    by_hour = out.groupby(out.index.hour).mean()
    assert by_hour.idxmax() in (11, 12)


def test_bias_correct_maps_shortwave_per_hour():
    obs = _hourly('1985-01-01', '1986-12-31 23:00', _sun(), seed=1)
    # Same totals, but the model's sun comes up an hour late.
    hist = _hourly('1985-01-01', '1986-12-31 23:00', _sun(peak=13.0), seed=2)
    frame = lambda s: pd.DataFrame({'time': s.index, 'ShortWave': s.to_numpy()})
    out = bias_correct(frame(obs), frame(hist), frame(hist))
    shape_out = out.groupby(pd.DatetimeIndex(out['time']).hour)['ShortWave'].mean()
    shape_obs = obs.groupby(obs.index.hour).mean()
    assert np.allclose(shape_out, shape_obs, atol=25)


def test_shortwave_stays_physical_when_the_model_clears_up():
    # Observed skies are mostly clear; the model is often overcast and its
    # future much less so -- a large ratio in the cloudy tail.
    def sky(low, high):
        def make(times, rng):
            sun = np.clip(np.cos(np.pi * (times.hour + 0.5 - 12) / 12), 0, None)
            return 1000 * sun * rng.uniform(low, high, len(times))
        return make
    obs = _hourly('1985-01-01', '1994-12-31 23:00', sky(0.85, 1.0), seed=1)
    hist = _hourly('1985-01-01', '1994-12-31 23:00', sky(0.1, 1.0), seed=2)
    fut = _hourly('2060-01-01', '2069-12-31 23:00', sky(0.4, 1.0), seed=3)
    out = bias_correct(pd.DataFrame({'time': obs.index, 'ShortWave': obs}),
                       pd.DataFrame({'time': hist.index, 'ShortWave': hist}),
                       pd.DataFrame({'time': fut.index, 'ShortWave': fut}))
    assert out['ShortWave'].max() <= 1.05 * obs.max()
