from datetime import date

import numpy as np
import pandas as pd
import pytest

from glm_met.climate.futures import select_factors
from glm_met.core import finalize
from glm_met.sources.base import MetSource
from glm_met.sources.projection import ProjectionSource

OBS_END = date(2026, 6, 30)


class StubSource(MetSource):
    """A deterministic stand-in for a reanalysis, so tests never touch the network."""

    name = 'stub'
    timestep = 'hourly'

    def available_until(self):
        return OBS_END

    def fetch(self, lat, lon, start, end, tz_offset):
        end_ts = min(pd.Timestamp(end), pd.Timestamp(OBS_END))
        times = pd.date_range(pd.Timestamp(start),
                              end_ts + pd.Timedelta(hours=23), freq='h')
        doy = times.dayofyear.to_numpy()
        rng = np.random.default_rng(42)
        return pd.DataFrame({
            'time': times,
            'AirTemp': (15 + 10 * np.sin(2 * np.pi * (doy - 200) / 365)
                        + 3 * np.sin(2 * np.pi * times.hour / 24)
                        + rng.normal(0, 0.4, len(times))),
            'ShortWave': np.maximum(0, 800 * np.sin(np.pi * (times.hour - 6) / 12)),
            'LongWave': 320.0,
            'RelHum': 60.0,
            'WindSpeed': 3.0,
            'Rain': rng.gamma(0.2, 0.004, len(times)),
            'Snow': 0.0,
            'SoilTemp': 16.0,
        })


def build(case='dry', **kwargs):
    member, ensemble = select_factors('ssp245', case=case, warming_level=2.0,
                                      region='southern')
    kwargs.setdefault('rereference', False)
    return ProjectionSource(StubSource(), member, ensemble, **kwargs)


def test_historical_period_is_passed_straight_through():
    source = build()
    out = source.fetch(-32.0, 117.0, '2024-01-01', '2025-12-31', 8)
    direct = StubSource().fetch(-32.0, 117.0, '2024-01-01', '2025-12-31', 8)
    pd.testing.assert_frame_equal(out, direct)


def test_spliced_series_is_continuous_and_complete():
    out = build().fetch(-32.0, 117.0, '2024-01-01', '2050-12-31', 8)
    times = pd.DatetimeIndex(out['time'])
    assert not out.isna().any().any()
    assert times.is_monotonic_increasing and not times.duplicated().any()
    assert len(times) == len(pd.date_range(times[0], times[-1], freq='h'))
    assert times[0] == pd.Timestamp('2024-01-01')
    assert times[-1] == pd.Timestamp('2050-12-31 23:00')


def test_observations_are_untouched_before_the_splice():
    out = build().fetch(-32.0, 117.0, '2024-01-01', '2050-12-31', 8)
    observed = StubSource().fetch(-32.0, 117.0, '2024-01-01', '2026-06-30', 8)
    kept = out[pd.DatetimeIndex(out['time']) <= observed['time'].iloc[-1]]
    pd.testing.assert_frame_equal(kept.reset_index(drop=True),
                                  observed.reset_index(drop=True))


def test_warming_ramps_in_rather_than_stepping():
    out = build(window_mode='interpolate').fetch(-32.0, 117.0, '2024-01-01',
                                                 '2050-12-31', 8)
    annual = out.assign(year=pd.DatetimeIndex(out['time']).year) \
                .groupby('year')['AirTemp'].mean()
    # monotonic warming from the splice to the target window centre (2046)
    ramp = annual.loc[2027:2046]
    assert (ramp.diff().dropna() > 0).all()
    # the first projected year must not jump; the full change arrives later
    assert annual.loc[2027] - annual.loc[2025] < 0.2
    assert annual.loc[2046] - annual.loc[2025] > 1.0
    # and it is held constant after the target window
    assert annual.loc[2050] == pytest.approx(annual.loc[2046], abs=0.05)


def test_step_mode_applies_the_full_change_immediately():
    out = build(window_mode='step').fetch(-32.0, 117.0, '2024-01-01',
                                          '2035-12-31', 8)
    annual = out.assign(year=pd.DatetimeIndex(out['time']).year) \
                .groupby('year')['AirTemp'].mean()
    assert annual.loc[2027] - annual.loc[2025] > 1.0


def test_dry_case_reduces_rainfall_relative_to_wet():
    dry = build('dry').fetch(-32.0, 117.0, '2030-01-01', '2050-12-31', 8)
    wet = build('wet').fetch(-32.0, 117.0, '2030-01-01', '2050-12-31', 8)
    assert dry['Rain'].sum() < wet['Rain'].sum()
    assert dry['ShortWave'].mean() > wet['ShortWave'].mean()


def test_repeat_year_can_be_pinned():
    out = build(repeat_year=2024).fetch(-32.0, 117.0, '2024-01-01', '2032-12-31', 8)
    assert not out.isna().any().any()
    assert len(out) == len(pd.date_range(out['time'].iloc[0],
                                         out['time'].iloc[-1], freq='h'))


def test_past_2100_is_refused_by_default():
    with pytest.raises(SystemExit, match='beyond 2100'):
        build().fetch(-32.0, 117.0, '2024-01-01', '2150-12-31', 8)


def test_past_2100_allowed_explicitly_and_holds_climate_constant(capsys):
    out = build(allow_extrapolation=True).fetch(-32.0, 117.0, '2095-01-01',
                                                '2115-12-31', 8)
    assert 'sensitivity run' in capsys.readouterr().out
    annual = out.assign(year=pd.DatetimeIndex(out['time']).year) \
                .groupby('year')['AirTemp'].mean()
    assert annual.loc[2115] == pytest.approx(annual.loc[2101], abs=0.05)
    assert not out.isna().any().any()


def test_output_survives_finalize_and_stays_physical():
    out = build().fetch(-32.0, 117.0, '2024-01-01', '2060-12-31', 8)
    final = finalize(out)
    assert final['RelHum'].between(0, 100).all()
    assert (final['ShortWave'] >= 0).all()
    assert (final['Rain'] >= 0).all()
    assert final['AirTemp'].between(-40, 60).all()
    assert not final.isna().any().any()


def test_northern_site_uses_the_monsoonal_water_year():
    out = build().fetch(-12.5, 131.0, '2024-01-01', '2040-12-31', 8)
    assert not out.isna().any().any()
    times = pd.DatetimeIndex(out['time'])
    assert len(times) == len(pd.date_range(times[0], times[-1], freq='h'))


def test_longwave_follows_the_warming():
    # Incoming longwave goes as the fourth power of air temperature. Leaving it
    # at its observed value while the air warms drops of order 11 W/m2 from the
    # lake surface energy balance, biasing simulated temperature cold.
    out = build().fetch(-32.0, 117.0, '2024-01-01', '2070-12-31', 8)
    annual = out.assign(year=pd.DatetimeIndex(out['time']).year) \
                .groupby('year')[['AirTemp', 'LongWave']].mean()
    warming = annual.loc[2070, 'AirTemp'] - annual.loc[2025, 'AirTemp']
    assert warming > 1.0

    base_k = annual.loc[2025, 'AirTemp'] + 273.15
    expected = annual.loc[2025, 'LongWave'] * (((base_k + warming) / base_k) ** 4 - 1)
    got = annual.loc[2070, 'LongWave'] - annual.loc[2025, 'LongWave']
    assert got == pytest.approx(expected, rel=0.05)
    assert got > 5.0


def test_soil_temperature_follows_the_warming():
    out = build().fetch(-32.0, 117.0, '2024-01-01', '2070-12-31', 8)
    annual = out.assign(year=pd.DatetimeIndex(out['time']).year) \
                .groupby('year')[['AirTemp', 'SoilTemp']].mean()
    air = annual.loc[2070, 'AirTemp'] - annual.loc[2025, 'AirTemp']
    soil = annual.loc[2070, 'SoilTemp'] - annual.loc[2025, 'SoilTemp']
    assert soil == pytest.approx(air, abs=0.05)


def test_derived_responses_do_not_touch_the_observed_period():
    out = build().fetch(-32.0, 117.0, '2024-01-01', '2070-12-31', 8)
    observed = StubSource().fetch(-32.0, 117.0, '2024-01-01', '2026-06-30', 8)
    kept = out[pd.DatetimeIndex(out['time']) <= observed['time'].iloc[-1]]
    np.testing.assert_allclose(kept['LongWave'].to_numpy(),
                               observed['LongWave'].to_numpy())
    np.testing.assert_allclose(kept['SoilTemp'].to_numpy(),
                               observed['SoilTemp'].to_numpy())
