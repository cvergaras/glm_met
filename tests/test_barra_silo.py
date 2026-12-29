import numpy as np
import pandas as pd
import pytest

import glm_met.sources.barra_silo as barra_silo
import glm_met.sources.narclim as narclim
from glm_met.cli import build_parser, main
from glm_met.precip import MM_PER_HOUR, gauge_day, snow_mm_per_year, split_phase
from glm_met.sources import get_source


def hourly(start, end, temp=10.0, seed=0):
    times = pd.date_range(start, pd.Timestamp(end) + pd.Timedelta(hours=23), freq='h')
    rng = np.random.default_rng(seed)
    n = len(times)
    hour = np.asarray(times.hour)
    season = np.cos(2 * np.pi * (np.asarray(times.dayofyear) - 20) / 365.25)
    return pd.DataFrame({
        'time': times,
        'AirTemp': temp + 6 * season + rng.normal(0, 2, n),
        'ShortWave': np.clip(np.sin((hour - 6) / 12 * np.pi), 0, None) * 600,
        'LongWave': 320.0 + rng.normal(0, 10, n), 'RelHum': 80 + rng.normal(0, 5, n),
        'WindSpeed': 3 + rng.random(n),
        'Rain': np.where(rng.random(n) < 0.15, rng.exponential(0.03, n), 0.0),
        'Snow': 0.0, 'SoilTemp': temp})


@pytest.fixture
def fake_inputs(monkeypatch):
    monkeypatch.setattr(barra_silo, 'print_nearest_stations', lambda *a: None)
    monkeypatch.setattr(barra_silo.BarraSource, 'fetch',
                        lambda self, lat, lon, start, end, tz: hourly(start, end))

    def silo(lat, lon, start, end, email):
        days = pd.date_range(start, end)
        rain = np.where(days.day % 3 == 0, 0.0, 0.004)
        return pd.DataFrame({'rain_m': rain, 'temp_mean': 10.0, 'rad_wm2': 190.0,
                             'vp_hpa': 10.0}, index=days)
    monkeypatch.setattr(barra_silo, '_fetch_silo_daily', silo)


def test_source_matches_silo_and_keeps_the_requested_period(fake_inputs):
    src = get_source('barra-silo', email='someone@example.com')
    df = src.fetch(-42.0, 146.0, '2020-06-01', '2020-06-20', 10)
    assert df['time'].iloc[0] == pd.Timestamp('2020-06-01 00:00')
    assert df['time'].iloc[-1] == pd.Timestamp('2020-06-20 23:00')
    label, _ = gauge_day(df['time'], src.flux_stamp)
    mm = ((df['Rain'] + df['Snow']) * MM_PER_HOUR).groupby(label).sum()
    for day in pd.date_range('2020-06-02', '2020-06-20'):
        assert mm[day] == pytest.approx(0.0 if day.day % 3 == 0 else 4.0)
    assert src.processing['summary']['days_without_daily_value'] <= 1


def test_cli_needs_an_email(nml_path, monkeypatch):
    monkeypatch.delenv('GLM_MET_SILO_EMAIL', raising=False)
    assert build_parser().parse_args(
        ['fetch', 'x.nml', '--source', 'barra-silo']).source == 'barra-silo'
    with pytest.raises(SystemExit, match='email'):
        main([nml_path, '--source', 'barra-silo'])


def test_narclim_corrects_total_precipitation_and_splits_snow(monkeypatch):
    class Base:
        timestep, flux_stamp = 'hourly', 'start'

        def available_until(self):
            return pd.Timestamp('2016-06-30').date()

        def fetch(self, lat, lon, start, end, tz):
            return split_phase(hourly(start, end, temp=4.0, seed=3), 0.7)

    def model(results, gcm, rcm, experiment, years, stamp):
        warm = 0.0 if experiment == 'historical' else 2.0
        df = hourly(f'{years[0]}-01-01', f'{years[-1]}-12-31', 4.5 + warm, seed=7)
        df['Rain'] *= 1.3
        return df.drop(columns=['Snow', 'SoilTemp'])

    monkeypatch.setattr(narclim, 'locate', lambda *a: narclim.GridCell(
        'AUS-18', 1, 1, -42.0, 146.0, 1.0))
    monkeypatch.setattr(narclim, '_run_tasks', lambda *a, **k: {})
    monkeypatch.setattr(narclim, 'assemble_hourly', model)
    src = narclim.NarclimProjectionSource(
        Base(), 'NorESM2-MM', narclim.RCMS[0], 'ssp245', reference=(2005, 2014),
        diagnostic_window=(2017, 2024))
    df = src.fetch(-42.0, 146.0, '2015-01-01', '2024-12-31', 10)
    snow = src.provenance['snow']
    assert snow['wet_bulb_threshold_degC'] == pytest.approx(0.7, abs=0.05)
    # The 30% wet bias is removed from the total, so past snow agrees ...
    assert snow['model_reference_mm_we_per_yr'] == pytest.approx(
        snow['observed_mm_we_per_yr'], rel=0.15)
    # ... and warming takes some of it away without zeroing it.
    future = df[df['time'] >= '2017-01-01']
    assert 0 < snow_mm_per_year(future) < snow['observed_mm_we_per_yr']
