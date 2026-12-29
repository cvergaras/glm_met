import numpy as np
import pandas as pd
import pytest
import responses

from glm_met.climate.deltas import (ARCHIVE_DAILY_URL,
                                    MULTIPLICATIVE_EPOCH_BAND,
                                    PROJECTION_END_YEAR, ChangeFactors,
                                    observed_epoch_offsets, target_centre_year)


def constant_factors(**values):
    return ChangeFactors(pd.DataFrame({k: [v] * 12 for k, v in values.items()},
                                      index=range(1, 13)))


def test_neutral_factors_change_nothing():
    df = pd.DataFrame({'time': pd.date_range('2030-01-01', periods=48, freq='h'),
                       'AirTemp': 20.0, 'Rain': 0.003, 'WindSpeed': 4.0})
    out = ChangeFactors.neutral().apply(df)
    pd.testing.assert_frame_equal(out[df.columns], df)


def test_missing_month_is_rejected():
    table = pd.DataFrame({'AirTemp': [1.0] * 11}, index=range(1, 12))
    with pytest.raises(ValueError, match='missing for months'):
        ChangeFactors(table)


def test_rereferencing_subtracts_realised_warming():
    # The published factor is the change from 1985-2014. Applying it unchanged
    # to a recent year double-counts the warming already realised since then.
    published = constant_factors(AirTemp=2.0, Rain=0.90, WindSpeed=1.05)
    epoch = constant_factors(AirTemp=0.6, Rain=0.95, WindSpeed=1.01)
    applied = published.rereference(epoch)

    assert applied.table['AirTemp'].mean() == pytest.approx(1.4)
    assert applied.table['Rain'].mean() == pytest.approx(0.90 / 0.95)
    assert applied.table['WindSpeed'].mean() == pytest.approx(1.05 / 1.01)
    assert applied.meta['rereferenced'] is True


def test_rereferencing_round_trips_to_the_same_absolute_climate():
    # Applying published factors to a reference-period series, and
    # re-referenced factors to a present-day series, must land on the same
    # absolute values. This is the invariant the correction exists to preserve.
    published = constant_factors(AirTemp=2.0, Rain=0.90)
    epoch = constant_factors(AirTemp=0.6, Rain=0.95)
    times = pd.date_range('2025-07-01', periods=24 * 60, freq='h')

    reference_era = pd.DataFrame({'time': times, 'AirTemp': 15.0, 'Rain': 0.002})
    present_day = pd.DataFrame({'time': times, 'AirTemp': 15.6,
                                'Rain': 0.002 * 0.95})

    from_reference = published.apply(reference_era)
    from_present = published.rereference(epoch).apply(present_day)
    assert (from_present['AirTemp'].mean()
            == pytest.approx(from_reference['AirTemp'].mean()))
    assert from_present['Rain'].mean() == pytest.approx(from_reference['Rain'].mean())


def test_seasonal_structure_is_preserved():
    monthly = [1.0, 1.2, 1.5, 1.8, 2.1, 2.4, 2.5, 2.3, 2.0, 1.7, 1.4, 1.1]
    factors = ChangeFactors(pd.DataFrame({'AirTemp': monthly}, index=range(1, 13)))
    df = pd.DataFrame({'time': pd.date_range('2030-01-01', '2030-12-31', freq='D'),
                       'AirTemp': 0.0})
    out = factors.apply(df)
    got = out.groupby(pd.DatetimeIndex(out['time']).month)['AirTemp'].mean()
    np.testing.assert_allclose(got.to_numpy(), monthly)


def test_blend_interpolates_between_windows():
    a = constant_factors(AirTemp=0.0, Rain=1.0)
    b = constant_factors(AirTemp=2.0, Rain=0.8)
    half = a.blend(b, 0.5)
    assert half.table['AirTemp'].mean() == pytest.approx(1.0)
    assert half.table['Rain'].mean() == pytest.approx(0.9)
    assert a.blend(b, 0.0).table['AirTemp'].mean() == pytest.approx(0.0)
    assert a.blend(b, 1.0).table['AirTemp'].mean() == pytest.approx(2.0)


def test_target_centre_year_tracks_scenario():
    # A warming level arrives sooner under a higher-emissions pathway.
    assert (target_centre_year('ssp370', warming_level=2.0)
            < target_centre_year('ssp245', warming_level=2.0))
    assert target_centre_year('ssp245', period=2085) == 2084


def test_unreachable_warming_level_is_refused():
    # SSP1-2.6 does not reach 3 degC, so asking for it must fail rather than
    # silently fall back to something else.
    with pytest.raises(SystemExit, match='does not reach'):
        target_centre_year('ssp126', warming_level=3.0)


def test_projection_end_year_is_2100():
    assert PROJECTION_END_YEAR == 2100


def _climatology_payload(start_year, end_year, warming_per_decade=1.0,
                         rain_noise=None):
    """A synthetic Open-Meteo daily archive response with a known trend."""
    times = pd.date_range(f'{start_year}-01-01', f'{end_year}-12-31', freq='D')
    years = times.year.to_numpy(dtype=float)
    doy = times.dayofyear.to_numpy()
    seasonal = 10 * np.sin(2 * np.pi * (doy - 200) / 365)
    temps = 15 + seasonal + warming_per_decade * (years - start_year) / 10.0
    rng = np.random.default_rng(7)
    rain = np.full(len(times), 2.0)
    if rain_noise:
        # decade-scale swings with no underlying trend
        rain = rain * (1 + rain_noise * np.sin(2 * np.pi * (years - start_year) / 11.0))
    return {'daily': {
        'time': [t.strftime('%Y-%m-%d') for t in times],
        'temperature_2m_mean': temps.tolist(),
        'precipitation_sum': rain.tolist(),
        'shortwave_radiation_sum': (20 + 0 * years).tolist(),
        'wind_speed_10m_mean': (14.4 + 0 * years).tolist(),
        'relative_humidity_2m_mean': (60 + 0 * years).tolist(),
    }}


@responses.activate
def test_epoch_offset_recovers_a_known_trend():
    # A synthetic record warming 1 degC per decade, evaluated 25.5 years after
    # the reference centre (1999.5), must give +2.55 degC.
    responses.get(ARCHIVE_DAILY_URL, json=_climatology_payload(1985, 2025, 1.0))
    epoch = observed_epoch_offsets(-32.0, 117.0, 2025, cache=False)
    assert epoch.table['AirTemp'].mean() == pytest.approx(2.55, abs=0.05)
    # variables with no trend must come back as no change
    assert epoch.table['ShortWave'].mean() == pytest.approx(1.0, abs=1e-6)
    assert epoch.table['WindSpeed'].mean() == pytest.approx(1.0, abs=1e-6)


@responses.activate
def test_epoch_offset_ignores_decadal_noise_without_a_trend():
    # Rainfall swinging +/-40% on a decadal cycle but with no trend must not be
    # read as a change. Differencing two period means would report a large one.
    responses.get(ARCHIVE_DAILY_URL,
                  json=_climatology_payload(1985, 2025, 0.0, rain_noise=0.4))
    epoch = observed_epoch_offsets(-32.0, 117.0, 2025, cache=False)
    assert epoch.table['Rain'].mean() == pytest.approx(1.0, abs=0.15)


@responses.activate
def test_noisy_multiplicative_trends_are_clamped(capsys):
    responses.get(ARCHIVE_DAILY_URL,
                  json=_climatology_payload(1985, 2025, 0.0, rain_noise=0.9))
    epoch = observed_epoch_offsets(-32.0, 117.0, 2025, cache=False)
    low, high = MULTIPLICATIVE_EPOCH_BAND
    assert epoch.table['Rain'].between(low, high).all()


@responses.activate
def test_rereferencing_a_real_trend_reduces_the_applied_warming():
    responses.get(ARCHIVE_DAILY_URL, json=_climatology_payload(1985, 2025, 1.0))
    epoch = observed_epoch_offsets(-32.0, 117.0, 2025, cache=False)
    published = constant_factors(AirTemp=3.0)
    applied = published.rereference(epoch)
    # 3.0 published minus the 2.55 already realised
    assert applied.table['AirTemp'].mean() == pytest.approx(0.45, abs=0.05)
    assert applied.table['AirTemp'].mean() < published.table['AirTemp'].mean()
