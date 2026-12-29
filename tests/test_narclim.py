import os
import shutil

import numpy as np
import pandas as pd
import pytest
import responses

import glm_met.sources.narclim as narclim
from glm_met.cli import build_parser

POINT_ASCII = """Dataset {
    Grid {
     ARRAY:
        Float32 rsds[time = 3][rlat = 1][rlon = 1];
    } rsds;
} rsds_x.nc;
---------------------------------------------
rsds.rsds[3][1][1]
[0][0], 512.5
[1][0], 1.0E20
[2][0], 902.6

rsds.time[3]
36556.020833333336, 36556.0625, 36556.104166666664

rsds.rlat[1]
7.39
"""

GRID_ASCII = """Dataset {
} x;
---------------------------------------------
lat.lat[2][3]
[0], -20.0, -20.0, -20.0
[1], -21.0, -21.0, -21.0

lat.rlat[2]
1.0, 2.0

lon.lon[2][3]
[0], 119.0, 119.5, 120.0
[1], 119.0, 119.5, 120.0
"""


@pytest.fixture
def cache_dir(tmp_path, monkeypatch):
    path = tmp_path / 'narclim-cache'
    monkeypatch.setattr(narclim, 'CACHE_DIR', str(path))
    narclim._local.session = None
    narclim._grids.clear()
    yield str(path)
    shutil.rmtree(str(path), ignore_errors=True)


def test_parse_point_ascii_reads_values_times_and_fill():
    values, times = narclim.parse_point_ascii(POINT_ASCII, 'rsds')
    assert values[0] == pytest.approx(512.5)
    assert np.isnan(values[1])
    assert len(times) == 3
    # HH:30 stamps mark an interval mean.
    assert narclim._stamp_offset_hours(times, 'end') == 1
    assert narclim._stamp_offset_hours(times, 'start') == 0
    assert narclim._stamp_offset_hours(np.array([36556.0]), 'end') == 0


def test_parse_grid_ascii():
    lat = narclim.parse_grid_ascii(GRID_ASCII, 'lat')
    lon = narclim.parse_grid_ascii(GRID_ASCII, 'lon')
    assert lat.shape == lon.shape == (2, 3)
    j, i, distance = narclim.nearest_cell(-20.9, 119.45, lat, lon)
    assert (j, i) == (1, 1)
    assert distance < 15


def test_nearest_cell_handles_the_dateline():
    lat = np.array([[0.0, 0.0]])
    lon = np.array([[179.9, -179.9]])
    j, i, distance = narclim.nearest_cell(0.0, -179.95, lat, lon)
    assert i == 1 and distance < 10


@pytest.mark.parametrize('model_days', [360, 365, 366])
def test_model_calendars_stretch_whole_days(model_days):
    # A diurnal signal: value = hour of day. Whatever the calendar, every
    # output hour must still carry its own hour of day.
    values = np.tile(np.arange(24, dtype=float), model_days)
    hours, mapped = narclim.to_real_calendar(values, 2024)
    assert len(hours) == len(mapped) == 366 * 24
    assert np.array_equal(mapped, np.tile(np.arange(24, dtype=float), 366))


def test_assemble_converts_units_and_stamps(monkeypatch):
    n = 365 * 24
    results = {}
    t_point = 36524.0 + np.arange(n) / 24.0
    t_mean = t_point + 1 / 48.0
    for var in narclim.HOURLY_VARS:
        values = np.full(n, 300.0 if var == 'tas' else 1e-4 if var == 'pr' else 5.0)
        times = t_mean if var in ('rsds', 'rlds') else t_point
        results[('G', 'R', 'ssp245', '1hr', var, 2050)] = (values, times)
    df = narclim.assemble_hourly(results, 'G', 'R', 'ssp245', [2050], 'end')
    assert df['AirTemp'].dropna().iloc[0] == pytest.approx(26.85)
    assert df['Rain'].dropna().iloc[0] == pytest.approx(1e-4 * 86.4)
    # Mean fluxes move to the end of their hour, so 00:00 has none yet.
    first = df.iloc[0]
    assert first['time'] == pd.Timestamp('2050-01-01 00:00')
    assert np.isnan(first['ShortWave'])
    assert df.loc[df['time'] == pd.Timestamp('2050-01-01 01:00'), 'ShortWave'].iloc[0] == 5.0


def test_parse_member():
    assert narclim.parse_member('access-esm1-5/r3') == ('ACCESS-ESM1-5',
                                                        'NARCliM2-0-WRF412R3')
    assert narclim.parse_member('UKESM1-0-LL/NARCliM2-0-WRF412R5')[1].endswith('R5')
    with pytest.raises(SystemExit):
        narclim.parse_member('ACCESS-ESM1-5')
    with pytest.raises(SystemExit):
        narclim.parse_member('NOPE/R3')


@responses.activate
def test_point_year_is_cached_and_missing_files_remembered(cache_dir):
    cell = narclim.GridCell('AUS-18', 172, 98, -20.36, 119.45, 7.7)
    url = narclim.file_url('AUS-18', 'ACCESS-ESM1-5', narclim.RCMS[0],
                           'ssp245', 'mon', 'rsds', 2050)
    responses.add(responses.GET, url + '.ascii', body=POINT_ASCII)
    first = narclim.fetch_point_year(cell, 'ACCESS-ESM1-5', narclim.RCMS[0],
                                     'ssp245', 'mon', 'rsds', 2050)
    second = narclim.fetch_point_year(cell, 'ACCESS-ESM1-5', narclim.RCMS[0],
                                      'ssp245', 'mon', 'rsds', 2050)
    assert len(responses.calls) == 1
    assert np.array_equal(first[0], second[0], equal_nan=True)
    # The request asks for the cell by index, not by coordinate.
    assert '%5B172%5D%5B98%5D' in responses.calls[0].request.url

    missing = narclim.file_url('AUS-18', 'ACCESS-ESM1-5', narclim.RCMS[0],
                               'ssp245', 'mon', 'rsds', 2101)
    responses.add(responses.GET, missing + '.ascii', status=404)
    for _ in range(2):
        assert narclim.fetch_point_year(cell, 'ACCESS-ESM1-5', narclim.RCMS[0],
                                        'ssp245', 'mon', 'rsds', 2101) is None
    assert len(responses.calls) == 2


def test_locate_prefers_the_4km_grid_and_falls_back(cache_dir, monkeypatch):
    def grid(lat0, lon0, step, n=40):
        lat = lat0 - step * np.arange(n)[:, None] + 0 * np.arange(n)[None, :]
        lon = lon0 + step * np.arange(n)[None, :] + 0 * np.arange(n)[:, None]
        return lat, lon
    grids = {'NARCliM2-0-SEAus-04': grid(-30.0, 145.0, 0.04),
             'AUS-18': grid(-10.0, 110.0, 0.5)}
    monkeypatch.setattr(narclim, 'load_grid', lambda d: grids[d])
    inside = narclim.locate(-30.8, 145.8)
    assert inside.domain == 'NARCliM2-0-SEAus-04'
    outside = narclim.locate(-20.0, 120.0)
    assert outside.domain == 'AUS-18'
    with pytest.raises(SystemExit):
        narclim.locate(10.0, 10.0)


def test_cli_accepts_narclim_options():
    args = build_parser().parse_args(
        ['fetch', 'x.nml', '--projection-method', 'narclim',
         '--narclim-domain', 'AUS-18', '--climate-model', 'ACCESS-ESM1-5/R3'])
    assert args.projection_method == 'narclim'
    assert args.narclim_domain == 'AUS-18'
    assert build_parser().parse_args(['fetch', 'x.nml']).projection_method == 'delta'


def test_radiation_is_recentred_onto_hour_means():
    # A shortwave peak centred on 04:00, published with HH:30 stamps.
    n = 365 * 24
    hours = np.arange(n) % 24
    profile = np.clip(np.cos(np.pi * (hours - 4) / 12), 0, None) * 1000
    times = 36524.0 + np.arange(n) / 24.0 + 1 / 48.0
    results = {('G', 'R', 'ssp245', '1hr', 'rsds', 2050): (profile, times)}
    df = narclim.assemble_hourly(results, 'G', 'R', 'ssp245', [2050], 'start')
    day = df['ShortWave'].to_numpy()[:24]
    # The hours either side of 04:00 now hold equal means.
    assert day[3] == pytest.approx(day[4])
    assert day[3] > day[2] and day[4] > day[5]


def test_recentring_leaves_rain_alone():
    n = 365 * 24
    values = np.where(np.arange(n) % 24 == 5, 1e-4, 0.0)
    times = 36524.0 + np.arange(n) / 24.0 + 1 / 48.0
    results = {('G', 'R', 'ssp245', '1hr', 'pr', 2050): (values, times)}
    df = narclim.assemble_hourly(results, 'G', 'R', 'ssp245', [2050], 'start')
    assert df['Rain'].to_numpy()[5] == pytest.approx(1e-4 * 86.4)
    assert df['Rain'].to_numpy()[4] == 0.0
