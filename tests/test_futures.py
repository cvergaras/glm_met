import numpy as np
import pandas as pd
import pytest

from glm_met.climate.deltas import VARIABLE_MODES
from glm_met.climate.futures import (ClimateFutures, EnsembleMember,
                                     region_for, select_factors)
from glm_met.climate.deltas import ChangeFactors


def member(name, dt, rain_pct, sw=1.0):
    table = pd.DataFrame({'AirTemp': [dt] * 12,
                          'Rain': [1 + rain_pct / 100.0] * 12,
                          'ShortWave': [sw] * 12}, index=range(1, 13))
    return EnsembleMember(name, ChangeFactors(table, meta={'model': name}))


def test_region_split_follows_latitude():
    assert region_for(-32.0) == 'southern'
    assert region_for(-18.0) == 'northern'


def test_non_australian_site_is_refused():
    # The factors come from Australian downscaled projections, so applying them
    # to, say, a Wisconsin lake would be meaningless rather than approximate.
    with pytest.raises(SystemExit, match='Australia only'):
        region_for(46.0, -89.7)
    # latitude alone cannot tell, so the guard only fires when longitude is known
    assert region_for(-32.0, 117.0) == 'southern'


def test_classification_into_the_matrix():
    assert member('a', 2.0, -20).cell == ('Hotter', 'Much Drier')
    assert member('b', 1.0, 0).cell == ('Warmer', 'Little Change')
    assert member('c', 3.5, 20).cell == ('Much Hotter', 'Much Wetter')


def test_median_picks_the_most_populated_cell():
    members = [member('m1', 2.0, -8), member('m2', 2.0, -9),
               member('m3', 2.0, -10), member('outlier', 2.0, 30)]
    chosen = ClimateFutures(members).select('median')
    assert chosen.model != 'outlier'
    assert chosen.cell == ('Hotter', 'Drier')


def test_median_tie_break_prefers_the_central_cell():
    # One model per cell: consensus cannot decide, so the tie must fall to the
    # future nearest the ensemble centre rather than to whichever label sorts
    # last alphabetically.
    members = [member('dry', 2.0, -20), member('mid', 2.0, 0),
               member('wet', 2.0, 20)]
    assert ClimateFutures(members).select('median').model == 'mid'


def test_dry_and_wet_are_opposite_and_distinct():
    members = [member('dry', 2.8, -22), member('mid', 2.0, -3),
               member('wet', 1.4, 15)]
    futures = ClimateFutures(members)
    dry = futures.select('dry')
    wet = futures.select('wet')
    assert dry.model != wet.model
    assert dry.rain_pct < wet.rain_pct
    assert dry.delta_temp > wet.delta_temp


def test_a_case_comes_from_a_single_model():
    # Internal consistency: every variable must come from the same member. A
    # blended case could pair one model's rainfall with another's radiation,
    # which no model produced and which may be physically impossible.
    for case in ('dry', 'median', 'wet'):
        chosen, ensemble = select_factors('ssp245', case=case, warming_level=2.0,
                                          region='southern')
        assert chosen.model in [m.model for m in ensemble.members]
        source = [m for m in ensemble.members if m.model == chosen.model][0]
        pd.testing.assert_frame_equal(chosen.factors.table, source.factors.table)


def test_bundled_cases_resolve_distinctly_in_both_regions():
    for region in ('southern', 'northern'):
        picked = {case: select_factors('ssp370', case=case, warming_level=3.0,
                                       region=region)[0].model
                  for case in ('dry', 'median', 'wet')}
        assert len(set(picked.values())) == 3, picked


def test_dry_case_is_drier_and_sunnier_together():
    # Radiation and rainfall must move together: a drier future is a sunnier
    # one. If these were drawn from different members the link would break.
    dry, _ = select_factors('ssp370', case='dry', warming_level=3.0,
                            region='southern')
    wet, _ = select_factors('ssp370', case='wet', warming_level=3.0,
                            region='southern')
    assert dry.factors.table['Rain'].mean() < wet.factors.table['Rain'].mean()
    assert dry.factors.table['ShortWave'].mean() > wet.factors.table['ShortWave'].mean()


def test_explicit_model_overrides_the_case():
    chosen, _ = select_factors('ssp245', case='wet', warming_level=2.0,
                               region='southern', model='indicative-dry')
    assert chosen.model == 'indicative-dry'


def test_unknown_model_is_refused():
    with pytest.raises(SystemExit, match='not in the ensemble'):
        select_factors('ssp245', warming_level=2.0, region='southern',
                       model='no-such-model')


def test_bundled_factors_are_flagged_indicative():
    # These are archetypes spanning published ranges, not per-model CMIP6
    # output. Anything that presents them as authoritative is a bug.
    _, ensemble = select_factors('ssp245', warming_level=2.0, region='southern')
    assert ensemble.meta['indicative'] is True
    assert 'indicative' in ensemble.describe()


def test_describe_renders_the_matrix():
    text = ClimateFutures.load('ssp245', warming_level=2.0,
                               region='southern').describe()
    assert 'Much Drier' in text and 'Much Hotter' in text
    for case in ('dry', 'median', 'wet'):
        assert case in text


def test_unknown_case_is_refused():
    with pytest.raises(ValueError, match='Unknown case'):
        ClimateFutures([member('a', 2.0, 0)]).select('sideways')


def test_period_selects_real_rows_not_an_average():
    # The two time slices must give distinct warming. If the period filter
    # silently fell through, both would collapse onto the mean across all
    # warming levels -- a plausible-looking number belonging to no window.
    mid, _ = select_factors('ssp245', period=2050, region='southern')
    late, _ = select_factors('ssp245', period=2085, region='southern')
    assert late.delta_temp > mid.delta_temp + 0.5


def test_exactly_one_selector_is_required():
    with pytest.raises(SystemExit, match='exactly one'):
        select_factors('ssp245', region='southern')
    with pytest.raises(SystemExit, match='exactly one'):
        select_factors('ssp245', warming_level=2.0, period=2050, region='southern')


def test_unreachable_warming_level_is_refused_at_selection():
    # SSP1-2.6 stabilises below 3 degC. Returning factors here and only failing
    # later at the ramp would be worse than refusing outright.
    with pytest.raises(SystemExit, match='reaches'):
        select_factors('ssp126', warming_level=3.0, region='southern')


def test_reachable_warming_levels_differ_by_pathway():
    assert select_factors('ssp370', warming_level=4.0, region='southern')[0]
    assert select_factors('ssp126', warming_level=2.0, region='southern')[0]
    with pytest.raises(SystemExit):
        select_factors('ssp126', warming_level=4.0, region='southern')


def test_unknown_scenario_lists_what_is_available():
    with pytest.raises(SystemExit, match='available'):
        select_factors('ssp585', warming_level=2.0, region='southern')


def test_unknown_region_is_refused():
    with pytest.raises(SystemExit, match='No factors for region'):
        select_factors('ssp245', warming_level=2.0, region='antarctic')
