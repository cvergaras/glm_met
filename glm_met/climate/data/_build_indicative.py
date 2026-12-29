"""Regenerate the bundled *indicative* change-factor table.

These are NOT per-model CMIP6 factors. They are coarse archetypes spanning the
published national ranges from the ACS/NCRA and CCiA CMIP6 assessments, so the
tool has something defensible to run with offline. Production work should use
real per-model factors: either the NCI-derived path, or a table supplied with
--factors.

Warming is expressed relative to the 1985-2014 reference period, not to
pre-industrial. A global warming level of 2.0 degC is measured from 1850-1900,
and the reference period already sits roughly 0.8 degC above that, so the
increment applied here is correspondingly smaller. Australian land warms
somewhat faster than the global mean, which is why the values exceed a naive
GWL minus 0.8.
"""

import csv
import os

# Indicative warming relative to 1985-2014, by global warming level. A warming
# level is defined by temperature, so the increment is the same whichever
# pathway reaches it -- only the date differs.
WARMING = {1.5: 0.7, 2.0: 1.3, 3.0: 2.5, 4.0: 3.5}

# Which warming levels each pathway actually reaches. SSP1-2.6 stabilises well
# below 3 degC, so offering it a 3 degC entry would invent a future that
# scenario does not contain.
SCENARIO_WARMING_LEVELS = {
    'ssp126': (1.5, 2.0),
    'ssp245': (1.5, 2.0, 3.0),
    'ssp370': (1.5, 2.0, 3.0, 4.0),
}

# Indicative warming relative to 1985-2014 for the two published time slices,
# by pathway. Unlike warming levels these are dates, so the value depends on
# how fast the pathway is warming when it gets there.
PERIOD_WARMING = {
    'ssp126': {2050: 1.0, 2085: 1.2},
    'ssp245': {2050: 1.3, 2085: 2.2},
    'ssp370': {2050: 1.6, 2085: 3.1},
}

# Annual rainfall change (%) by region and archetype. Southern Australia has a
# robust cool-season drying signal; the north is dominated by monsoon
# variability and models disagree on sign, so its range is wider and centred
# nearer zero.
RAINFALL = {
    'southern': {'indicative-dry': -18.0, 'indicative-median': -5.0, 'indicative-wet': 6.0},
    'northern': {'indicative-dry': -15.0, 'indicative-median': 0.0, 'indicative-wet': 12.0},
}

# Seasonal weighting of the rainfall signal (multiplies the annual value).
# Southern drying concentrates in the cool season (JJA/SON).
RAIN_SEASONALITY = {
    'southern': [0.6, 0.6, 0.8, 1.1, 1.3, 1.4, 1.4, 1.3, 1.2, 1.0, 0.8, 0.6],
    'northern': [1.2, 1.2, 1.1, 0.9, 0.6, 0.5, 0.5, 0.6, 0.8, 1.0, 1.1, 1.2],
}

# Warming is slightly stronger in the warm half of the year over the interior.
TEMP_SEASONALITY = [1.15, 1.15, 1.1, 1.0, 0.9, 0.85, 0.85, 0.9, 1.0, 1.1, 1.15, 1.15]

def _emit(scenario, region, model, annual_rain, warming, warming_level, period):
    """Yield one model's twelve monthly rows for one target window."""
    # Scale the rainfall response with the warming level: a larger temperature
    # change carries a proportionally larger shift.
    rain_scale = warming / WARMING[2.0]
    for month in range(1, 13):
        dt = warming * TEMP_SEASONALITY[month - 1]
        rain_pct = annual_rain * rain_scale * RAIN_SEASONALITY[region][month - 1]
        # Drier months are sunnier and less humid; wetter months the reverse.
        # Radiation and humidity are tied to the rainfall response so a member
        # stays internally consistent.
        sw = 1.0 - 0.20 * (rain_pct / 100.0)
        rh = 1.0 + 0.15 * (rain_pct / 100.0) - 0.004 * dt
        wind = 1.0 - 0.02 * (rain_pct / 100.0)
        common = dict(region=region, scenario=scenario,
                      warming_level=warming_level, period=period,
                      model=model, month=month, indicative=1)
        yield dict(common, variable='AirTemp', mode='add', value=round(dt, 4))
        yield dict(common, variable='Rain', mode='mul',
                   value=round(1.0 + rain_pct / 100.0, 4))
        yield dict(common, variable='ShortWave', mode='mul', value=round(sw, 4))
        yield dict(common, variable='RelHum', mode='mul', value=round(rh, 4))
        yield dict(common, variable='WindSpeed', mode='mul', value=round(wind, 4))


def rows():
    for scenario, levels in SCENARIO_WARMING_LEVELS.items():
        for region, archetypes in RAINFALL.items():
            for model, annual_rain in archetypes.items():
                for gwl in levels:
                    yield from _emit(scenario, region, model, annual_rain,
                                     WARMING[gwl], gwl, '')
                for period, warming in PERIOD_WARMING[scenario].items():
                    yield from _emit(scenario, region, model, annual_rain,
                                     warming, '', period)


HEADER = [
    "# INDICATIVE change factors -- NOT per-model CMIP6 output.",
    "# Coarse archetypes spanning published ACS/NCRA and CCiA CMIP6 national",
    "# ranges, so the tool runs offline. Use --factors with real per-model",
    "# factors for production work. Regenerate with _build_indicative.py.",
    "# Warming is relative to the 1985-2014 reference period, not pre-industrial.",
]

if __name__ == '__main__':
    out = os.path.join(os.path.dirname(__file__), 'cmip6_change_factors.csv')
    data = list(rows())
    with open(out, 'w', newline='') as handle:
        for line in HEADER:
            handle.write(line + '\n')
        writer = csv.DictWriter(handle, fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)
    print(f"wrote {len(data)} rows to {out}")
