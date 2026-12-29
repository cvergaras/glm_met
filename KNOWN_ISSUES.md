# Known issues

## RelHum in `--projection` output is not reliably driven by the scenario/case

**Status:** open, needs a fix. Flagged 2026-09-07 during Pilbara testing (see `examples/pilbara/`).

**Why it matters:** RelHum is a direct input to evaporation (Penman / mass-transfer terms in
GLM), so if the projected relative humidity doesn't actually track the chosen scenario, any
evaporation and water-balance results computed from a projected met file are not trustworthy —
even though AirTemp and Rain (the two variables people usually check) look correctly ordered.

### What was observed

Pilbara site (-23.35, 119.73), BARRA-C2 historical 2024-04-10 to 2026-04-10, projected to 2036
with `--scenario ssp370 --warming-level 4.0 --case dry --window-mode step`:

| | historical (observed) | projected |
|---|---|---|
| mean RelHum | 38.0 % | **40.2 %** |
| annual RelHum change factor applied | — | **-6.0 %** |

The projected period ends up *more humid* on average than the observed baseline, despite a
change factor that should make it drier. AirTemp (+3.22 °C) and Rain (-34.1 %) both moved the
expected direction in the same run, so this looks specific to how RelHum is produced, not a
general splice problem.

### Likely cause (not yet confirmed by reading through `ProjectionSource` in full)

`glm_met/sources/projection.py` builds the projected period by *cycling observed water years*
as a baseline template (here: 29 years, 1996-2024), then applies the monthly RelHum change
factor multiplicatively (`glm_met/climate/deltas.py`, `VARIABLE_MODES['RelHum'] = 'mul'`,
clipped to 0-100 in `core.finalize()`). The template year is chosen by rain/temperature
percentile (`_build_template`, logged as "Template rainfall is at the Nth percentile...") —
**not** by RelHum percentile. So the baseline RelHum distribution that the -6 % factor gets
applied to can already differ substantially from the 2024-2026 observed baseline, simply
because different historical years have different humidity even before any climate factor is
applied. The change-factor direction is probably being applied correctly; the problem is that
the *baseline* it's applied to isn't controlled for RelHum at all, so the two years being
compared (observed 2024-2026 vs. cycled 1996-2024 template) aren't a fair comparison in the
first place.

### To fix

- Either extend `_build_template`'s percentile selection to also account for RelHum (multi-
  variable nearest-percentile match, not just rain+temp), or
- Report the template's RelHum percentile alongside the existing rain/temp percentile log line,
  so at least the mismatch is visible at generation time (`--projection` should probably warn
  when the template's RelHum sits far from the observed baseline), or
- Compute the RelHum change relative to the *template's own* historical humidity rather than
  the requesting run's most-recent observed window, so "6% drier" means drier than what the
  template year actually had.

### Workaround until fixed

Don't rely on projected RelHum for evaporation calculations. Options:
- Hold RelHum from the observed baseline period's climatology instead of the delta-changed
  value (may understate the projected dryness).
- Derive evaporation demand mainly from the AirTemp and ShortWave deltas (both behaved as
  expected in this test) and treat RelHum as a secondary/qualitative check only.
- If you need defensible projected evaporation numbers, this needs a real fix (see above)
  before being used for anything beyond exploratory plots.

Test artifacts for reference: `examples/pilbara/met_pilbara_ssp370_dry_2036.csv`,
`examples/pilbara/met_pilbara_ssp370_dry_2036.provenance.json`,
`examples/pilbara/pilbara_ssp370_dry_2036_relhum.png`.
