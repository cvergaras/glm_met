# glm_met

Build a meteorological forcing file (`met.csv`) for the [General Lake Model (GLM)](https://github.com/AquaticEcoDynamics/GLM) from a `glm3.nml` file — with **no account, no API key and no setup** in the default configuration.

The tool reads `latitude`, `longitude`, `timezone`, `start` and `stop` from your GLM `.nml` file, downloads hourly meteorological data, converts everything to GLM conventions and writes a ready-to-use `met.csv`.

## Quickstart

```bash
pip install .
glm-met glm3.nml
```

That's it — this uses the Open-Meteo archive (ERA5 family reanalysis) and needs no registration.

## Data sources

| Source | Coverage | Timestep | Auth required | Notes |
|---|---|---|---|---|
| `openmeteo` (default) | Global, 1940–present | hourly | none | ERA5 / ERA5-Land via the free [Open-Meteo archive API](https://open-meteo.com/en/docs/historical-weather-api) |
| `silo` | Australia, 1889–present | hourly | email address only | **SILO-corrected hourly**: Open-Meteo hourly base, adjusted per day so temperature, rain and solar match [SILO](https://www.longpaddock.qld.gov.au/silo/)'s station-interpolated daily grids |
| `barra` | Australia, 1979–present (~5 month lag) | hourly | none | [BARRA-C2](https://doi.org/10.25914/jz7g-x858), the Bureau of Meteorology's ~4.4 km convective-scale reanalysis, via NCI's public THREDDS server. Provides RelHum and LongWave directly (not estimated) |
| `barra-silo` (recommended for Australia) | Australia, 1979–present (~5 month lag) | hourly | email address only | BARRA-C2, with rain and snow totals from SILO's gauge-based daily grids |
| `gee` | Global, 1950–present | hourly | Google Cloud project registered with Earth Engine | Original ERA5-Land path; kept for users who already have credentials (`pip install .[gee]`) |

```bash
# default (Open-Meteo, ERA5 family)
glm-met glm3.nml

# pin the reanalysis model
glm-met glm3.nml --model era5_land

# Australia, corrected against SILO daily grids
glm-met glm3.nml --source silo --email you@example.com   # or set GLM_MET_SILO_EMAIL

# Australia, BARRA-C2 kilometre-scale reanalysis (no account needed)
glm-met glm3.nml --source barra

# Australia, BARRA-C2 with SILO rain and snow totals (recommended)
glm-met glm3.nml --source barra-silo --email you@example.com

# legacy Google Earth Engine path
pip install .[gee]
glm-met glm3.nml --project YOUR_GCP_PROJECT              # implies --source gee
glm-met gee-logout                                       # remove stored EE credentials
```

Common options: `--start/--end YYYY-MM-DD` (default: from the nml `&time` block), `--output met.csv`, `--rain-units {m/day,mm/day,mm/hour}`, `--keep-cloud` (adds a `Cloud` fraction column).

## Climate projections (periods past today)

Every source above is a reanalysis, so each one stops short of today -- ERA5 by
about five days, BARRA-C2 by about five months. If the requested period runs
past that, `glm_met` continues the series with projected forcing instead of
silently writing a short file.

```bash
# run to 2060 under a high-emissions pathway, dry case
glm-met glm3.nml --source barra --end 2060-12-31 \
        --scenario ssp370 --warming-level 3.0 --case dry

# inspect the ensemble before committing to a case
glm-met futures glm3.nml --scenario ssp370 --warming-level 3.0
```

Projection is automatic (`--projection auto`): it happens only when the period
needs it. `--projection off` restores the old behaviour of stopping at the end
of observations.

There are two ways to build the projected part (`--projection-method`):

| | `delta` (default) | `narclim` |
|---|---|---|
| Weather | observed years, rescaled | NARCliM2.0 regional climate model, hourly |
| What changes | monthly means | means **and** extremes, sequences, wet-hour frequency |
| New droughts / floods | no -- only observed ones | yes |
| Change factors | bundled *indicative* table, or `--factors` | the model's own, at the site's grid cell |
| Coverage | Australia | Australia (4 km in the south-east, 18 km elsewhere) |
| First run | seconds | ~30-60 min (about 700 downloads, then cached) |

### How it works: delta change (default)

Delta change, the same method CSIRO and the Bureau use for their
application-ready datasets: take observations and shift or scale them by the
change a climate model projects.

1. Observations are fetched up to where the source ends.
2. Observed **water years** are cycled forward (the last 30, detrended; or a
   single repeated year with `--baseline-strategy repeat-year`). A water year,
   not a calendar year, so the join lands where the lake carries least memory:
   1 July in the temperate south, 1 October in the monsoonal north. Splicing on
   1 January would cut through peak stratification.
3. Monthly change factors are applied, ramped in gradually from the splice to
   the target window rather than stepping on day one.

Note that **BARRA is a reanalysis, not a projection** -- it reconstructs the
past and cannot extend beyond today. It is the *baseline* here. Its projection
sibling, confusingly similar in name, is BARPA-R.

### How it works: NARCliM2.0 (`--projection-method narclim`)

```bash
# Mt Goldsworthy (Pilbara) to 2100, SSP2-4.5, median case
glm-met examples/mt_goldsworthy/glm3.nml --projection-method narclim \
        --scenario ssp245 --case median --output met_ssp245.csv

# rank the ten NARCliM2.0 runs at a site first
glm-met futures --lat -20.342 --lon 119.518 --narclim --scenario ssp370
```

[NARCliM2.0](https://doi.org/10.25914/ysxb-rt43) (NSW Government, CC BY 4.0)
is the WRF regional climate model driven by five CMIP6 models in two physics
configurations -- ten runs -- from 1951 to 2100 under SSP1-2.6, SSP2-4.5 and
SSP3-7.0, published hourly on NCI's public THREDDS server. It provides every
GLM input except soil temperature and hourly snow.

1. **Grid cell.** The 4 km south-east Australia grid (`NARCliM2-0-SEAus-04`)
   where the site is well inside it, else the 18 km Australasian grid
   (`AUS-18`); force one with `--narclim-domain`. The cell is found from the
   files' 2-D latitude/longitude and read by array index: the server's
   point-extraction service picks the wrong column on these rotated grids
   (shortwave fetched that way at a Pilbara site peaked 3.5 h before solar
   noon), a consequence of the wrong `rlon` coordinate NCI publishes
   correction files for.
2. **Member.** The ten runs are ranked into the Climate Futures matrix from
   their 2070-2099 (or `--period`) change against 1985-2014 *at that cell*,
   and `--case` picks one, exactly as for the delta method. `--climate-model
   ACCESS-ESM1-5/R3` pins one instead. `--warming-level` does not apply:
   these are transient runs.
3. **Bias correction.** Raw model output is biased, so each variable is
   corrected against the observational source of the rest of the file
   (`--source`) over 1985-2014 by **quantile delta mapping** (Cannon et al.
   2015), per calendar month, in 30-year moving windows. QDM keeps the
   model's change at every quantile, so a heavier rainfall tail survives the
   correction. Rain is corrected as occurrence plus intensity: regional models
   drizzle, and the corrected wet-hour frequency is the observed one scaled by
   the model's own relative change. Shortwave is corrected per calendar month
   *and hour of day*, additively, and capped at the observed maximum for that
   month and hour (the clear-sky value): a ratio taken in the cloudy tail
   produced irradiances above the solar constant. The correction also removes
   any step where the record hands over.

   NARCliM2.0's radiation (`rsds`, `rlds`) is stamped HH:30 and labelled a
   mean over [HH, HH+1), but fitted against the sun's position it is centred
   on HH:00 -- half an hour earlier than labelled. Both are re-centred by
   averaging adjacent hours before the correction.
4. **Soil temperature.** NARCliM2.0 has no hourly soil temperature, and it
   cannot stay at observed values while the air warms. The observed mean
   SoilTemp - AirTemp offset is learned per calendar month and hour of day
   over 1985-2014 and added to the corrected air temperature, which keeps the
   observed soil-air relationship (and so the ground heat flux) while the soil
   warms with the air.
5. **Snow.** NARCliM2.0's `pr` is total precipitation, so it is corrected
   against observed rain plus snow, then split by wet-bulb temperature (Stull
   2011). The threshold is the one that reproduces the observed snowfall over
   1985-2014, so snow declines as the air warms. The run prints the corrected
   model's past snowfall beside the observed one. Where snow averages under
   1 mm water equivalent a year it is set to zero.
6. **Calendars.** NorESM2-MM (365-day) and UKESM1-0-LL (360-day) years are
   stretched to the real calendar by repeating whole days, never single
   hours, so the diurnal cycle is intact.

The run prints the model's bias and its projected change before and after
correction for each variable; both go into `<output>.provenance.json`. Limits:
the correction is univariate (joint behaviour of, e.g., temperature and
humidity is the model's); it assumes the 1985-2014 bias persists; one member is
one realisation of decadal variability, so run the dry and wet cases too; a
grid-cell value is not a lake-surface value; and the downloads take time (about 25 s per variable-year at 8 parallel
requests; `GLM_MET_NARCLIM_WORKERS` changes that), cached in
`~/.cache/glm_met/narclim` so later runs, other cases at the same site, and
re-runs after an interruption are fast.

### `--scenario`: which future are you asking about?

A climate projection cannot tell you what *will* happen, because that depends on
how much greenhouse gas the world emits over the next century, which is a
question about politics and economics rather than physics. So projections are
run under **scenarios**: internally consistent stories about how emissions might
develop. You pick one; the model tells you what that world looks like.

The CMIP6 generation uses **Shared Socioeconomic Pathways (SSPs)**. Each label
packs in two numbers:

```
ssp370
   │└─ radiative forcing reached by 2100, in W/m2 (7.0) -- how much
   │   extra energy the atmosphere is trapping. Higher = hotter.
   └── the socioeconomic storyline (SSP3) -- how the world develops:
       population, technology, energy, international cooperation.
```

| `--scenario` | Storyline | Roughly means |
|---|---|---|
| `ssp126` | SSP1 "Sustainability" + 2.6 W/m² | Rapid decarbonisation, net zero around mid-century. Broadly consistent with meeting the Paris Agreement goals. Warming stabilises well below 3 °C. **The optimistic bound.** |
| `ssp245` (default) | SSP2 "Middle of the road" + 4.5 W/m² | Development follows historical patterns; emissions decline, but slowly and late. Often treated as the closest thing to a current-trajectory case. |
| `ssp370` | SSP3 "Regional rivalry" + 7.0 W/m² | Resurgent nationalism, weak international cooperation, slow technology transfer, high emissions throughout the century. **The high-end bound.** |

**Why only these three?** They are what the Australian downscaling covers. The
Australian Climate Service and the National Climate Risk Assessment use
SSP1-2.6 and SSP3-7.0 to *bracket* the plausible range -- one world where the
Paris goals are broadly met, one where they clearly are not -- with SSP2-4.5
added in 2025 to fill the middle. There is no `ssp585` here because the
Australian regional models were not run for it.

**A scenario is not a prediction and not a probability.** SSP3-7.0 is not
"unlikely" and SSP1-2.6 is not "expected". They are assumptions you are
choosing between, which is why the tool never averages across them. For a
decision that matters, run more than one and look at the spread.

### `--warming-level`: a temperature, not a date

A **global warming level (GWL)** is how far global mean surface temperature has
risen above pre-industrial conditions (the 1850-1900 average). GWL 2.0 means
"the world is 2 °C warmer than pre-industrial" -- it says nothing about *when*
that happens.

This is a genuinely useful way to frame a question, because it separates two
different uncertainties. "What does my lake look like in a 2 °C world?" is a
question about physics that every model can answer consistently. "When do we
reach 2 °C?" is a question about emissions, and the answer depends entirely on
the scenario:

| GWL | `ssp126` | `ssp245` | `ssp370` |
|---|---|---|---|
| 1.5 °C | ~2032 | ~2030 | ~2028 |
| 2.0 °C | ~2060 | ~2046 | ~2042 |
| 3.0 °C | never | ~2075 | ~2064 |
| 4.0 °C | never | not before 2100 | ~2088 |

So the *climate change* applied is the same at a given warming level whichever
pathway you pick -- what changes is how fast the tool ramps towards it. Under
SSP3-7.0 the 2 °C world arrives in the 2040s; under SSP1-2.6 it arrives around
2060 and the run warms more gradually to get there.

`--warming-level 3.0 --scenario ssp126` is refused rather than answered, because
SSP1-2.6 stabilises below 3 °C. That world does not exist inside that pathway.

#### Two things that catch people out

**GWL 2.0 does not mean +2 °C at your lake.** Two corrections sit between them:

1. *Land warms faster than the global mean*, and the global mean includes the
   oceans. Australian land runs ahead of it.
2. *These factors are relative to 1985-2014*, the reference period the
   application-ready datasets use -- not to pre-industrial. That reference
   period already sits roughly 0.8 °C above 1850-1900, so that much of the
   warming has already happened and is present in the observations being
   scaled.

Net effect, in this tool's bundled indicative factors:

| `--warming-level` | applied warming vs 1985-2014 |
|---|---|
| 1.5 | +0.7 °C |
| 2.0 | +1.3 °C |
| 3.0 | +2.6 °C |
| 4.0 | +3.6 °C |

**Warming levels are not the only option.** `--period` targets a published time
slice instead -- a date rather than a temperature. Because it is a date, its
warming depends on how fast the pathway is moving when it arrives:

| `--period` | `ssp126` | `ssp245` | `ssp370` |
|---|---|---|---|
| `2050` (2035-2064) | +1.0 °C | +1.3 °C | +1.6 °C |
| `2085` (2070-2099) | +1.2 °C | +2.3 °C | +3.2 °C |

Note how the pathways barely differ at 2050 but diverge sharply by 2085 --
emissions choices made now take decades to separate.

### Which should I use?

- **`--warming-level`** when the question is about a *state*: "how does this
  lake behave in a 2 °C world?" This is how the National Climate Risk
  Assessment reports, and it makes results comparable across scenarios.
- **`--period`** when the question is about a *date*: "what should I expect
  around 2050?", such as for infrastructure with a known design life.

Give exactly one. Supplying both, or neither, is an error rather than a guess.

```bash
# a 2 degC world, middle-of-the-road pathway
glm-met glm3.nml --end 2060-12-31 --scenario ssp245 --warming-level 2.0

# late century under high emissions, dry case
glm-met glm3.nml --end 2090-12-31 --scenario ssp370 --period 2085 --case dry

# bracket the range: run the optimistic and pessimistic bounds
glm-met glm3.nml --end 2070-12-31 --scenario ssp126 --warming-level 2.0 --output met_low.csv
glm-met glm3.nml --end 2070-12-31 --scenario ssp370 --warming-level 3.0 --output met_high.csv
```

### Choosing a case: wet, median, dry

Models disagree, most sharply on rainfall, and for a lake that disagreement is
the whole question. `--case` follows the Climate Futures framework: the
ensemble is sorted into a matrix of temperature change against rainfall change,
and each case resolves to one representative model.

| `--case` | Climate Futures key case |
|---|---|
| `median` (default) | maximum consensus -- the cell holding the most models |
| `dry` | worst case: hotter and drier, the adverse direction for a lake |
| `wet` | best case |

A case always resolves to a **single model**, never a blend. Mixing the 10th
percentile of rainfall with the 50th of radiation produces a climate no model
generated and that may be physically impossible: in southern Australia drying
arrives together with more sunshine and higher evaporative demand, and blending
severs that link.

### Limits you should know about

- **Variability comes from the past (delta method).** The default
  `--baseline-strategy cycle` cycles 30 detrended observed water years, so
  droughts, wet runs and extremes are the observed ones, rescaled -- never new
  ones, and none longer than the cycle. `--baseline-strategy repeat-year`
  repeats a single year and has no interannual variability at all. If the
  question depends on droughts or extremes the record has not seen, use
  `--projection-method narclim`.
- **2100 is a hard wall.** CMIP6 scenarios, BARPA-R, CCAM and NARCliM2.0 all
  stop there. A later end date is refused unless you pass
  `--allow-extrapolation`, which holds the 2100 climate constant -- a
  stabilised-climate sensitivity run, not a projection, and one that
  understates warming under high-emissions pathways.
- **Delta change leaves variability stationary.** It shifts the mean; it does
  not project a change in variability.
- **LongWave and SoilTemp are derived, not projected.** Neither has a published
  change factor, but neither can stay at its observed value while the air
  warms. `LongWave` is scaled by the fourth power of the temperature ratio,
  which preserves the source's own effective emissivity; `SoilTemp` takes the
  same shift as air temperature. `Snow` is left unscaled.
- **Australia only.** The change factors come from Australian downscaled
  projections and are refused elsewhere.
- **The bundled factors are indicative.** They are coarse archetypes spanning
  published ACS/NCRA and CCiA CMIP6 national ranges so the tool runs offline --
  *not* per-model CMIP6 output. For production work supply real per-model
  factors with `--factors`.

Every projected run writes a `<output>.provenance.json` recording the scenario,
case, representative model, splice date and these limitations, so a met file
can never be mistaken for pure observations.

### Why factors get re-referenced

Published change factors are relative to 1985-2014, but they are applied to a
recent water year that already contains the warming realised since then.
Applying them unchanged would count that warming twice. `glm_met` measures the
realised change as a trend fitted across the whole observed record and
subtracts it. (A trend fit, not a difference of period means -- a single decade
of monthly means is dominated by interannual variability, and dividing by that
noise would inject it straight into the projection.) `--no-rereference`
disables the correction, which will overstate the change.

## Output format

```
time,AirTemp,ShortWave,LongWave,RelHum,WindSpeed,Rain,Snow,SoilTemp
2000-06-01 00:00,13.1,0.0,380.71,57.0,3.57,0.0168,0.0,13.9
2000-06-01 01:00,11.8,0.0,373.84,73.0,3.51,0.0312,0.0,13.1
```

| Column | Unit | GLM setting |
|---|---|---|
| AirTemp | °C | |
| ShortWave | W/m² | `met_sw = .true.` |
| LongWave | W/m² (incoming) | `lw_type = 'LW_IN'` |
| RelHum | % | |
| WindSpeed | m/s | |
| Rain | **m/day** (GLM's default rain intensity, even in hourly files) | `rain_factor = 1.0` |
| Snow | m/day. GLM reads this as fresh-snow **depth** and takes a tenth as water. `barra-silo` writes depth (10 x water equivalent); the other sources write water equivalent unless given `--snow-units depth` | `snow_sw = .true.` if used |
| SoilTemp | °C (~0–7 cm depth) | extra column; ignored by GLM |

Times are local standard time (the nml `timezone` offset applied to UTC data).

### Longwave radiation

Open-Meteo and SILO do not provide incoming longwave radiation, so `LongWave` is **estimated** from air temperature, humidity and cloud cover: Brutsaert (1975) clear-sky emissivity with the Crawford & Duchon (1999) cloud correction. Compared against ERA5's radiative-transfer longwave this estimate is typically within a few tens of W/m² but smoother hour-to-hour. If your application is sensitive to longwave, use `--source barra` or `--source gee` (both provide the reanalysis' own downwelling longwave) or supply measured values.

### BARRA-C2 (`--source barra`, Australia only)

Point extraction of the Bureau of Meteorology's [BARRA-C2](https://doi.org/10.25914/jz7g-x858) reanalysis (~4.4 km grid, hourly, 1979–present with roughly a 5-month production lag) from NCI's public THREDDS server — no login or API key needed. Unlike Open-Meteo/ERA5, BARRA-C2 supplies `RelHum` and `LongWave` directly from the model rather than as derived estimates, and is downscaled specifically for the Australian region so it can resolve terrain and coastline effects the ~9–25 km global reanalyses miss. `WindSpeed` is BARRA-C2's `sfcWind`; `SoilTemp` uses the shallowest (0.05 m) soil layer (`tsl`), which BARRA-C2 only publishes 3-hourly — it's linearly interpolated onto the hourly output. BARRA-C2 has occasional stretches with no `LongWave` at a cell while the other fields are present (108 h in late May 2018 at Mt Goldsworthy); these are filled with the clear-sky estimate from air temperature and humidity, scaled by BARRA's own ratio to it over the surrounding month, and the run reports how many hours were filled.

### BARRA-C2 with SILO precipitation (`--source barra-silo`, Australia only)

BARRA-C2 does not assimilate rain gauges and can be far too wet: 585 mm/yr at Mt Goldsworthy over 1985-2014 against SILO's 388. SILO sets how much falls each day, BARRA-C2 sets when:

| Column | Observed part | Projected part (`--projection-method narclim`) |
|---|---|---|
| AirTemp, LongWave, RelHum, WindSpeed | BARRA-C2 | NARCliM2.0, bias-corrected against BARRA-C2 |
| ShortWave | BARRA-C2 | NARCliM2.0, bias-corrected per month and hour |
| Rain | SILO daily total on BARRA-C2 hourly timing, less snow | NARCliM2.0 total precipitation, bias-corrected against the observed part's rain + snow, less snow |
| Snow | BARRA-C2's hourly snow share of the SILO total | Wet-bulb temperature split of that corrected total |
| SoilTemp | BARRA-C2 (3-hourly, interpolated) | Corrected AirTemp + observed soil-air offset |

- **Gauge days** run 9 am to 9 am and are labelled with the day they end.
- **SILO wet, BARRA-C2 wet** (over 0.2 mm): the BARRA-C2 hours are scaled to SILO's total.
- **SILO wet, BARRA-C2 dry**: the hourly pattern is borrowed from a day in the same calendar month with a similar SILO total; its phase comes from the actual wet-bulb temperature.
- **SILO dry**: zero.

Daily totals match SILO; the hour and peak intensity of a storm are modelled, not measured. The run also compares BARRA-C2 temperature and shortwave with SILO (they are not adjusted) and warns when they are far apart, for instance because the grid and the site differ in elevation. Gauges under-catch snow, so totals at snowy sites may be low.

### SILO-corrected hourly (`--source silo`)

For Australian sites, SILO's daily grids (interpolated from Bureau of Meteorology stations) are usually closer to ground truth than raw reanalysis, but they are daily and lack wind and longwave. This source keeps the hourly *shape* from Open-Meteo and forces the daily *aggregates* to match SILO:

- **AirTemp**: shifted per day so the daily mean equals SILO's `(max_temp + min_temp)/2`
- **Rain**: scaled per day so the daily total equals SILO's `daily_rain` over the 9 am to 9 am gauge day, together with Snow, by the method described under `barra-silo`
- **ShortWave**: scaled per day so the daily mean equals SILO's `radiation`
- **RelHum**: recomputed from SILO's vapour pressure against the adjusted temperature
- **WindSpeed / SoilTemp**: Open-Meteo passthrough; **LongWave** re-derived from the adjusted values

Each run reports the nearest BoM stations feeding SILO's interpolation at your site (with distances) and an adjustment summary (days matched, temperature offset, rain totals, shortwave factors), so you can see exactly what SILO changed. Add `--plot [file.png]` for a daily-aggregate comparison figure of raw ERA5 vs SILO vs the adjusted output (`pip install .[plots]` for matplotlib).

## Python API

```python
from glm_met import fetch_met

df = fetch_met(lat=-27.5, lon=151.9, start='2020-01-01', end='2020-12-31',
               tz_offset=10, source='silo', email='you@example.com')
df.to_csv('met.csv', index=False)
```

## Subsurface temperature (aquifer / groundwater initial conditions)

`glm-met profile` is a separate tool from the `fetch` command above: instead of hourly
met forcing, it samples [Benz et al. (2024)](https://doi.org/10.1038/s41561-024-01453-x)'s
published subsurface temperature rasters ([data](https://doi.org/10.5683/SP3/GE4VEQ),
[interactive viewer](https://susanneabenz.users.earthengine.app/view/subsurface-temperature-profiles))
at a point — useful for seeding a groundwater model's initial temperature (e.g. MODFLOW6),
independent of any GLM `.nml` file. Each requested layer (~50-65 MB GeoTIFF, Australia and
worldwide) is downloaded once and cached (`~/.cache/glm_met/benz-subsurface-temp` by default);
`pip install .[subsurface]` for the extra dependencies (`tifffile`, `imagecodecs`).

```bash
# from a GLM nml (uses its lat/lon) or standalone --lat/--lon
glm-met profile glm3.nml
glm-met profile --lat -33.36 --lon 116.15 --output profile.csv
```

| Layer | Description |
|---|---|
| `gwtable_mean` | Mean annual temperature at the depth of the groundwater table (2020) |
| `depth5m_mean` | Mean annual temperature at 5 m below ground (2020) |
| `depth30m_mean` | Mean annual temperature at 30 m below ground (2020) |
| `gwtable_max` | Maximum monthly temperature at the groundwater table (2020) |
| `inflpoint_max` | Maximum monthly temperature at the thermal-gradient inflection point (2020) |

This is a **point sample of Benz et al.'s precomputed 2020 rasters** — not a full depth
profile, and not (yet) computed from first principles. Benz et al.'s own model derives a
continuous profile from a periodic heat-conduction solution driven by a surface temperature
time series, soil thermal diffusivity and the local geothermal gradient; reproducing that
using this tool's own fetched soil temperature (e.g. `barra`'s hourly `SoilTemp`) as the
surface boundary condition is a planned follow-up, not yet implemented.

## Development

```bash
pip install -e .[dev]
pytest
```

Tests run offline against recorded API responses in `tests/fixtures/`.

## Roadmap

- Validation of any source against local measurements (stats, plots, optional bias correction)
- SILO PatchedPoint (station) mode
- Cloud-cover output for GLM's `lw_type = 'LW_CC'`
- NASA POWER source

## Contact

Developed by Claudio Vergara-Saez.
Feel free to submit issues or suggestions.
