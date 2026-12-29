"""Projected met forcing for simulation periods that run past the observed record.

Every reanalysis this tool reads is historical, and each trails real time --
ERA5 by about five days, BARRA-C2 by about five months. A simulation whose stop
date is beyond that has no forcing, so this source continues the series using
delta-change scaling: repeat a recent observed water year, and shift or scale
it by the change a climate model projects.

What it does NOT provide is interannual variability. Every projected year
repeats the same observed water year, so multi-year droughts, progressive
evaporative concentration and wet/dry sequencing are absent, and extremes are
understated. That is recorded in the provenance sidecar because it is the main
limit on how the output should be read.
"""

from datetime import date

import pandas as pd

import numpy as np

from ..climate.deltas import (PROJECTION_END_YEAR, VARIABLE_MODES,
                              observed_epoch_offsets, target_centre_year)
from ..climate.wateryear import (complete_water_years, extract_water_year,
                                 last_complete_water_year,
                                 parse_water_year_start, splice,
                                 tile_water_year, tile_water_years,
                                 water_year_start_for)
from .base import MetSource

# Observations fetched before the splice, to guarantee a complete water year is
# available as the repeat template even when the run starts near the splice.
TEMPLATE_LOOKBACK_YEARS = 2

# How many water years the cycling strategy asks for. Thirty is the reference
# climatology length, long enough to carry multi-year drought sequences and the
# tail of the rainfall intensity distribution.
CYCLE_YEARS = 30

STRATEGIES = ('repeat-year', 'cycle')

class ProjectionSource(MetSource):
    """Wraps an observed source and continues it with projected forcing."""

    name = 'projection'

    def __init__(self, base, member, ensemble=None, water_year_start=None,
                 repeat_year=None, seam_blend_days=5.0, window_mode='interpolate',
                 allow_extrapolation=False, rereference=True,
                 strategy='repeat-year', cycle_years=CYCLE_YEARS):
        if strategy not in STRATEGIES:
            raise ValueError(f"Unknown strategy {strategy!r}; "
                             f"choose from {list(STRATEGIES)}")
        self.strategy = strategy
        self.cycle_years = cycle_years
        self.base = base
        self.member = member
        self.ensemble = ensemble
        self.water_year_start = water_year_start
        self.repeat_year = repeat_year
        self.seam_blend_days = seam_blend_days
        self.window_mode = window_mode
        self.allow_extrapolation = allow_extrapolation
        self.rereference = rereference
        self.timestep = base.timestep
        self.provenance = {}

    def available_until(self):
        return self.base.available_until()

    def fetch(self, lat, lon, start, end, tz_offset):
        start_ts = pd.Timestamp(start)
        end_ts = pd.Timestamp(end)
        splice_date = pd.Timestamp(self.base.available_until())

        if end_ts <= splice_date:
            return self.base.fetch(lat, lon, start, end, tz_offset)

        self._check_horizon(end_ts)

        water_year_start = (parse_water_year_start(self.water_year_start)
                            if self.water_year_start else water_year_start_for(lat))

        # Reach back far enough that the template is always available, even for
        # a run starting after the splice date. Cycling needs many years;
        # repeating a single year needs only enough to find one complete one.
        lookback = (self.cycle_years if self.strategy == 'cycle'
                    else TEMPLATE_LOOKBACK_YEARS)
        observed_start = min(start_ts, splice_date - pd.DateOffset(years=lookback))
        print(f"[INFO] Observations to {splice_date.date()}, "
              f"projection to {end_ts.date()} "
              f"(water year starts {water_year_start[0]:02d}-"
              f"{water_year_start[1]:02d})")
        observed = self.base.fetch(lat, lon, observed_start.strftime('%Y-%m-%d'),
                                   splice_date.strftime('%Y-%m-%d'), tz_offset)
        if observed.empty:
            raise SystemExit("[ERROR] No observed data returned to base the projection on")

        template, label, labels = self._build_template(observed, water_year_start)
        factors = self._resolve_factors(lat, lon, label)

        projected_start = self._next_step(observed, splice_date)
        projected_end = end_ts + pd.Timedelta(hours=23)
        if self.strategy == 'cycle':
            projected = tile_water_years(
                template, projected_start, projected_end, water_year_start,
                seam_blend_days=self.seam_blend_days)
        else:
            projected = tile_water_year(
                template, projected_start, projected_end, water_year_start,
                seam_blend_days=self.seam_blend_days)
        projected = self._apply_factors(projected, factors, splice_date)

        observed = observed[pd.DatetimeIndex(observed['time']) >= start_ts]
        combined = splice(observed, projected, blend_days=self.seam_blend_days)
        combined = combined[
            (pd.DatetimeIndex(combined['time']) >= start_ts)
            & (pd.DatetimeIndex(combined['time']) <= end_ts + pd.Timedelta(hours=23))]
        return combined.reset_index(drop=True)


    def _build_template(self, observed, water_year_start):
        """Select the observed years the projection is built from.

        Returns (template, reference_label, labels). The reference label is the
        year the change factors are re-referenced to: the repeated year, or the
        most recent year of the cycle.
        """
        available = complete_water_years(observed, water_year_start)
        if not available:
            raise SystemExit(
                "[ERROR] The observed record contains no complete water year "
                f"(starting {water_year_start[0]:02d}-{water_year_start[1]:02d}). "
                "Fetch a longer observed period.")

        if self.strategy == 'cycle':
            labels = available[-self.cycle_years:]
            template = observed[
                pd.DatetimeIndex(observed['time']).year.isin(
                    range(min(labels), max(labels) + 2))]
            template = pd.concat(
                [extract_water_year(observed, label, water_year_start)
                 for label in labels], ignore_index=True)
            print(f"[INFO] Cycling {len(labels)} observed water years "
                  f"({labels[0]}-{labels[-1]}) through the projected period")
            if len(labels) < 10:
                print(f"[WARN] Only {len(labels)} complete water years available; "
                      "the projection will repeat on a short cycle and will "
                      "under-sample drought sequences and extremes.")
            self._report_anomaly(observed, labels, water_year_start,
                                 cycled=True)
            return template, labels[-1], labels

        label = (int(self.repeat_year) if self.repeat_year is not None
                 else available[-1])
        if label not in available:
            raise SystemExit(
                f"[ERROR] Water year {label} is not complete in the observed "
                f"data; complete years are {available[0]}-{available[-1]}")
        template = extract_water_year(observed, label, water_year_start)
        print(f"[INFO] Repeating water year {label} ({len(template)} rows) "
              "for the projected period")
        print("[WARN] Strategy 'repeat-year': every projected year is identical, "
              "so the file has NO interannual variability, no multi-year "
              "droughts and only the extremes this one year contains. Use "
              "--baseline-strategy cycle unless you specifically want a "
              "stabilised climate.")
        self._report_anomaly(observed, [label], water_year_start, cycled=False)
        return template, label, [label]

    @staticmethod
    def _report_anomaly(observed, labels, water_year_start, cycled):
        """Say how typical the chosen years are against the observed record.

        A repeated year's own anomalies become permanent features of the
        projection: if it happened to be a wet April, every projected April is
        wet, and that has nothing to do with the emissions scenario. Reporting
        the percentile makes that visible instead of leaving it to be
        discovered from the output.
        """
        from ..climate.wateryear import water_year_of

        times = pd.DatetimeIndex(observed['time'])
        years = pd.Series([water_year_of(t, water_year_start) for t in times],
                          index=observed.index)
        available = sorted(set(years))
        if len(available) < 5:
            return

        annual = observed.groupby(years).agg(
            rain=('Rain', 'mean'), temp=('AirTemp', 'mean'))
        annual = annual.loc[[y for y in available if y in annual.index]]
        if len(annual) < 5:
            return

        chosen = [label for label in labels if label in annual.index]
        if not chosen:
            return
        rain_pct = (annual['rain'].rank(pct=True) * 100).loc[chosen].mean()
        temp_pct = (annual['temp'].rank(pct=True) * 100).loc[chosen].mean()
        span = f"{len(annual)} observed years"
        print(f"[INFO] Template rainfall is at the {rain_pct:.0f}th percentile "
              f"and temperature the {temp_pct:.0f}th of {span}")
        if cycled or len(chosen) > 1:
            return

        if rain_pct <= 10 or rain_pct >= 90 or temp_pct <= 10 or temp_pct >= 90:
            print(f"[WARN] Water year {chosen[0]} is atypical, and repeating it "
                  "makes its anomaly a permanent feature of every projected "
                  "year. Pick a different year with --repeat-year, or use "
                  "--baseline-strategy cycle to average over many years.")

        monthly = observed.groupby([years, times.month])['Rain'].mean().unstack()
        if monthly.shape[0] < 5 or chosen[0] not in monthly.index:
            return
        ranks = monthly.rank(pct=True) * 100
        odd = ranks.loc[chosen[0]]
        extreme = odd[(odd <= 10) | (odd >= 90)]
        if len(extreme):
            months = ', '.join(f"{int(m)} ({v:.0f}th)" for m, v in extreme.items())
            print(f"[WARN] Rainfall in water year {chosen[0]} is atypical in "
                  f"month(s): {months}. Every projected year inherits this "
                  "seasonality, which is the chosen year's anomaly rather than "
                  "a projected shift.")

    def _check_horizon(self, end_ts):
        if end_ts.year <= PROJECTION_END_YEAR:
            return
        if not self.allow_extrapolation:
            raise SystemExit(
                f"[ERROR] Requested end {end_ts.date()} is beyond {PROJECTION_END_YEAR}, "
                "where the CMIP6 projections underpinning these change factors stop "
                "(BARPA-R, CCAM and NARCliM2.0 all end at 2100). Set an earlier stop, "
                "or pass --allow-extrapolation to hold the 2100 climate constant.")
        print(f"[WARN] Running past {PROJECTION_END_YEAR} with the terminal change "
              "factors held constant. This is a climate-stabilised-at-2100 "
              "sensitivity run, not a projection, and it UNDERSTATES warming under "
              "high-emissions pathways, where temperatures keep rising after 2100.")

    @staticmethod
    def _next_step(observed, splice_date):
        """First projected timestamp: one timestep after the last observation."""
        times = pd.DatetimeIndex(observed['time'])
        last = times.max()
        step = times.to_series().diff().dropna().mode().iloc[0]
        return last + step

    def _resolve_factors(self, lat, lon, label):
        """The change factors to apply, re-referenced to the repeated year's epoch."""
        factors = self.member.factors
        if not self.rereference:
            print("[WARN] Skipping re-referencing: published factors are relative to "
                  "1985-2014 and will double-count warming already realised.")
            return factors
        try:
            epoch = observed_epoch_offsets(lat, lon, label)
        except (SystemExit, ValueError) as exc:
            print(f"[WARN] Could not measure the observed epoch offset ({exc}); "
                  "applying published factors unadjusted, which overstates the "
                  "change by the warming already realised since 1985-2014.")
            return factors
        rereferenced = factors.rereference(epoch)
        print(f"[INFO] Re-referenced factors from 1985-2014 to {label}:")
        for line in rereferenced.summary():
            print(f"[INFO]   {line}")
        return rereferenced

    def _apply_factors(self, projected, factors, splice_date):
        """Apply the factors, ramping them in if the run is transient.

        Applying the full target-window change on the first projected day would
        step the climate by more than a degree overnight. In `interpolate` mode
        the change is ramped from nothing at the splice to full strength at the
        year the target window is centred on, then held -- a gradual warming
        rather than a jump.
        """
        meta = self.member.factors.meta
        times = pd.DatetimeIndex(projected['time'])

        if self.window_mode == 'step':
            weight = np.ones(len(times))
        else:
            centre = target_centre_year(meta.get('scenario'),
                                        warming_level=meta.get('warming_level'),
                                        period=meta.get('period'))
            span_years = max(centre - splice_date.year, 1)
            print(f"[INFO] Ramping change factors from {splice_date.year} to full "
                  f"strength at {centre}")
            elapsed = ((times.year + (times.dayofyear - 0.5) / 365.25)
                       - splice_date.year)
            weight = np.clip(elapsed / span_years, 0.0, 1.0)

        # Blending against the neutral factors is linear in the weight, so the
        # whole ramp reduces to one array operation per variable rather than a
        # pass per month.
        out = projected.copy()
        months = times.month
        warming = np.zeros(len(out))
        for column in factors.table.columns:
            if column not in out.columns:
                continue
            monthly = factors.table[column].reindex(months).to_numpy()
            if VARIABLE_MODES.get(column) == 'add':
                shift = monthly * weight
                if column == 'AirTemp':
                    warming = shift
                out[column] = out[column].to_numpy() + shift
            else:
                out[column] = out[column].to_numpy() * (1.0 + (monthly - 1.0) * weight)
        return self._apply_derived_responses(out, projected, warming)

    @staticmethod
    def _apply_derived_responses(out, original, warming):
        """Carry the temperature change through to longwave and soil temperature.

        Neither has a published change factor, but neither can be left at its
        observed value while the air warms.

        Incoming longwave goes as the fourth power of air temperature, so
        holding it fixed under 2.5 degC of warming loses of order 11 W/m2 from
        the lake surface energy balance -- a systematic cold bias in every
        projected year. Scaling by the temperature ratio preserves whatever
        effective emissivity the source reported rather than replacing a
        modelled longwave with an estimate.

        Soil temperature at 0-7 cm tracks air temperature closely once
        averaged over more than a few days, so it takes the same shift.
        """
        if not warming.any():
            return out
        if 'LongWave' in out.columns and 'AirTemp' in original.columns:
            base_k = original['AirTemp'].to_numpy(dtype=float) + 273.15
            new_k = base_k + warming
            with np.errstate(invalid='ignore', divide='ignore'):
                ratio = np.where(base_k > 0, (new_k / base_k) ** 4, 1.0)
            out['LongWave'] = original['LongWave'].to_numpy(dtype=float) * ratio
        if 'SoilTemp' in out.columns:
            out['SoilTemp'] = original['SoilTemp'].to_numpy(dtype=float) + warming
        return out
