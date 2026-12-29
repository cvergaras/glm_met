"""The Climate Futures framework: choosing a wet, median or dry projection.

A climate projection is not a single number. Models disagree, most sharply on
rainfall, and for a lake that disagreement is the whole question -- warming
with drying and warming with wetting produce opposite answers for water
balance and salinity.

CSIRO and the Bureau handle this with the Climate Futures framework: sort the
ensemble into a matrix of temperature change against rainfall change, then name
representative cases. The maximum-consensus case is the cell holding the most
models, chosen on agreement alone. Best and worst cases are chosen on impact
and often sit in sparsely populated cells.

One rule governs everything here: a case resolves to a single *model*, never a
blend. Averaging the 10th percentile of rainfall with the 50th of radiation
produces a climate no model generated and that may be physically impossible --
in southern Australia drying arrives together with more sunshine and higher
evaporative demand, and blending severs that link. CSIRO call this internal
consistency, and it is why the framework selects one member rather than
averaging.
"""

import os
import warnings

import numpy as np
import pandas as pd

from .deltas import VARIABLE_MODES, ChangeFactors

DATA_DIR = os.path.join(os.path.dirname(__file__), 'data')
BUNDLED_FACTORS = os.path.join(DATA_DIR, 'cmip6_change_factors.csv')

# Rainfall change bands (% change), following the Climate Futures categories.
RAINFALL_BANDS = [
    (-np.inf, -15.0, 'Much Drier'),
    (-15.0, -5.0, 'Drier'),
    (-5.0, 5.0, 'Little Change'),
    (5.0, 15.0, 'Wetter'),
    (15.0, np.inf, 'Much Wetter'),
]

# Temperature change bands (degC).
TEMPERATURE_BANDS = [
    (-np.inf, 0.5, 'Slightly Warmer'),
    (0.5, 1.5, 'Warmer'),
    (1.5, 3.0, 'Hotter'),
    (3.0, np.inf, 'Much Hotter'),
]

CASES = ('median', 'dry', 'wet', 'ensemble')

# Rainfall responses differ in sign between the winter-rainfall south and the
# monsoonal north, so factors are held per broad region rather than nationally.
REGION_SPLIT_LAT = -26.0

# The change factors are derived from Australian downscaled projections
# (BARPA-R, CCAM, NARCliM2.0), so they mean nothing outside their domain.
AUSTRALIA_LAT_RANGE = (-44.5, -9.0)
AUSTRALIA_LON_RANGE = (111.5, 154.5)


def region_for(lat, lon=None):
    """Broad rainfall region for a site, refusing anything outside Australia.

    Southern Australia has a robust cool-season drying signal and the north is
    monsoon-dominated, so the two are held separately. A site outside Australia
    has no applicable factors at all.
    """
    if lon is not None and not (
            AUSTRALIA_LAT_RANGE[0] <= lat <= AUSTRALIA_LAT_RANGE[1]
            and AUSTRALIA_LON_RANGE[0] <= lon <= AUSTRALIA_LON_RANGE[1]):
        raise SystemExit(
            f"[ERROR] Climate projections cover Australia only "
            f"(lat {AUSTRALIA_LAT_RANGE}, lon {AUSTRALIA_LON_RANGE}); got "
            f"lat={lat}, lon={lon}. The change factors come from Australian "
            "downscaled CMIP6 projections and do not apply elsewhere. Use "
            "--projection off, or supply your own factors with --factors.")
    return 'northern' if lat > REGION_SPLIT_LAT else 'southern'


def _band(value, bands):
    for low, high, label in bands:
        if low <= value < high:
            return label
    return bands[-1][2]


class EnsembleMember:
    """One model's change factors, with the summary statistics used to classify it."""

    def __init__(self, model, factors):
        self.model = model
        self.factors = factors
        self.delta_temp = float(factors.table['AirTemp'].mean()) \
            if 'AirTemp' in factors.table else 0.0
        self.rain_pct = (float(factors.table['Rain'].mean()) - 1.0) * 100.0 \
            if 'Rain' in factors.table else 0.0

    @property
    def temperature_class(self):
        return _band(self.delta_temp, TEMPERATURE_BANDS)

    @property
    def rainfall_class(self):
        return _band(self.rain_pct, RAINFALL_BANDS)

    @property
    def cell(self):
        return (self.temperature_class, self.rainfall_class)

    def __repr__(self):
        return (f"<{self.model}: {self.delta_temp:+.2f} degC, "
                f"{self.rain_pct:+.1f}% rain, {self.cell[0]}-{self.cell[1]}>")


class ClimateFutures:
    """An ensemble sorted into the Climate Futures matrix."""

    def __init__(self, members, meta=None):
        if not members:
            raise ValueError("Climate Futures needs at least one ensemble member")
        self.members = list(members)
        self.meta = dict(meta or {})

    @classmethod
    def load(cls, scenario, warming_level=None, period=None, region=None,
             path=None):
        """Load an ensemble from a long change-factor table."""
        source = path or BUNDLED_FACTORS
        if not os.path.exists(source):
            raise SystemExit(
                f"[ERROR] No change-factor table found at {source}. "
                "Supply one with --factors.")
        if (warming_level is None) == (period is None):
            raise SystemExit(
                "[ERROR] Give exactly one of a warming level or a time slice "
                f"(got warming_level={warming_level!r}, period={period!r})")

        table = pd.read_csv(source, comment='#')
        for column in ('scenario', 'model', 'month', 'variable', 'value'):
            if column not in table.columns:
                raise SystemExit(f"[ERROR] Change-factor table {source} is "
                                 f"missing a {column!r} column")

        subset = table[table['scenario'].str.lower() == str(scenario).lower()]
        if subset.empty:
            available = sorted(table['scenario'].unique())
            raise SystemExit(f"[ERROR] Scenario {scenario!r} is not in {source}; "
                             f"available: {available}")

        # Selection is strict. Falling through to an unfiltered table would
        # average across warming levels and return a plausible-looking number
        # that corresponds to no window at all.
        if warming_level is not None:
            if 'warming_level' not in subset.columns:
                raise SystemExit(f"[ERROR] {source} has no 'warming_level' column")
            levels = pd.to_numeric(subset['warming_level'], errors='coerce')
            subset = subset[np.isclose(levels.fillna(-999), float(warming_level))]
            if subset.empty:
                reachable = sorted(pd.to_numeric(
                    table[table['scenario'].str.lower() == str(scenario).lower()]
                    ['warming_level'], errors='coerce').dropna().unique())
                raise SystemExit(
                    f"[ERROR] Scenario {scenario!r} has no factors for a warming "
                    f"level of {warming_level} degC; it reaches {reachable}. "
                    "A pathway that never reaches a warming level cannot be "
                    "projected to it.")
        else:
            if 'period' not in subset.columns:
                raise SystemExit(f"[ERROR] {source} has no 'period' column, so "
                                 f"--period {period} cannot be honoured")
            periods = pd.to_numeric(subset['period'], errors='coerce')
            subset = subset[periods.fillna(-999).astype(int) == int(period)]
            if subset.empty:
                available = sorted(pd.to_numeric(
                    table['period'], errors='coerce').dropna().astype(int).unique())
                raise SystemExit(
                    f"[ERROR] No factors for period {period} under {scenario!r}; "
                    f"available: {available}")

        if region is not None and 'region' in subset.columns:
            match = subset[subset['region'].str.lower() == str(region).lower()]
            if match.empty:
                available = sorted(subset['region'].unique())
                raise SystemExit(f"[ERROR] No factors for region {region!r}; "
                                 f"available: {available}")
            subset = match

        members = []
        for model, rows in subset.groupby('model'):
            members.append(EnsembleMember(
                model, ChangeFactors.from_long(rows, meta={
                    'model': model, 'scenario': scenario,
                    'warming_level': warming_level, 'period': period,
                    'region': region, 'source': source})))
        indicative = bool(subset.get('indicative', pd.Series([False])).any())
        return cls(members, meta={'scenario': scenario,
                                  'warming_level': warming_level,
                                  'period': period, 'region': region,
                                  'source': source, 'indicative': indicative})

    def matrix(self):
        """Model counts per (temperature class, rainfall class) cell."""
        counts = {}
        for member in self.members:
            counts.setdefault(member.cell, []).append(member.model)
        return counts

    def _representative(self, candidates):
        """The member nearest the group's centre, in standardised change space.

        Mirrors the multivariate ranking the Representative Model Wizard uses:
        once a cell is chosen, take the model closest to its mean rather than
        an arbitrary one.
        """
        temps = np.array([m.delta_temp for m in self.members], dtype=float)
        rains = np.array([m.rain_pct for m in self.members], dtype=float)
        temp_scale = temps.std() or 1.0
        rain_scale = rains.std() or 1.0
        centre_t = np.mean([m.delta_temp for m in candidates])
        centre_r = np.mean([m.rain_pct for m in candidates])
        return min(candidates, key=lambda m: (
            ((m.delta_temp - centre_t) / temp_scale) ** 2
            + ((m.rain_pct - centre_r) / rain_scale) ** 2))

    def select(self, case):
        """Return the EnsembleMember representing the requested case."""
        case = str(case).lower()
        if case not in CASES:
            raise ValueError(f"Unknown case {case!r}; choose from {list(CASES)}")
        if case == 'ensemble':
            raise ValueError("case='ensemble' iterates all members; "
                             "use ClimateFutures.members")

        if case == 'median':
            counts = self.matrix()
            temps = np.array([m.delta_temp for m in self.members], dtype=float)
            rains = np.array([m.rain_pct for m in self.members], dtype=float)
            temp_scale = temps.std() or 1.0
            rain_scale = rains.std() or 1.0

            def cell_distance(cell):
                # Tie-break equally populated cells by closeness to the
                # ensemble centre, so 'most agreement' resolves to the most
                # central future rather than to whichever label sorts last.
                group = [m for m in self.members if m.cell == cell]
                return (((np.mean([m.delta_temp for m in group]) - temps.mean())
                         / temp_scale) ** 2
                        + ((np.mean([m.rain_pct for m in group]) - rains.mean())
                           / rain_scale) ** 2)

            best_cell = min(counts, key=lambda cell: (-len(counts[cell]),
                                                      cell_distance(cell)))
            candidates = [m for m in self.members if m.cell == best_cell]
            return self._representative(candidates)

        # Worst and best are impact-led. For a lake the adverse direction is
        # hotter and drier: stronger stratification, more evaporative
        # concentration, a tighter water balance.
        temps = np.array([m.delta_temp for m in self.members], dtype=float)
        rains = np.array([m.rain_pct for m in self.members], dtype=float)
        temp_scale = temps.std() or 1.0
        rain_scale = rains.std() or 1.0

        def severity(member):
            return ((member.delta_temp - temps.mean()) / temp_scale
                    - (member.rain_pct - rains.mean()) / rain_scale)

        target = max(self.members, key=severity) if case == 'dry' \
            else min(self.members, key=severity)
        # Take the representative of the target's whole cell rather than the
        # single extreme member, so the choice is not driven by one outlier.
        candidates = [m for m in self.members if m.cell == target.cell]
        return self._representative(candidates)

    def describe(self):
        """Human-readable matrix plus the model backing each key case."""
        lines = []
        meta = self.meta
        lines.append(f"Climate Futures  scenario={meta.get('scenario')}  "
                     f"warming_level={meta.get('warming_level')}  "
                     f"period={meta.get('period')}  region={meta.get('region')}")
        if meta.get('indicative'):
            lines.append("  [WARN] indicative change factors -- not model-specific; "
                         "supply real factors with --factors for production runs")
        lines.append(f"  {len(self.members)} ensemble members")
        lines.append("")
        counts = self.matrix()
        rain_labels = [b[2] for b in RAINFALL_BANDS]
        temp_labels = [b[2] for b in TEMPERATURE_BANDS]
        header = f"  {'':<16}" + ''.join(f"{label:>15}" for label in rain_labels)
        lines.append(header)
        for temp_label in temp_labels:
            row = f"  {temp_label:<16}"
            for rain_label in rain_labels:
                models = counts.get((temp_label, rain_label), [])
                row += f"{len(models) or '.':>15}"
            lines.append(row)
        lines.append("")
        for case in ('dry', 'median', 'wet'):
            member = self.select(case)
            lines.append(f"  {case:>6}: {member.model:<24} "
                         f"{member.delta_temp:+.2f} degC  "
                         f"{member.rain_pct:+.1f}% rain  "
                         f"[{member.cell[0]} / {member.cell[1]}]")
        return '\n'.join(lines)


def select_factors(scenario, case='median', warming_level=None, period=None,
                   region=None, path=None, model=None):
    """Resolve a case (or an explicit model) to that model's ChangeFactors."""
    ensemble = ClimateFutures.load(scenario, warming_level=warming_level,
                                   period=period, region=region, path=path)
    if model is not None:
        for member in ensemble.members:
            if member.model.lower() == str(model).lower():
                return member, ensemble
        raise SystemExit(f"[ERROR] Model {model!r} not in the ensemble; "
                         f"available: {[m.model for m in ensemble.members]}")
    if ensemble.meta.get('indicative'):
        warnings.warn(
            "Using indicative change factors: these span published national "
            "ranges but are not model-specific. Supply real per-model factors "
            "with --factors for production runs.", stacklevel=2)
    return ensemble.select(case), ensemble
