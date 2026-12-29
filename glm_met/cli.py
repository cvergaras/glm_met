import argparse
import json
import os
import sys
from datetime import date

from .core import finalize, write_met_csv
from .parser import (
    extract_lat_lon_from_nml,
    extract_lw_type_from_nml,
    extract_start_stop_from_nml,
    extract_timezone_from_nml,
)
from .sources import get_source

SUBCOMMANDS = ('fetch', 'gee-logout', 'profile', 'futures')


def build_parser():
    parser = argparse.ArgumentParser(
        prog='glm-met',
        description="Build a GLM meteorological forcing file (met.csv) from "
                    "Open-Meteo (default, no account needed), SILO, BARRA-C2 or "
                    "Google Earth Engine")
    sub = parser.add_subparsers(dest='command')

    fetch = sub.add_parser('fetch', help='Fetch data and write met.csv (default command)')
    fetch.add_argument('nml_file', help='Path to glm3.nml file')
    fetch.add_argument('--source',
                       choices=['openmeteo', 'silo', 'barra', 'barra-silo', 'gee'],
                       default=None,
                       help='Data source (default: openmeteo). For Australia, '
                            'barra-silo is recommended: BARRA-C2 hourly data with '
                            'gauge-based SILO rain and snow totals')
    fetch.add_argument('--start', help='Start date (YYYY-MM-DD); default from nml')
    fetch.add_argument('--end', help='End date (YYYY-MM-DD); default from nml')
    fetch.add_argument('--output', default='met.csv', help='Output CSV file')
    fetch.add_argument('--rain-units', choices=['m/day', 'mm/day', 'mm/hour'],
                       default='m/day', help="Rain/Snow units (GLM default: m/day)")
    fetch.add_argument('--snow-units', choices=['depth', 'water-equivalent'],
                       help='Snow as fresh-snow depth, which is what GLM reads '
                            '(default for barra-silo), or as water equivalent '
                            '(default for the other sources)')
    fetch.add_argument('--model', choices=['best_match', 'era5_land', 'era5'],
                       default='best_match', help='Open-Meteo reanalysis model')
    fetch.add_argument('--email',
                       help='Email address for SILO (or set GLM_MET_SILO_EMAIL)')
    fetch.add_argument('--project',
                       help='Google Cloud project ID (gee source; implies --source gee)')
    fetch.add_argument('--keep-cloud', action='store_true',
                       help='Also write a Cloud (fraction) column')
    fetch.add_argument('--plot', nargs='?', const='', metavar='PNG',
                       help='Save a raw-vs-SILO-vs-adjusted comparison plot '
                            '(silo source; default name derived from --output)')

    projection = fetch.add_argument_group(
        'climate projections',
        'Used when the requested period runs past the end of the observed '
        'record. The projected part repeats a recent observed water year, '
        'scaled by CMIP6-derived monthly change factors.')
    projection.add_argument('--projection', choices=['auto', 'off', 'force'],
                            default='auto',
                            help="Extend past the observed record (default: auto, "
                                 "which splices only when the period requires it)")
    projection.add_argument('--projection-method', choices=['delta', 'narclim'],
                            default='delta',
                            help="delta (default): rescale observed years with "
                                 "monthly change factors. narclim: use NARCliM2.0 "
                                 "regional climate model hourly output, "
                                 "bias-corrected against the observations "
                                 "(Australia; first run downloads ~700 files)")
    projection.add_argument('--narclim-domain',
                            choices=['auto', 'SEAus-04', 'AUS-18'], default='auto',
                            help="NARCliM2.0 grid: the 4 km south-east Australia "
                                 "grid where it reaches, else the 18 km "
                                 "Australasian grid (default: auto)")
    projection.add_argument('--scenario', choices=['ssp126', 'ssp245', 'ssp370'],
                            default='ssp245', help='Emissions scenario (default: ssp245)')
    projection.add_argument('--warming-level', type=float, default=2.0,
                            choices=[1.5, 2.0, 3.0, 4.0],
                            help='Global warming level to target (default: 2.0)')
    projection.add_argument('--period', type=int, choices=[2050, 2085],
                            help='Target a time slice instead of a warming level')
    projection.add_argument('--case', choices=['median', 'dry', 'wet'],
                            default='median',
                            help='Climate Futures case (default: median, the '
                                 'maximum-consensus projection)')
    projection.add_argument('--climate-model', metavar='NAME',
                            help='Pin a specific ensemble member, overriding --case '
                                 '(distinct from --model, which picks the reanalysis)')
    projection.add_argument('--factors', metavar='CSV',
                            help='Change-factor table to use instead of the '
                                 'bundled indicative one')
    projection.add_argument('--baseline-strategy', choices=['cycle', 'repeat-year'],
                            default='cycle',
                            help="How the projected period is built: cycle many "
                                 "detrended observed water years (default), "
                                 "preserving interannual variability, drought "
                                 "sequences and extremes; or repeat a single "
                                 "water year, which gives a stabilised climate "
                                 "with no year-to-year variation at all")
    projection.add_argument('--cycle-years', type=int, default=30, metavar='N',
                            help='Water years to cycle (default: 30; '
                                 '--baseline-strategy cycle only)')
    projection.add_argument('--repeat-year', type=int, metavar='YYYY',
                            help='Water year to repeat (default: the last complete one; '
                                 '--baseline-strategy repeat-year only)')
    projection.add_argument('--water-year-start', metavar='MM-DD',
                            help='Water-year boundary (default: 07-01 in the south, '
                                 '10-01 north of the Tropic of Capricorn)')
    projection.add_argument('--seam-blend-days', type=float, default=5.0,
                            help='Days over which to ramp out the wrap between '
                                 'repeated years (default: 5; 0 disables)')
    projection.add_argument('--window-mode', choices=['interpolate', 'step'],
                            default='interpolate',
                            help='Ramp change factors in over time (default) or '
                                 'apply them at full strength immediately')
    projection.add_argument('--no-rereference', action='store_true',
                            help='Do not correct for warming already realised since '
                                 '1985-2014 (this will overstate the change)')
    projection.add_argument('--allow-extrapolation', action='store_true',
                            help='Permit end dates past 2100 by holding the terminal '
                                 'climate constant')

    sub.add_parser('gee-logout', help='Delete stored Earth Engine credentials')

    futures = sub.add_parser(
        'futures',
        help='Show the Climate Futures matrix and the model behind each case')
    futures.add_argument('nml_file', nargs='?', help='Path to glm3.nml (for lat/lon)')
    futures.add_argument('--lat', type=float, help='Latitude (overrides nml)')
    futures.add_argument('--lon', type=float, help='Longitude (overrides nml)')
    futures.add_argument('--scenario', choices=['ssp126', 'ssp245', 'ssp370'],
                         default='ssp245')
    futures.add_argument('--warming-level', type=float, default=2.0,
                         choices=[1.5, 2.0, 3.0, 4.0])
    futures.add_argument('--period', type=int, choices=[2050, 2085])
    futures.add_argument('--factors', metavar='CSV')
    futures.add_argument('--narclim', action='store_true',
                         help='Rank the ten NARCliM2.0 runs at this site instead '
                              'of using a change-factor table')
    futures.add_argument('--narclim-domain',
                         choices=['auto', 'SEAus-04', 'AUS-18'], default='auto')

    profile = sub.add_parser(
        'profile',
        help='Sample Benz et al. (2024) subsurface temperature layers at a point '
             '(aquifer/groundwater initial conditions, not GLM met forcing)')
    profile.add_argument('nml_file', nargs='?',
                         help='Path to glm3.nml (provides lat/lon; optional if '
                              '--lat/--lon given)')
    profile.add_argument('--lat', type=float, help='Latitude (overrides nml)')
    profile.add_argument('--lon', type=float, help='Longitude (overrides nml)')
    from .subsurface import LAYERS
    profile.add_argument('--layers', nargs='+', choices=sorted(LAYERS),
                         help='Which layers to fetch (default: all)')
    profile.add_argument('--cache-dir',
                         help='Directory to cache downloaded TIFFs '
                              '(default: ~/.cache/glm_met/benz-subsurface-temp)')
    profile.add_argument('--output', help='Write results to this CSV')

    return parser


def run_fetch(args):
    source_name = args.source
    if source_name is None:
        if args.project:
            print("[INFO] --project given: using the gee source "
                  "(use --source to choose explicitly)")
            source_name = 'gee'
        else:
            source_name = 'openmeteo'

    email = args.email or os.environ.get('GLM_MET_SILO_EMAIL')
    if source_name in ('silo', 'barra-silo') and not email:
        raise SystemExit("[ERROR] SILO needs an email address: "
                         "pass --email or set GLM_MET_SILO_EMAIL")

    lat, lon = extract_lat_lon_from_nml(args.nml_file)
    tz_offset = extract_timezone_from_nml(args.nml_file)

    start, end = args.start, args.end
    if not start or not end:
        start_nml, stop_nml = extract_start_stop_from_nml(args.nml_file)
        start = start or start_nml.split()[0]
        end = end or stop_nml.split()[0]
    print(f"[INFO] Site: lat={lat}, lon={lon}, UTC{tz_offset:+g} | "
          f"{start} to {end} | source: {source_name}")

    lw_type = extract_lw_type_from_nml(args.nml_file)
    if lw_type and lw_type != 'LW_IN':
        print(f"[WARN] nml has lw_type = '{lw_type}' but this file provides "
              "incoming longwave (LongWave, W/m2). Set lw_type = 'LW_IN'.")

    source = get_source(source_name, model=args.model, email=email,
                        project=args.project)
    source, projection_meta = _maybe_project(source, args, lat, lon, end)
    df = source.fetch(lat, lon, start, end, tz_offset)
    snow_units = args.snow_units or ('depth' if source_name == 'barra-silo'
                                     else 'water-equivalent')
    df = finalize(df, rain_units=args.rain_units, keep_cloud=args.keep_cloud,
                  snow_units=snow_units)
    write_met_csv(df, args.output, timestep=source.timestep)
    print(f"[INFO] Saved {len(df)} rows to {args.output}")
    if projection_meta:
        if projection_meta.get('method') == 'narclim':
            projection_meta['narclim'] = getattr(source, 'provenance', {})
        projection_meta['snow_units'] = snow_units
        _write_provenance(args, df, lat, lon, source_name, projection_meta)

    if args.plot is not None:
        comparison = getattr(source, 'comparison', None)
        if comparison is None:
            print("[WARN] --plot is only available for --source silo")
        else:
            from .plots import plot_silo_comparison
            plot_path = args.plot or (os.path.splitext(args.output)[0]
                                      + '_silo_comparison.png')
            plot_silo_comparison(comparison['base'], comparison['daily'],
                                 comparison['adjusted'], plot_path)


def source_name_of(source):
    return getattr(source, 'name', None) or type(source).__name__


def _maybe_project(source, args, lat, lon, end):
    """Wrap the source in a ProjectionSource if the period runs past observations.

    Returns (source, provenance) where provenance is None when the run is
    entirely historical.
    """
    if getattr(args, 'projection', 'auto') == 'off':
        return source, None

    from .climate.futures import region_for, select_factors
    from .sources.projection import ProjectionSource

    available_until = getattr(source, 'available_until', None)
    if available_until is None:
        # Duck-typed source that predates available_until(); it cannot report
        # where its observations stop, so there is no basis for splicing.
        if args.projection == 'force':
            raise SystemExit(
                f"[ERROR] Source {source_name_of(source)!r} cannot report how far "
                "its observations run, so --projection force has nothing to splice "
                "onto.")
        return source, None

    available = available_until()
    needs_projection = date.fromisoformat(str(end)[:10]) > available
    if not needs_projection and args.projection != 'force':
        return source, None

    if getattr(args, 'projection_method', 'delta') == 'narclim':
        return _narclim_projection(source, args, lat, lon, available)

    warming_level = None if args.period else args.warming_level
    region = region_for(lat, lon)
    member, ensemble = select_factors(
        args.scenario, case=args.case, warming_level=warming_level,
        period=args.period, region=region, path=args.factors,
        model=args.climate_model)

    print(f"[INFO] Projection: scenario={args.scenario} "
          f"{'period=' + str(args.period) if args.period else 'GWL=' + str(warming_level)}"
          f" case={args.case} region={region}")
    print(f"[INFO] Representative model: {member.model} "
          f"({member.delta_temp:+.2f} degC, {member.rain_pct:+.1f}% rain, "
          f"{member.cell[0]} / {member.cell[1]})")
    if ensemble.meta.get('indicative'):
        print("[WARN] These are INDICATIVE change factors spanning published "
              "national ranges, not per-model CMIP6 output. Supply real factors "
              "with --factors for production work.")

    wrapped = ProjectionSource(
        source, member, ensemble,
        water_year_start=args.water_year_start,
        repeat_year=args.repeat_year,
        seam_blend_days=args.seam_blend_days,
        window_mode=args.window_mode,
        allow_extrapolation=args.allow_extrapolation,
        rereference=not args.no_rereference,
        strategy=args.baseline_strategy,
        cycle_years=args.cycle_years)
    provenance = {
        'scenario': args.scenario,
        'warming_level': warming_level,
        'period': args.period,
        'case': args.case,
        'representative_model': member.model,
        'temperature_class': member.cell[0],
        'rainfall_class': member.cell[1],
        'annual_delta_temp_degC': round(member.delta_temp, 3),
        'annual_rain_change_pct': round(member.rain_pct, 2),
        'region': region,
        'factor_source': ensemble.meta.get('source'),
        'factors_are_indicative': bool(ensemble.meta.get('indicative')),
        'observations_end': available.isoformat(),
        'window_mode': args.window_mode,
        'baseline_strategy': args.baseline_strategy,
        'rereferenced': not args.no_rereference,
        'allow_extrapolation': bool(args.allow_extrapolation),
    }
    return wrapped, provenance


def _narclim_projection(source, args, lat, lon, available):
    """Continue the observations with bias-corrected NARCliM2.0 output.

    The member is chosen at the site's own grid cell: the Climate Futures
    matrix is built from the ten NARCliM runs' monthly temperature and rain
    change, unless --climate-model pins one.
    """
    from .climate.deltas import PERIOD_CENTRES
    from .sources.narclim import (NarclimProjectionSource, locate,
                                  narclim_ensemble, parse_member)

    window = PERIOD_CENTRES[args.period] if args.period else PERIOD_CENTRES[2085]
    print("[INFO] Projection method: NARCliM2.0 (transient regional climate "
          "model run, bias-corrected). --warming-level does not apply; members "
          f"are ranked on {window[0]}-{window[1]} change vs 1985-2014.")
    cell = locate(lat, lon, args.narclim_domain)

    ensemble, member = None, None
    if args.climate_model:
        gcm, rcm = parse_member(args.climate_model)
        case = 'pinned'
    else:
        ensemble = narclim_ensemble(cell, args.scenario, window=window)
        print(ensemble.describe())
        member = ensemble.select(args.case)
        gcm, rcm = parse_member(member.model)
        case = args.case
    print(f"[INFO] NARCliM2.0 member: {gcm} / {rcm} ({case})")

    wrapped = NarclimProjectionSource(
        source, gcm, rcm, args.scenario, domain=cell.domain,
        seam_blend_days=args.seam_blend_days, diagnostic_window=window)
    provenance = {
        'method': 'narclim',
        'scenario': args.scenario,
        'case': case,
        'representative_model': f"{gcm}/{rcm}",
        'ranking_window': list(window),
        'observations_end': available.isoformat(),
    }
    if member is not None:
        provenance.update({
            'temperature_class': member.cell[0],
            'rainfall_class': member.cell[1],
            'annual_delta_temp_degC': round(member.delta_temp, 3),
            'annual_rain_change_pct': round(member.rain_pct, 2),
            'ensemble': [{'member': m.model,
                          'delta_temp_degC': round(m.delta_temp, 3),
                          'rain_change_pct': round(m.rain_pct, 2)}
                         for m in ensemble.members],
        })
    return wrapped, provenance


def _write_provenance(args, df, lat, lon, source_name, projection_meta):
    """Record how the projected part of the file was made.

    A met file that silently mixes observations with synthesised future data is
    the main hazard here, so everything needed to interpret or reproduce it is
    written alongside.
    """
    path = os.path.splitext(args.output)[0] + '.provenance.json'
    if projection_meta.get('method') == 'narclim':
        payload = _narclim_provenance(args, df, lat, lon, source_name,
                                      projection_meta)
        with open(path, 'w') as handle:
            json.dump(payload, handle, indent=2)
        print(f"[INFO] Wrote provenance to {path}")
        return
    payload = {
        'output': os.path.basename(args.output),
        'generated_by': 'glm_met',
        'site': {'latitude': lat, 'longitude': lon},
        'baseline_source': source_name,
        'rows': int(len(df)),
        'time_range': [str(df['time'].iloc[0]), str(df['time'].iloc[-1])],
        'projection': projection_meta,
        'method': ('Delta change: a recent observed water year is repeated and '
                   'scaled by monthly CMIP6-derived change factors.'),
        'limitations': [
            ('The projected period repeats a single observed water year, so it '
             'contains NO interannual variability: no multi-year droughts, no '
             'progressive evaporative concentration or salinity carry-over, no '
             'wet/dry sequencing, and only the extremes that one year happened '
             'to contain. That year\'s own seasonal anomalies also become '
             'permanent features of every projected year.')
            if projection_meta.get('baseline_strategy') == 'repeat-year' else
            ('The projected period cycles observed water years, so interannual '
             'variability and extremes come from the observed record. The cycle '
             'repeats with a fixed period, so droughts longer than the cycle '
             'are not represented.'),
            'Delta change shifts the mean and leaves variability stationary, so '
            'droughts and heatwaves are understated.',
        ],
    }
    if projection_meta.get('rereferenced'):
        payload['limitations'].append(
            'Change factors are relative to 1985-2014 and were re-referenced to '
            'the repeated year, so warming already realised is not counted twice.')
    else:
        payload['limitations'].append(
            'Re-referencing was DISABLED, so the published 1985-2014 change '
            'factors were applied to a recent year. This double-counts the '
            'warming already realised and overstates the projected change.')
    if projection_meta.get('allow_extrapolation'):
        payload['extrapolated_beyond'] = 2100
        payload['limitations'].append(
            'Part of this run is past 2100, where CMIP6 projections stop. The '
            'terminal climate is held constant, which understates warming.')
    with open(path, 'w') as handle:
        json.dump(payload, handle, indent=2)
    print(f"[INFO] Wrote provenance to {path}")


def _narclim_provenance(args, df, lat, lon, source_name, projection_meta):
    return {
        'output': os.path.basename(args.output),
        'generated_by': 'glm_met',
        'site': {'latitude': lat, 'longitude': lon},
        'baseline_source': source_name,
        'rows': int(len(df)),
        'time_range': [str(df['time'].iloc[0]), str(df['time'].iloc[-1])],
        'projection': projection_meta,
        'method': ('Observations to the end of the record, then NARCliM2.0 '
                   'hourly regional climate model output (NSW Government, CC BY '
                   '4.0; doi:10.25914/ysxb-rt43) for the selected member, '
                   'bias-corrected against the same observational source over '
                   '1985-2014 by quantile delta mapping, which keeps the '
                   "model's projected change at every quantile."),
        'limitations': [
            'Bias correction is univariate: each variable is corrected on its '
            'own, so the joint distribution of e.g. temperature and humidity '
            'is the model\'s, not the observed one.',
            'The correction assumes the model\'s bias over 1985-2014 holds in '
            'the future.',
            'One member is one realisation: its decade-to-decade variability '
            'is one possible sequence, not a forecast. Run the dry and wet '
            'cases, or several members, to see the spread.',
            'The model value is for a whole grid cell (about 18 km on AUS-18, '
            '4 km on SEAus-04), not the lake surface.',
            'SoilTemp is AirTemp plus the observed mean soil-air offset for '
            'that month and hour; NARCliM2.0 publishes no hourly soil '
            'temperature.',
            'Snow in the projected part is the corrected precipitation split by '
            'wet-bulb temperature (zero where the observations average under '
            '1 mm water equivalent a year). Gauges under-catch snow, so totals '
            'at snowy sites may be low.',
            'Rain is NARCliM2.0\'s hourly precipitation rate ("time: point"), '
            'not an hourly accumulation.',
            'NARCliM2.0 radiation is stamped HH:30 as a mean over [HH, HH+1) '
            'but, checked against the sun, is centred on HH:00; ShortWave and '
            'LongWave are re-centred by averaging adjacent hours, which '
            'slightly smooths them.',
        ],
    }


def run_futures(args):
    """Print the Climate Futures matrix for a site."""
    from .climate.futures import ClimateFutures, region_for
    lat, lon = args.lat, args.lon
    if (lat is None or lon is None) and args.nml_file:
        nml_lat, nml_lon = extract_lat_lon_from_nml(args.nml_file)
        lat = lat if lat is not None else nml_lat
        lon = lon if lon is not None else nml_lon
    if lat is None:
        raise SystemExit("[ERROR] Give either an nml_file or --lat/--lon")
    if args.narclim:
        from .climate.deltas import PERIOD_CENTRES
        from .sources.narclim import locate, narclim_ensemble
        window = PERIOD_CENTRES[args.period] if args.period else PERIOD_CENTRES[2085]
        cell = locate(lat, lon, args.narclim_domain)
        print(narclim_ensemble(cell, args.scenario, window=window).describe())
        return
    region = region_for(lat, lon)
    warming_level = None if args.period else args.warming_level
    ensemble = ClimateFutures.load(args.scenario, warming_level=warming_level,
                                   period=args.period, region=region,
                                   path=args.factors)
    print(ensemble.describe())


def run_profile(args):
    lat, lon = args.lat, args.lon
    if lat is None or lon is None:
        if not args.nml_file:
            raise SystemExit("[ERROR] Give either an nml_file or both --lat and --lon")
        nml_lat, nml_lon = extract_lat_lon_from_nml(args.nml_file)
        lat = lat if lat is not None else nml_lat
        lon = lon if lon is not None else nml_lon

    from .subsurface import fetch_benz_layers
    print(f"[INFO] Site: lat={lat}, lon={lon} | Benz et al. (2024) subsurface temperature")
    results = fetch_benz_layers(lat, lon, layers=args.layers, cache_dir=args.cache_dir)

    for key, r in results.items():
        value = f"{r['value']:.2f}" if r['value'] is not None else 'no data'
        print(f"[INFO] {key:>15s}: {value} {r['unit']}  ({r['description']})")

    if args.output:
        import csv
        with open(args.output, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['layer', 'value_degC', 'unit', 'description', 'source_file'])
            for key, r in results.items():
                writer.writerow([key, r['value'], r['unit'], r['description'],
                                 r['source_file']])
        print(f"[INFO] Saved {args.output}")


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    # Back-compat: `glm-met glm3.nml ...` still works without the subcommand.
    if argv and argv[0] not in SUBCOMMANDS and argv[0] not in ('-h', '--help'):
        argv.insert(0, 'fetch')

    args = build_parser().parse_args(argv)
    if args.command == 'gee-logout':
        from .sources.gee import clear_ee_credentials
        clear_ee_credentials()
        print("[INFO] Earth Engine credentials removed")
    elif args.command == 'fetch':
        run_fetch(args)
    elif args.command == 'profile':
        run_profile(args)
    elif args.command == 'futures':
        run_futures(args)
    else:
        build_parser().print_help()


if __name__ == '__main__':
    main()
