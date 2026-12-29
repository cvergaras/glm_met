"""Point extraction from Benz et al. (2024) subsurface temperature rasters.

Benz, S.A. et al. "Global groundwater warming due to climate change",
Nature Geoscience (2024), https://doi.org/10.1038/s41561-024-01453-x.
Data and code: https://doi.org/10.5683/SP3/GE4VEQ (Borealis / Scholars Portal
Dataverse). Interactive viewer: https://susanneabenz.users.earthengine.app/
view/subsurface-temperature-profiles

The dataset does not publish a continuous depth profile; it publishes global
~5 km rasters (EPSG:4326, GeoTIFF) of mean/max temperature at a handful of
fixed reference depths for 2020 (with future-scenario counterparts for 2100,
not included here). This module downloads the whole raster for each
requested layer (~50-65 MB, cached locally) and samples the single pixel
nearest a point -- no partial/streaming reads, matching the "just download
the TIFF" phase-1 scope. A from-first-principles depth profile (the periodic
heat-conduction model the app itself uses) is not implemented here yet.
"""
import os
import time

import numpy as np
import requests

BOREALIS_DATAFILE_URL = "https://borealisdata.ca/api/access/datafile/{file_id}"

DEFAULT_CACHE_DIR = os.path.join(
    os.path.expanduser('~'), '.cache', 'glm_met', 'benz-subsurface-temp'
)

# 2020 layers from Benz et al. (2024), Borealis DOI 10.5683/SP3/GE4VEQ.
# (borealis file id, filename, description, units)
LAYERS = {
    'gwtable_mean': (
        482702, 'Temp_2020_GWTable.tif',
        'Mean annual temperature at the depth of the groundwater table (2020)', 'degC'),
    'depth5m_mean': (
        482629, 'Temp_2020_5m.tif',
        'Mean annual temperature at 5 m below ground (2020)', 'degC'),
    'depth30m_mean': (
        482707, 'Temp_2020_30m.tif',
        'Mean annual temperature at 30 m below ground (2020)', 'degC'),
    'gwtable_max': (
        482704, 'MaxTemp_2020_GWTable.tif',
        'Maximum monthly temperature at the groundwater table (2020)', 'degC'),
    'inflpoint_max': (
        482623, 'MaxTemp_2020_inflpoint.tif',
        'Maximum monthly temperature at the thermal-gradient inflection point (2020)',
        'degC'),
}


def _download(file_id, filename, cache_dir, retries=3):
    os.makedirs(cache_dir, exist_ok=True)
    path = os.path.join(cache_dir, filename)
    if os.path.exists(path) and os.path.getsize(path) > 0:
        return path

    url = BOREALIS_DATAFILE_URL.format(file_id=file_id)
    for attempt in range(retries):
        try:
            resp = requests.get(url, stream=True, timeout=300)
        except requests.ConnectionError as e:
            if attempt == retries - 1:
                raise SystemExit(f"[ERROR] Could not reach Borealis Dataverse: {e}")
            time.sleep(2 ** attempt)
            continue
        if not resp.ok:
            if attempt == retries - 1:
                raise SystemExit(
                    f"[ERROR] Download failed for {filename}: HTTP {resp.status_code}")
            time.sleep(2 ** attempt)
            continue

        print(f"[INFO] Downloading {filename} (Benz et al. 2024, Borealis Dataverse)...")
        tmp_path = path + '.part'
        with open(tmp_path, 'wb') as f:
            for chunk in resp.iter_content(chunk_size=1 << 20):
                f.write(chunk)
        os.replace(tmp_path, path)
        return path
    raise SystemExit(f"[ERROR] Download failed for {filename} after retries")


def _sample_pixel(path, lat, lon, band=0):
    try:
        import tifffile
    except ImportError:
        raise SystemExit(
            "The subsurface module needs tifffile and imagecodecs.\n"
            "Install with: pip install glm-met[subsurface]"
        )

    with tifffile.TiffFile(path) as tf:
        page = tf.pages[0]
        scale_x, scale_y = page.tags['ModelPixelScaleTag'].value[:2]
        origin_lon, origin_lat = page.tags['ModelTiepointTag'].value[3:5]
        nrows, ncols = page.shape[-2], page.shape[-1]

        col = int((lon - origin_lon) / scale_x)
        row = int((origin_lat - lat) / scale_y)
        if not (0 <= row < nrows and 0 <= col < ncols):
            raise SystemExit(
                f"[ERROR] lat={lat}, lon={lon} falls outside this raster's extent."
            )

        arr = page.asarray()
        value = arr[..., row, col] if arr.ndim == 3 else arr[row, col]
        if arr.ndim == 3:
            value = np.atleast_1d(value)[band]
        return float(value) if np.isfinite(value) else None


def fetch_benz_layers(lat, lon, layers=None, cache_dir=None):
    """Sample Benz et al. (2024) subsurface temperature rasters at a point.

    layers: iterable of keys from LAYERS (default: all of them).
    cache_dir: where downloaded TIFFs are cached (default: ~/.cache/glm_met/
    benz-subsurface-temp); each is ~50-65 MB and downloaded once, then reused.

    Returns {layer_key: {'value': float degC or None, 'unit': str,
    'description': str, 'source_file': str}}.
    """
    cache_dir = cache_dir or DEFAULT_CACHE_DIR
    layer_keys = list(layers) if layers else list(LAYERS)
    unknown = set(layer_keys) - set(LAYERS)
    if unknown:
        raise ValueError(f"Unknown Benz layer(s): {sorted(unknown)}; "
                          f"choose from {sorted(LAYERS)}")

    results = {}
    for key in layer_keys:
        file_id, filename, description, unit = LAYERS[key]
        path = _download(file_id, filename, cache_dir)
        value = _sample_pixel(path, lat, lon)
        if value is None:
            print(f"[WARN] {key} ({filename}) has no data at lat={lat}, lon={lon}")
        results[key] = {
            'value': value, 'unit': unit, 'description': description,
            'source_file': filename,
        }
    return results
