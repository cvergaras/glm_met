import numpy as np
import pandas as pd

from glm_met.sources.barra import fill_longwave_gaps
from glm_met.utils import longwave_incoming


def test_longwave_gap_is_filled_at_the_local_ratio():
    times = pd.date_range('2018-05-01', periods=24 * 40, freq='h')
    air = 20 + 8 * np.sin(2 * np.pi * times.hour / 24)
    rh = np.full(len(times), 50.0)
    clear = longwave_incoming(air, rh, 0.0)
    df = pd.DataFrame({'time': times, 'AirTemp': air, 'RelHum': rh,
                       'LongWave': 1.08 * clear})
    gap = slice(24 * 20, 24 * 24)
    df.loc[df.index[gap], 'LongWave'] = np.nan
    filled = fill_longwave_gaps(df)
    assert not filled.isna().any()
    assert np.allclose(filled.iloc[gap], 1.08 * clear[gap], rtol=1e-6)


def test_complete_longwave_is_untouched():
    times = pd.date_range('2018-05-01', periods=48, freq='h')
    df = pd.DataFrame({'time': times, 'AirTemp': 20.0, 'RelHum': 50.0,
                       'LongWave': 350.0})
    assert (fill_longwave_gaps(df) == 350.0).all()
