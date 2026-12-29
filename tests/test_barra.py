import os
import shutil

import pytest
import requests
import responses

import glm_met.sources.barra as barra

SAMPLE = ('time,tas[unit="K"]\n'
          '2021-01-01T00:00:00Z,300.1\n'
          '2021-01-01T01:00:00Z,300.4\n')


@pytest.fixture
def cache_dir(tmp_path, monkeypatch):
    path = tmp_path / 'barra-cache'
    monkeypatch.setattr(barra, 'CACHE_DIR', str(path))
    barra._local.session = None
    yield str(path)
    shutil.rmtree(str(path), ignore_errors=True)


@responses.activate
def test_response_is_cached_and_reused(cache_dir):
    responses.add(responses.GET, barra.NCSS_URL.format(
        var='tas', freq='1hr', ym='202101'), body=SAMPLE)
    first = barra._fetch_var_month('tas', -13.99, 136.47, 2021, 1)
    second = barra._fetch_var_month('tas', -13.99, 136.47, 2021, 1)
    assert len(responses.calls) == 1, 'second call should come from cache'
    assert first.equals(second)
    assert os.path.exists(barra._cache_path('tas', -13.99, 136.47, 2021, 1, '1hr'))


@responses.activate
def test_read_timeout_is_retried_not_fatal(cache_dir, monkeypatch):
    # A long run issues thousands of requests; one slow read must not discard
    # every response already fetched.
    monkeypatch.setattr(barra.time, 'sleep', lambda *_: None)
    attempts = {'n': 0}
    url = barra.NCSS_URL.format(var='tas', freq='1hr', ym='202101')

    def flaky(request):
        attempts['n'] += 1
        if attempts['n'] == 1:
            raise requests.exceptions.ReadTimeout('simulated')
        return (200, {}, SAMPLE)

    responses.add_callback(responses.GET, url, callback=flaky)
    out = barra._fetch_var_month('tas', -13.99, 136.47, 2021, 1)
    assert attempts['n'] == 2
    assert len(out) == 2


@responses.activate
def test_gives_up_with_a_resumable_message(cache_dir, monkeypatch):
    monkeypatch.setattr(barra.time, 'sleep', lambda *_: None)
    url = barra.NCSS_URL.format(var='tas', freq='1hr', ym='202101')

    def always_timeout(request):
        raise requests.exceptions.ReadTimeout('simulated')

    responses.add_callback(responses.GET, url, callback=always_timeout)
    with pytest.raises(SystemExit, match='re-running resumes'):
        barra._fetch_var_month('tas', -13.99, 136.47, 2021, 1)


@responses.activate
def test_server_errors_are_retried(cache_dir, monkeypatch):
    monkeypatch.setattr(barra.time, 'sleep', lambda *_: None)
    url = barra.NCSS_URL.format(var='tas', freq='1hr', ym='202101')
    responses.add(responses.GET, url, status=503)
    responses.add(responses.GET, url, body=SAMPLE)
    assert len(barra._fetch_var_month('tas', -13.99, 136.47, 2021, 1)) == 2


@responses.activate
def test_missing_month_is_cached_so_it_is_not_re_requested(cache_dir):
    url = barra.NCSS_URL.format(var='tas', freq='1hr', ym='202101')
    responses.add(responses.GET, url, status=404)
    assert barra._fetch_var_month('tas', -13.99, 136.47, 2021, 1) is None
    assert barra._fetch_var_month('tas', -13.99, 136.47, 2021, 1) is None
    assert len(responses.calls) == 1


@responses.activate
def test_truncated_cache_entry_is_refetched(cache_dir):
    url = barra.NCSS_URL.format(var='tas', freq='1hr', ym='202101')
    responses.add(responses.GET, url, body=SAMPLE)
    barra._fetch_var_month('tas', -13.99, 136.47, 2021, 1)
    # simulate a run interrupted mid-write
    path = barra._cache_path('tas', -13.99, 136.47, 2021, 1, '1hr')
    with open(path, 'wb') as handle:
        handle.write(b'\x1f\x8b truncated')
    responses.add(responses.GET, url, body=SAMPLE)
    assert len(barra._fetch_var_month('tas', -13.99, 136.47, 2021, 1)) == 2


def test_worker_count_is_bounded(monkeypatch):
    monkeypatch.delenv('GLM_MET_BARRA_WORKERS', raising=False)
    assert barra._worker_count() == barra.DEFAULT_WORKERS
    assert barra._worker_count(100) == barra.MAX_WORKERS
    assert barra._worker_count(0) == 1
    monkeypatch.setenv('GLM_MET_BARRA_WORKERS', '4')
    assert barra._worker_count() == 4
