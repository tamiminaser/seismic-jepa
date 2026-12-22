"""Exercise the real local volume service. Uncached shots require native solves."""
import argparse
from http.client import HTTPConnection
from http.server import ThreadingHTTPServer
import threading
import numpy as np
from explore import Explorer, SHAPE, FIELD_BYTES
from cases import TEST, OUT, SHOTS


def check(server, keys):
    def request(path, method='GET', status=200, headers=None):
        connection = HTTPConnection(*server.server_address, timeout=900)
        connection.request(method, path, headers=headers or {})
        response = connection.getresponse()
        if response.status != status:
            raise RuntimeError(f'{path} returned {response.status}, expected {status}: '
                               f'{response.read(256)!r}')
        return response

    with request('/') as page:
        assert b'<html' in page.read(2048).lower()
    for bad in ('/../README.md', '/volume/../R1.bin', '/volume/T1.bin', '/volume/R1.bin/'):
        request(bad, status=404).close()
    request('/volume/R1.bin', headers={'Origin': 'https://example.org'}, status=403).close()
    request('/', headers={'Host': 'example.org'}, status=403).close()
    for key in TEST:
        with request(f'/volume/{key}.bin', 'HEAD') as headers:
            assert int(headers.getheader('Content-Length')) == 2 * FIELD_BYTES

    field = np.empty(SHAPE, dtype='<f4')
    with np.load(OUT / 'sections.npz') as archive:
        for key in keys:
            with request(f'/volume/{key}.bin') as response:
                assert response.getheader('Content-Type') == 'application/octet-stream'
                assert int(response.getheader('Content-Length')) == 2 * FIELD_BYTES
                iy = round(SHOTS[key][5] / 2)
                for name in ('reference', 'prediction'):
                    count = response.readinto(memoryview(field).cast('B'))
                    assert count == FIELD_BYTES and np.isfinite(field).all()
                    expected = archive[f'{key}_{name}'].astype(float)
                    error = np.linalg.norm(field[:, :, iy, :, 2] - expected)
                    assert error <= np.linalg.norm(expected) * 2e-5, (key, name)
                assert response.read(1) == b''
            print(f'{key} · both full fields and archived sections checked.')


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Enable assertions for this test.')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--shots', nargs='+', choices=TEST, default=['R1'])
    args = parser.parse_args()
    with ThreadingHTTPServer(('127.0.0.1', 0), Explorer) as app:
        worker = threading.Thread(target=app.serve_forever, daemon=True)
        worker.start()
        try:
            check(app, args.shots)
        finally:
            app.shutdown()
            worker.join()
