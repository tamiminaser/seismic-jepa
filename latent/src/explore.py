"""Open the spatial explorer, or export an exact reference/prediction pair."""
import argparse
import json
from pathlib import Path
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import shutil
import subprocess
import sys
import tempfile
import threading
import webbrowser

import numpy as np

from cases import ROOT, OUT, WORK, TEST, SHOTS, prepare
from predict import load, predict
from transition import M, N

PAGE = ROOT / 'latent' / 'Spatial-Explorer.html'
SHAPE = (70, 39, 48, 48, 3)
FIELD_BYTES = 70 * M * 4
ROUTES = {f'/volume/{key}.bin': key for key in TEST}
# A single active solver and transfer even when the user changes shots quickly.
VOLUME_LOCK = threading.Lock()


def complete(path, length):
    return path.is_file() and path.stat().st_size == length


def simulate(key, program, directory):
    executable = WORK / program
    if not executable.is_file():
        print(f'Building {program}...', flush=True)
        try:
            subprocess.run(['sh', 'latent/build.sh', program], cwd=ROOT, check=True)
        except (OSError, subprocess.CalledProcessError) as exc:
            raise RuntimeError(f'Cannot build {program}. Check the C++17 compiler and '
                               'Accelerate or OpenMP/OpenBLAS setup in latent/README.md.') from exc
    print(f'{key} · running {program} on the fine grid...', flush=True)
    prepare(directory, key)
    subprocess.run([executable], cwd=directory, check=True)


def volume_pair(key):
    """Use the study cache when available. Rebuild only the two required arrays."""
    if key not in TEST:
        raise ValueError('Unknown shot')
    if sys.byteorder != 'little':
        raise RuntimeError('The native solver requires a little-endian machine.')
    folder = WORK / key
    folder.mkdir(parents=True, exist_ok=True)
    ref = folder / 'volume.f32'
    decoder = OUT / 'R1-decoder.npy' if key == 'R1' else folder / 'decoder.npy'
    # Keep native scratch files isolated from training, from the receiver archive,
    # and from other runs. A cancelled solve cannot leave a partial cache entry.
    with tempfile.TemporaryDirectory(dir=folder) as tmp_name:
        tmp = Path(tmp_name)
        if not complete(ref, FIELD_BYTES):
            simulate(key, 'reference', tmp)
            if not complete(tmp / ref.name, FIELD_BYTES):
                raise RuntimeError('Incomplete direct simulation. Check free disk space.')
            (tmp / ref.name).replace(ref)

        if key != 'R1' and not decoder.exists():
            pulse = folder / 'probe-vol.f32'
            if not complete(pulse, N * M * 4):
                simulate(key, 'probe', tmp)
                pulse = tmp / pulse.name
            if not complete(pulse, N * M * 4):
                raise RuntimeError('Incomplete calibration. Check free disk space.')
            # Reuse the signed basis stored with the fitted transition. No access
            # to the target Ricker wavefield is needed to build this decoder.
            with np.load(OUT / 'models.npz') as archive:
                v = archive[key + '_v']
            h = np.memmap(pulse, '<f4', 'r', shape=(N, M))
            np.save(tmp / decoder.name, v.T.astype('f') @ h)
            del h
            (tmp / decoder.name).replace(decoder)

    direct = np.memmap(ref, '<f4', 'r', shape=SHAPE)
    _, latent = predict(load(key, volume=True), SHOTS[key][7])
    validate(key, direct, latent)
    return direct, latent


def validate(key, direct, latent):
    """Check all 70 frames before sending any bytes to the viewer."""
    if any(a.shape != SHAPE or a.dtype != '<f4' or not a.flags.c_contiguous
           for a in (direct, latent)):
        raise ValueError('Expected two contiguous three-component float32 volumes.')
    # Match study.energies in small batches so the NumPy workspace stays bounded.
    energy = np.empty((2, SHAPE[0]))
    for i, (a, b) in enumerate(zip(direct, latent)):
        delta = b.astype(float) - a
        energy[0, i] = np.sum(delta * delta)
        energy[1, i] = np.einsum('i,i->', a.ravel(), a.ravel(), dtype=float)
    with np.load(OUT / 'measurements.npz') as archive:
        expected = archive[key + '_latent_energy']
    score = json.loads((OUT / 'scores.json').read_text())['records'][key]['latent']
    # Normalize differences by the whole-record signal to allow roundoff
    # across BLAS implementations, especially near zero amplitude.
    scale = expected[1].sum()
    discrepancy = np.sum(np.abs(energy - expected), axis=1) / scale

    def matches(start, field):
        residual, reference = energy[:, start:].sum(axis=1)
        return reference > 0 and np.isclose(np.sqrt(residual / reference),
                                            score[field], atol=2e-6, rtol=0.005)

    if (not np.isfinite(energy).all() or discrepancy[1] > 2e-5 or
            discrepancy[0] > 1e-9 + 0.02 * score['volume']**2 or
            not matches(0, 'volume') or not matches(40, 'volume_late')):
        raise ValueError(f'{key} differs from the archived experiment. Check the inputs '
                         f'and regenerate the .runs/latent/{key} cache.')


def write_pair(stream, pair):
    for field in pair:
        stream.write(memoryview(field).cast('B'))


def export(key):
    pair = volume_pair(key)
    path = WORK / (key + '.bin')
    with tempfile.TemporaryDirectory(dir=WORK) as tmp:
        temp = Path(tmp) / path.name
        with temp.open('wb') as stream:
            write_pair(stream, pair)
        temp.replace(path)
    print(f'Wrote {path} ({2 * FIELD_BYTES:,} bytes)')


class Explorer(BaseHTTPRequestHandler):
    """Only serve the dedicated page and allowlisted shots on this loopback port."""
    def send_headers(self, status, mime, size):
        self.send_response(status)
        self.send_header('Content-Type', mime)
        self.send_header('Content-Length', str(size))
        self.send_header('Cache-Control', 'no-store')
        self.send_header('Cross-Origin-Resource-Policy', 'same-origin')
        self.send_header('X-Content-Type-Options', 'nosniff')
        self.end_headers()

    def error_text(self, status, text):
        msg = (text + '\n').encode('utf-8')
        self.send_headers(status, 'text/plain; charset=utf-8', len(msg))
        if self.command != 'HEAD':
            self.wfile.write(msg)

    def do_HEAD(self):
        self.do_GET()

    def do_GET(self):
        try:
            self.serve()
        except (BrokenPipeError, ConnectionResetError, TimeoutError):
            # A browser can cancel an in-flight volume when the shot changes.
            pass

    def serve(self):
        self.connection.settimeout(45)
        host = self.headers.get('Host', '')
        port = self.server.server_port
        allowed = {f'127.0.0.1:{port}', f'localhost:{port}'}
        if host not in allowed or self.headers.get('Origin', 'http://' + host) != 'http://' + host:
            return self.error_text(403, 'Use the local explorer URL.')
        path = self.path.partition('?')[0]
        if path in ('/', '/Spatial-Explorer.html'):
            if not PAGE.is_file():
                return self.error_text(503, 'Missing latent/Spatial-Explorer.html.')
            with PAGE.open('rb') as page:
                self.send_headers(200, 'text/html; charset=utf-8', PAGE.stat().st_size)
                if self.command != 'HEAD':
                    shutil.copyfileobj(page, self.wfile)
            return

        if path not in ROUTES:
            return self.error_text(404, 'Unknown resource.')
        if self.headers.get('Sec-Fetch-Site', 'none') not in ('none', 'same-origin'):
            return self.error_text(403, 'Load volumes from this explorer only.')
        if self.command == 'HEAD':
            return self.send_headers(200, 'application/octet-stream', 2 * FIELD_BYTES)
        with VOLUME_LOCK:
            try:
                pair = volume_pair(ROUTES[path])
            except Exception as exc:
                self.log_error('%s', exc)
                return self.error_text(500, f'Cannot load {ROUTES[path]}. {exc}')
            self.send_headers(200, 'application/octet-stream', 2 * FIELD_BYTES)
            write_pair(self.wfile, pair)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=8766)
    parser.add_argument('--no-open', action='store_true', help='Do not launch a browser')
    parser.add_argument('--export', choices=TEST, metavar='SHOT',
                        help='Write .runs/latent/SHOT.bin and exit')
    args = parser.parse_args()
    if args.export:
        export(args.export)
        return
    if not PAGE.exists():
        parser.error('Missing latent/Spatial-Explorer.html')
    if not 1 <= args.port <= 65535:
        parser.error('Choose a port from 1 to 65535.')
    try:
        server = ThreadingHTTPServer(('127.0.0.1', args.port), Explorer)
    except OSError as exc:
        parser.error(f'{exc}. Try another --port.')
    with server:
        url = f'http://127.0.0.1:{server.server_port}/'
        print(f'Open {url}  ·  Ctrl+C to stop. The first visit to a shot may run a simulation.', flush=True)
        if not args.no_open:
            webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == '__main__':
    main()
