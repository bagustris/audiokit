"""Shared fixtures: synthetic audio written to temp WAV files, and a local HTTP server."""

import http.server
import threading

import numpy as np
import pytest
import soundfile as sf


def _sine(freq: float, dur: float, sr: int, amp: float = 1.0) -> np.ndarray:
    t = np.arange(int(dur * sr)) / sr
    return (amp * np.sin(2 * np.pi * freq * t)).astype(np.float32)


@pytest.fixture
def sine_signal():
    """A deterministic mono 200 Hz sine: (signal, sample_rate)."""
    sr = 16000
    return _sine(200.0, 1.0, sr), sr


@pytest.fixture
def mono_wav(tmp_path, sine_signal):
    """Path to a mono 16 kHz float WAV plus its (signal, sr)."""
    sig, sr = sine_signal
    path = tmp_path / "mono.wav"
    sf.write(str(path), sig, sr, subtype="FLOAT")
    return str(path), sig, sr


@pytest.fixture
def stereo_wav(tmp_path):
    """Path to a 2-channel WAV (used to assert mono-only enforcement)."""
    sr = 16000
    sig = np.zeros((sr, 2), dtype=np.float32)
    path = tmp_path / "stereo.wav"
    sf.write(str(path), sig, sr, subtype="FLOAT")
    return str(path)


@pytest.fixture
def burst_signal():
    """Silence, then a loud 200 Hz burst, then silence: (signal, sr, burst_slice)."""
    sr = 16000
    pre = np.zeros(int(0.5 * sr), dtype=np.float32)
    burst = _sine(200.0, 0.3, sr, amp=1.0)
    post = np.zeros(int(0.5 * sr), dtype=np.float32)
    sig = np.concatenate([pre, burst, post])
    return sig, sr, slice(len(pre), len(pre) + len(burst))


class _Handler(http.server.BaseHTTPRequestHandler):
    """Answers a GET with ``server.respond(handler)``, which calls ``reply``."""

    def do_GET(self):
        self.server.requests.append((self.headers.get("Range"), self.headers.get("If-Range")))
        self.server.respond(self)

    def reply(self, status, body, headers):
        self.send_response(status)
        for name, value in headers.items():
            self.send_header(name, str(value))
        self.end_headers()
        self.wfile.write(body)  # then the connection closes

    def log_message(self, *args):
        pass


@pytest.fixture
def server():
    """HTTP server whose answers the test chooses with ``server.respond``.

    ``server.requests`` lists the ``Range`` and ``If-Range`` headers of each request.
    """
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    server.requests = []
    server.url = f"http://127.0.0.1:{server.server_address[1]}/model.onnx"
    thread = threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True)
    thread.start()
    try:
        yield server
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
