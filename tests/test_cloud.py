"""Tests for the AWS helpers, using a small fake AWS metadata server.

Needs only Python: `python tests/test_cloud.py`. Nothing here contacts AWS.
"""

import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from cloud import download_from_s3, spot_interruption_pending, upload_to_s3


def fake_metadata_server(interruption_pending: bool):
    """Behaves like the AWS instance metadata service for the two calls we make."""

    class Handler(BaseHTTPRequestHandler):
        def do_PUT(self):
            assert self.path == "/latest/api/token"
            self._reply(200, b"test-token")

        def do_GET(self):
            assert self.headers["X-aws-ec2-metadata-token"] == "test-token"
            if self.path == "/latest/meta-data/spot/instance-action" and interruption_pending:
                self._reply(200, b'{"action": "terminate", "time": "2026-12-13T00:00:00Z"}')
            else:
                self._reply(404, b"")

        def _reply(self, status, body):
            self.send_response(status)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, f"http://127.0.0.1:{server.server_port}"


def test_no_warning_means_keep_training():
    server, url = fake_metadata_server(interruption_pending=False)
    try:
        assert spot_interruption_pending(base_url=url) is False
    finally:
        server.shutdown()


def test_warning_is_detected():
    server, url = fake_metadata_server(interruption_pending=True)
    try:
        assert spot_interruption_pending(base_url=url) is True
    finally:
        server.shutdown()


def test_not_on_aws_is_safe():
    # Nothing is listening on this port, as on a laptop or another cloud.
    assert spot_interruption_pending(base_url="http://127.0.0.1:9", timeout=0.5) is False


def test_s3_is_skipped_when_not_configured():
    assert upload_to_s3("ckpt/resume_latest.pt", None) is False
    assert download_from_s3("ckpt/resume_latest.pt", "") is False


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print(f"ok  {name}")
    print("ALL PASSED")
