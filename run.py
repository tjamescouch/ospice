"""Serve the ospice viewer locally on 127.0.0.1 (matching owavefront/run.py).

    python run.py
    python run.py --port 8766 --no-open
"""
import argparse
import functools
import http.server
import socketserver
import webbrowser

import ospice


class Quiet(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *a):
        pass


class Local(http.server.ThreadingHTTPServer):
    def server_bind(self):
        socketserver.TCPServer.server_bind(self)
        self.server_name, self.server_port = self.server_address[:2]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8766)
    ap.add_argument("--no-open", action="store_true")
    a = ap.parse_args()
    srv = Local(("127.0.0.1", a.port), functools.partial(Quiet, directory=str(ospice.HERE / "viewer")))
    url = f"http://127.0.0.1:{a.port}/"
    print(url, "(ctrl-C to stop)", flush=True)
    if not a.no_open:
        webbrowser.open(url)
    srv.serve_forever()
