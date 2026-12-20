#!/usr/bin/env python3
"""Minimal HTTP retrieval API for H5-M v2 (stdlib + numpy; candidates/evidence, no answers).

Start:
  /ship-ai/venv/bin/python serve_http.py --host 127.0.0.1 --port 8766 --root /ship-ai/Hydrogen/h5/m2

Endpoints:
  GET  /health
  GET  /stats
  GET  /search?q=<query>&k=10&mode=hybrid&source=code_comfyui&text=1
  POST /search   {"query": "...", "k": 10, "mode": "hybrid|bm25|symbol", "source": null, "text": true}
  GET  /symbol?name=<symbol>&limit=20
"""
import argparse
import json
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from h5m_api import H5Memory, DEFAULT_ROOT

MEM = None


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass

    def _send(self, obj, code=200):
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        u = urllib.parse.urlparse(self.path)
        q = urllib.parse.parse_qs(u.query)
        if u.path == "/health":
            return self._send({"ok": True, "n_chunks": MEM.N, "n_terms": len(MEM.vocab),
                               "n_symbols": MEM.n_symbols, "load_seconds": MEM.load_seconds,
                               "lazy_store": True})
        if u.path == "/stats":
            return self._send(MEM.stats())
        if u.path == "/search":
            query = (q.get("q") or q.get("query") or [""])[0]
            k = int((q.get("k") or ["10"])[0])
            mode = (q.get("mode") or ["hybrid"])[0]
            source = (q.get("source") or [None])[0]
            text = (q.get("text") or ["1"])[0] not in ("0", "false", "no")
            try:
                return self._send(MEM.search(query, k=k, mode=mode, source=source, return_text=text))
            except Exception as e:
                return self._send({"error": str(e)}, 400)
        if u.path == "/symbol":
            name = (q.get("name") or [""])[0]
            limit = int((q.get("limit") or ["20"])[0])
            return self._send({"query": name, "symbols": MEM.symbol_lookup(name, limit=limit)})
        return self._send({"error": "not found"}, 404)

    def do_POST(self):
        u = urllib.parse.urlparse(self.path)
        if u.path != "/search":
            return self._send({"error": "not found"}, 404)
        try:
            n = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(n).decode("utf-8") or "{}")
            res = MEM.search(body.get("query", ""), k=int(body.get("k", 10)),
                             mode=body.get("mode", "hybrid"), source=body.get("source"),
                             sources=body.get("sources"), dtype=body.get("type"),
                             return_text=bool(body.get("text", True)))
            return self._send(res)
        except Exception as e:
            return self._send({"error": str(e)}, 400)


def main():
    global MEM
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8766)
    ap.add_argument("--root", default=DEFAULT_ROOT)
    args = ap.parse_args()
    MEM = H5Memory(args.root)
    srv = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"H5-M v2 HTTP API on http://{args.host}:{args.port} root={args.root} chunks={MEM.N} symbols={MEM.n_symbols} load_s={MEM.load_seconds}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()