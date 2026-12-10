#!/usr/bin/env python3
"""Local labelling server for the walkway segmentation dataset (127.0.0.1 only; data stays here).

    label_server.py [--data ../../../data/seg_dataset] [--port 8766]
Open http://127.0.0.1:8766/ . Labels are class maps: 0 other, 1 walkway, 2 yellow line.
"""
import argparse, base64, json, os, zlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import numpy as np, cv2

HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument("--data", default=os.path.join(HERE, "../../../data/seg_dataset"))
ap.add_argument("--port", type=int, default=8766)
ap.add_argument("--pre", default=None, help="pre-label folder (default prelabels_v2 if it exists, else prelabels)")
A = ap.parse_args()
D = os.path.abspath(A.data)
PRE = A.pre or ("prelabels_v2" if os.path.isdir(os.path.join(D, "prelabels_v2")) else "prelabels")


def notes():
    """Review notes per frame (notes.json: stem -> {"ok": bool, "note": text}), re-read each time."""
    f = os.path.join(D, "notes.json")
    return json.load(open(f)) if os.path.exists(f) else {}


def index():
    idx = json.load(open(os.path.join(D, "index.json")))
    nt = notes()
    for e in idx:
        e["done"] = os.path.exists(os.path.join(D, "labels", e["stem"] + ".png"))
        e.update(nt.get(e["stem"], {}))
        e["pre"] = PRE if os.path.exists(os.path.join(D, PRE, e["stem"] + ".png")) else "prelabels"
    # test frames first: they are what the comparison in the paper rests on
    idx.sort(key=lambda e: (e["split"] != "test", e["clip"], e["t"]))
    return idx


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def send(self, code, body, ctype):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        p = self.path.split("?")[0]
        if p in ("/", "/index.html"):
            return self.send(200, open(os.path.join(HERE, "label_tool.html"), "rb").read(), "text/html; charset=utf-8")
        if p == "/api/list":
            return self.send(200, json.dumps(index()).encode(), "application/json")
        if p.startswith("/image/"):
            f = os.path.join(D, "images", os.path.basename(p[7:]) + ".png")
            return self.send(200, open(f, "rb").read(), "image/png") if os.path.exists(f) else self.send(404, b"", "text/plain")
        if p.startswith("/label/"):
            stem = os.path.basename(p[7:])
            f = os.path.join(D, "labels", stem + ".png")
            if not os.path.exists(f):
                f = os.path.join(D, PRE, stem + ".png")
            if not os.path.exists(f):
                f = os.path.join(D, "prelabels", stem + ".png")
            lab = cv2.imread(f, cv2.IMREAD_UNCHANGED)
            return self.send(200, base64.b64encode(zlib.compress(lab.astype(np.uint8).tobytes())), "text/plain")
        self.send(404, b"not found", "text/plain")

    def do_POST(self):
        p = self.path
        if p.startswith("/api/save/"):
            stem = os.path.basename(p[10:])
            if not os.path.exists(os.path.join(D, "images", stem + ".png")):
                return self.send(404, b"no such frame", "text/plain")
            body = self.rfile.read(int(self.headers["Content-Length"]))
            raw = np.frombuffer(zlib.decompress(base64.b64decode(body)), np.uint8)
            img = cv2.imread(os.path.join(D, "images", stem + ".png"))
            h, w = img.shape[:2]
            if raw.size != w * h or raw.max() > 2:
                return self.send(400, b"bad label", "text/plain")
            cv2.imwrite(os.path.join(D, "labels", stem + ".png"), raw.reshape(h, w))
            return self.send(200, b"ok", "text/plain")
        if p.startswith("/api/reset/"):
            stem = os.path.basename(p[11:])
            f = os.path.join(D, "labels", stem + ".png")
            if os.path.exists(f):
                os.remove(f)
            return self.send(200, b"ok", "text/plain")
        self.send(404, b"not found", "text/plain")


print(f"labelling {D} on http://127.0.0.1:{A.port}/ (pre-labels from {PRE})", flush=True)
ThreadingHTTPServer(("127.0.0.1", A.port), H).serve_forever()
