"""Fetch only states/actions/model XML of LIBERO demos via HTTP byte ranges (no images).

usage: fetch_demos.py OUTDIR suite/task_name [suite/task_name ...]
Data: HF dataset yifengzhu-hf/LIBERO-datasets, pinned revision f13aa24.
"""
import http.client
import os
import sys
import time
import urllib.request
from pathlib import Path
from urllib.parse import urlsplit

import h5py
import numpy as np

ROOT = ("https://huggingface.co/datasets/yifengzhu-hf/LIBERO-datasets/resolve/"
        "f13aa24a3da8c43c7225569f28c562979fa0e35a")


class RangeFile:
    """Minimal read-only file object over HTTP Range requests, cached in fixed blocks."""

    BLOCK = 1 << 18

    def __init__(self, url, cache):
        self.url, self.cache = url, Path(cache)
        self.cache.mkdir(parents=True, exist_ok=True)
        self.pos, self.mem = 0, {}
        self.size = None
        self._block(0)

    def _connect(self):
        req = urllib.request.Request(self.url, headers={"Range": "bytes=0-0", "User-Agent": "range-reader"})
        with urllib.request.urlopen(req, timeout=60) as r:
            u = urlsplit(r.url)
        self.conn = http.client.HTTPSConnection(u.netloc, timeout=60)
        self.path = u.path + ("?" + u.query if u.query else "")

    def _block(self, b):
        if b in self.mem:
            return self.mem[b]
        p = self.cache / f"b{b}"
        if p.exists() and (self.cache / "size").exists():
            data = p.read_bytes()
            self.size = int((self.cache / "size").read_text())
        else:
            start = b * self.BLOCK
            for trial in range(5):
                try:
                    if not hasattr(self, "conn"):
                        self._connect()
                    self.conn.request("GET", self.path, headers={
                        "Range": f"bytes={start}-{start + self.BLOCK - 1}", "User-Agent": "range-reader"})
                    r = self.conn.getresponse()
                    cr = r.getheader("Content-Range", "")
                    data = r.read()
                    if r.status != 206 or not cr.startswith(f"bytes {start}-"):
                        raise IOError((r.status, cr))
                    self.size = int(cr.split("/")[-1])
                    break
                except Exception as e:  # retry on transient network errors
                    print("retry", e, flush=True)
                    if hasattr(self, "conn"):
                        self.conn.close()
                        del self.conn
                    if trial == 4:
                        raise
                    time.sleep(3)
            p.write_bytes(data)
            (self.cache / "size").write_text(str(self.size))
        self.mem[b] = data
        if len(self.mem) > 64:
            self.mem.pop(next(iter(self.mem)))
        return data

    def seek(self, n, whence=0):
        self.pos = [0, self.pos, self.size][whence] + n
        return self.pos

    def tell(self):
        return self.pos

    def read(self, n=-1):
        if n < 0:
            n = self.size - self.pos
        out = bytearray()
        while n > 0 and self.pos < self.size:
            b, off = divmod(self.pos, self.BLOCK)
            data = self._block(b)
            chunk = data[off:off + n]
            out += chunk
            self.pos += len(chunk)
            n -= len(chunk)
        return bytes(out)


def get(outdir, task):
    url = f"{ROOT}/{task}_demo.hdf5"
    name = task.split("/")[-1]
    dst = Path(outdir) / task.split("/")[0] / name
    dst.mkdir(parents=True, exist_ok=True)
    rf = RangeFile(url, Path(outdir) / "_blocks" / name)
    with h5py.File(rf, "r") as hf:
        data = hf["data"]
        (dst / "bddl.txt").write_text(str(data.attrs.get("bddl_file_name", "")))
        for k in sorted(data.keys(), key=lambda s: int(s.split("_")[1])):
            out = dst / f"{k}.npz"
            if out.exists():
                continue
            d = data[k]
            np.savez_compressed(out, states=d["states"][:], actions=d["actions"][:],
                                rewards=d["rewards"][:], dones=d["dones"][:],
                                model_file=np.array(d.attrs["model_file"]),
                                init_state=d.attrs["init_state"] if "init_state" in d.attrs else np.zeros(0))
        print(task, len(data), "demos", flush=True)


if __name__ == "__main__":
    for t in sys.argv[2:]:
        get(sys.argv[1], t)
