"""Fetch a few TrackML events from the public Zenodo record without downloading
the whole 16 GB archive (HTTP range requests into the zip).

TrackML Particle Tracking Challenge, doi:10.5281/zenodo.4730167, licence CC-BY-4.0.
Each event has hits, particles and truth CSV files (cells are skipped). Files are
written gzipped: <out>/event<id>-{hits,particles,truth}.csv.gz, plus detectors.csv.

  python scripts/fetch_trackml.py --archive train_1.zip --n-events 100 \
      --out /eos/user/o/oozcelik/pileup-transformer/data/trackml
"""

import argparse
import gzip
import io
import re
import shutil
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

RECORD = "https://zenodo.org/records/4730167/files"
KINDS = ("hits", "particles", "truth")


def get_range(url, lo, hi, attempts=8):
    """GET bytes lo..hi; retry with exponential back-off on server errors and
    rate limiting (Zenodo intermittently answers 500/429)."""
    for k in range(attempts):
        req = urllib.request.Request(url, headers={"Range": f"bytes={lo}-{hi}"})
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                if r.status != 206:
                    raise OSError(f"server ignored the range request (HTTP {r.status})")
                return r.read(), r.headers
        except urllib.error.HTTPError as e:
            if e.code not in (429, 500, 502, 503, 504) or k == attempts - 1:
                raise
            wait = max(float(e.headers.get("Retry-After") or 0), 2 ** (k + 1))  # Zenodo may say 0
            print(f"    HTTP {e.code}, retrying in {wait:.0f} s", flush=True)
            time.sleep(wait)


class HTTPRangeFile(io.RawIOBase):
    """Seekable read-only file over HTTP range requests, with a block cache."""

    def __init__(self, url, block=4 << 20):
        self.url, self.block, self.pos, self.cache = url, block, 0, {}
        # Zenodo answers HEAD with an error; a one-byte range request reports the total size
        _, headers = get_range(url, 0, 0)
        self.size = int(headers["Content-Range"].rsplit("/", 1)[1])

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=io.SEEK_SET):
        self.pos = {io.SEEK_SET: offset, io.SEEK_CUR: self.pos + offset, io.SEEK_END: self.size + offset}[whence]
        return self.pos

    def _block(self, i):
        if i not in self.cache:
            lo, hi = i * self.block, min((i + 1) * self.block, self.size) - 1
            self.cache[i], _ = get_range(self.url, lo, hi)
            if len(self.cache) > 32:  # keep memory bounded
                self.cache.pop(next(iter(self.cache)))
        return self.cache[i]

    def read(self, n=-1):
        if n is None or n < 0:
            n = self.size - self.pos
        n = max(0, min(n, self.size - self.pos))
        out = bytearray()
        while len(out) < n:
            i, off = divmod(self.pos, self.block)
            chunk = self._block(i)[off:off + n - len(out)]
            out += chunk
            self.pos += len(chunk)
        return bytes(out)

    def readinto(self, b):
        data = self.read(len(b))
        b[:len(data)] = data
        return len(data)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--archive", default="train_1.zip")
    ap.add_argument("--n-events", type=int, default=100)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(f"{RECORD}/detectors.csv?download=1", timeout=120) as r, \
            open(out / "detectors.csv", "wb") as f:
        shutil.copyfileobj(r, f)

    remote = HTTPRangeFile(f"{RECORD}/{args.archive}?download=1")
    with zipfile.ZipFile(io.BufferedReader(remote, buffer_size=1 << 20)) as z:
        members = {}
        for name in z.namelist():
            m = re.search(r"event(\d+)-(\w+)\.csv$", name)
            if m and m.group(2) in KINDS:
                members.setdefault(m.group(1), {})[m.group(2)] = name
        events = sorted(e for e, kinds in members.items() if len(kinds) == len(KINDS))[:args.n_events]
        print(f"{args.archive}: {len(members)} events in archive, fetching {len(events)}", flush=True)
        for k, ev in enumerate(events):
            for kind, name in members[ev].items():
                target = out / f"event{ev}-{kind}.csv.gz"
                if target.exists():
                    continue
                with z.open(name) as src, gzip.open(target, "wb", compresslevel=5) as dst:
                    shutil.copyfileobj(src, dst)
            if (k + 1) % 10 == 0:
                print(f"  {k + 1}/{len(events)} events", flush=True)
    print(f"-> {out}")


if __name__ == "__main__":
    main()
