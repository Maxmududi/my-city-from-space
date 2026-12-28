"""Sentinel-2 L2A access through Google Cloud's public bucket (no account, no key)."""

import json
import re
import struct
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import rasterio
import requests
from rasterio.warp import transform as warp_xy
from rasterio.windows import from_bounds

BUCKET = "https://storage.googleapis.com/gcp-public-data-sentinel-2"
CLEAR = (2, 4, 5, 6, 7, 11)  # SCL classes kept (11 = "snow": bright roofs/sand in summer)
DECODE = threading.Semaphore(4)
S = requests.Session()
S.mount("https://", requests.adapters.HTTPAdapter(pool_maxsize=48, max_retries=4))


def listing(prefix, delimiter="/"):
    """Names in the bucket that start with a prefix."""
    out, marker = [], ""
    while True:
        r = S.get(BUCKET, params=dict(prefix=prefix, delimiter=delimiter, marker=marker), timeout=60)
        r.raise_for_status()
        out += re.findall(r"<Prefix>([^<]+)</Prefix></CommonPrefixes>|<Key>([^<]+)</Key>", r.text)
        m = re.search(r"<NextMarker>([^<]+)<", r.text)
        if not m:
            return [a or b for a, b in out]
        marker = m[1]


class Area:
    """A square window in the city's own UTM zone, snapped to the 60 m Sentinel grid."""

    def __init__(self, lat, lon, km):
        self.lat, self.lon, self.km = lat, lon, km
        self.zone = int((lon + 180) // 6) + 1
        self.epsg = (32600 if lat >= 0 else 32700) + self.zone
        x, y = (v[0] for v in warp_xy("EPSG:4326", f"EPSG:{self.epsg}", [lon], [lat]))
        h = km * 500
        x0, y0 = round((x - h) / 60) * 60, round((y - h) / 60) * 60
        self.bounds = (x0, y0, x0 + km * 1000 // 60 * 60, y0 + km * 1000 // 60 * 60)
        self.n = int((self.bounds[2] - self.bounds[0]) // 10)

    def tiles(self):
        """Names of the Sentinel-2 tiles that cover the area, the one with the largest share first."""
        x0, y0, x1, y1 = self.bounds
        cand = [
            (e, n)
            for e in range(int(x0 // 1e5) - 1, int(x1 // 1e5) + 1)
            for n in range(int(y0 // 1e5) - 1, int(y1 // 1e5) + 1)
            if 1 <= e <= 8
        ]
        box = lambda e, n: (e * 1e5 - 20, (n + 1) * 1e5 + 20 - 109800, e * 1e5 + 109780, (n + 1) * 1e5 + 20)
        inter = lambda b: max(0, min(x1, b[2]) - max(x0, b[0])) * max(0, min(y1, b[3]) - max(y0, b[1]))
        full = (x1 - x0) * (y1 - y0)
        cand = sorted(((inter(box(*c)) / full, c) for c in cand), reverse=True)
        if cand[0][0] > 0.999:
            cand = cand[:1]
        cols = {1: "ABCDEFGH", 2: "JKLMNPQR", 0: "STUVWXYZ"}[self.zone % 3]
        rows, off = "ABCDEFGHJKLMNPQRSTUV", 5 if self.zone % 2 == 0 else 0
        bands = "CDEFGHJKLMNPQRSTUVWXX"
        out = []
        for frac, (e, n) in cand:
            if frac < 0.003:
                continue
            la = warp_xy(f"EPSG:{self.epsg}", "EPSG:4326", [e * 1e5 + 5e4], [n * 1e5 + 5e4])[1][0]
            out.append(f"{self.zone:02d}/{bands[int((la + 80) // 8)]}/{cols[e - 1]}{rows[(n + off) % 20]}")
        return out


def scenes(area, year, months):
    """{date: [folder of each tile]} for one season."""
    found = {}
    jobs = [(t, s, y, m) for t in area.tiles() for s in "ABC" for y, m in [(year, m) for m in months]]

    def go(j):
        t, s, y, m = j
        return t, listing(f"L2/tiles/{t}/S2{s}_MSIL2A_{y}{m:02d}")

    with ThreadPoolExecutor(16) as ex:
        for t, names in ex.map(go, jobs):
            for p in names:
                k = re.search(r"MSIL2A_(\d{8})T\d+_N(\d{4})", p)
                if k and p.endswith(".SAFE/"):
                    cur = found.setdefault(k[1], {})
                    if t not in cur or k[2] > cur[t][0]:
                        cur[t] = (k[2], p)
    return {d: [v[1] for v in c.values()] for d, c in sorted(found.items())}


def files(prefix):
    """{band and resolution: file} of one scene."""
    g = [p for p in listing(prefix + "GRANULE/") if p.endswith("/")]
    out = {}
    for r in ("R10m", "R20m", "R60m"):
        for k in listing(f"{g[0]}IMG_DATA/{r}/"):
            m = re.search(r"_(B\d\w|SCL)_(\d0m)\.jp2$", k)
            if m:
                out[f"{m[1]}_{m[2]}"] = k
    return out


def _range(url, a, b):
    r = S.get(url, headers={"Range": f"bytes={a}-{b}"}, timeout=120)
    r.raise_for_status()
    return r


def _tile_index(url):
    """Byte position of every JPEG 2000 tile: from the TLM marker if present, else by hopping headers."""
    r = _range(url, 0, 16383)
    size, h = int(r.headers["Content-Range"].split("/")[1]), r.content
    p = h.find(b"\xff\x4f\xff\x51") + 2
    lens = []
    while True:
        m, n = struct.unpack(">HH", h[p : p + 4])
        if m == 0xFF51:
            w, _, _, _, tw = struct.unpack(">5I", h[p + 6 : p + 26])
            across = -(-w // tw)
        if m == 0xFF55:
            st = h[p + 5]
            k = ((st >> 4) & 3) + (4 if st & 0x40 else 2)
            q = p + 6
            while q < p + 2 + n:
                lens.append(int.from_bytes(h[q + ((st >> 4) & 3) : q + k], "big"))
                q += k
        if m == 0xFF90:
            break
        p += 2 + n
    head = h[:p]
    if len(lens) == across**2:
        pos = np.cumsum([p] + lens[:-1]).tolist()
        return size, head, across, tw, list(zip(pos, lens)), None
    return size, head, across, tw, None, p


def _write_part(f, key, url, area, res):
    """Write a valid JPEG 2000 file that holds only the tiles inside the area; the rest stays empty."""
    m = re.search(r"T\d\d\w(\w)(\w)_\d{8}T", key)
    size, head, across, tw, tiles, first = _tile_index(url)
    # upper left corner of the scene from its MGRS name
    e = "ABCDEFGHJKLMNPQRSTUVWXYZ".index(m[1]) % 8 + 1
    row = ("ABCDEFGHJKLMNPQRSTUV".index(m[2]) - (5 if area.zone % 2 == 0 else 0)) % 20
    base = round((area.bounds[1] / 1e5 - row) / 20) * 20 + row
    ulx, uly = e * 1e5 - 20, (base + 1) * 1e5 + 20
    c = [
        int(v // (tw * res))
        for v in (
            area.bounds[0] - ulx,
            area.bounds[2] - ulx - 1,
            uly - area.bounds[3],
            uly - area.bounds[1] - 1,
        )
    ]
    c0, c1, r0, r1 = (min(max(v, 0), across - 1) for v in c)
    want = [r * across + k for r in range(r0, r1 + 1) for k in range(c0, c1 + 1)]
    if tiles is None:  # no index in the file: hop from tile to tile
        tiles, p = [], first
        while len(tiles) <= want[-1]:
            L = struct.unpack(">HHHIBB", _range(url, p, p + 11).content)[3]
            tiles.append((p, L))
            p += L
        while len(tiles) < across**2:  # tiles below the city: empty stand-ins
            last = len(tiles) == across**2 - 1
            tiles.append((p, size - 2 - p if last else 14))
            p += 14
    f.truncate(size)
    f.write(head)
    for i, (p, L) in enumerate(tiles):
        f.seek(p)
        f.write(struct.pack(">HHHIBBH", 0xFF90, 10, i, L, 0, 1, 0xFF93))
    f.seek(size - 2)
    f.write(b"\xff\xd9")
    for r in range(r0, r1 + 1):  # one request per row of tiles
        a, b = tiles[r * across + c0][0], sum(tiles[r * across + c1])
        f.seek(a)
        f.write(_range(url, a, b - 1).content)


def read(key, area, res):
    """Read the part of one band inside the area, downloading only the tiles it touches. 0 = no data."""
    url, n = f"{BUCKET}/{key}", int(area.n * 10 // res)
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "band.jp2"
        with path.open("wb") as f:
            if "_10m" in key:
                _write_part(f, key, url, area, res)
            else:  # small masks: take the whole file
                r = S.get(url, timeout=120)
                r.raise_for_status()
                f.write(r.content)
        with DECODE, rasterio.Env(GDAL_NUM_THREADS="2"), rasterio.open(path) as d:
            w = from_bounds(*area.bounds, transform=d.transform)
            return d.read(1, window=w, boundless=True, fill_value=0, out_shape=(n, n))


def screen(area, year, months, cache):
    """Clear-sky share over the city for every date in a season."""
    f = cache / f"screen_{year}.json"
    if f.exists():
        return json.loads(f.read_text())
    sc = scenes(area, year, months)

    def go(item):
        d, ps = item
        try:
            fs = [files(p) for p in ps]
            m = np.zeros((area.n // 6,) * 2, np.uint8)
            for q in fs:
                a = read(q["SCL_60m"], area, 60)
                m = np.where(m == 0, a, m)
            return dict(
                date=d, clear=float(np.isin(m, CLEAR).mean()), nodata=float((m == 0).mean()), files=fs
            )
        except Exception as e:
            return dict(date=d, clear=0, nodata=1, files=[], err=repr(e)[:200])

    with ThreadPoolExecutor(12) as ex:
        out = list(ex.map(go, sc.items()))
    if not any("err" in s for s in out):  # a date that failed is tried again next time
        f.write_text(json.dumps(out))
    return out
