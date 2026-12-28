"""Which weeks to compare, which dates to use, and one clean picture per year."""

import datetime as dt
import itertools
import re
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from .sentinel import CLEAR, read


def months_for(lat):
    """Summer outside the tropics, the dry season inside them. All months lie in one calendar year."""
    if abs(lat) > 23.4:
        return ((6, 7, 8, 9) if lat > 0 else (1, 2, 3)), "summer"
    return ((1, 2, 3) if lat > 0 else (6, 7, 8, 9)), "dry season"


def doy(d):
    """Day of the year."""
    return dt.datetime.strptime(d, "%Y%m%d").timetuple().tm_yday


def baseline(q):
    """Version of the processing that made a scene."""
    return int(re.search(r"_N(\d{4})_", next(iter(q.values())))[1])


def choose(screened, gap=8, apart=17, min_clear=0.75):
    """The same three moments of the season in every year -> {year: [scene, ...]}, targets."""
    ok = {y: [s for s in v if s["clear"] >= min_clear] for y, v in screened.items()}
    days = [doy(s["date"]) for v in ok.values() for s in v]
    if not days:
        return {}, []
    T = np.arange(min(days), max(days) + 1, 3)

    def cost(s):
        return (
            np.abs(T - doy(s["date"]))
            + 60 * (1 - s["clear"])
            + (6 if min(map(baseline, s["files"])) < 400 else 0)
        )

    M = np.full((len(ok), len(T)), 60.0)
    edge = 0.15 * np.abs(T - T.mean())  # when in doubt, the middle of the season
    for i, v in enumerate(ok.values()):
        for s in v:
            c = cost(s)
            near = np.abs(T - doy(s["date"])) <= gap
            M[i, near] = np.minimum(M[i, near], c[near])
    k = int(np.ceil(apart / 3))
    best = min(
        (c for c in itertools.combinations(range(len(T)), 3) if c[1] - c[0] >= k and c[2] - c[1] >= k),
        key=lambda c: M[:, list(c)].sum() + len(ok) * edge[list(c)].sum(),
        default=None,
    )
    if best is None:
        return {}, []
    out = {}
    for i, (y, v) in enumerate(ok.items()):
        p = {}
        for g in (gap, 20):  # widen the search only for a year with fewer than two dates
            for t in best:
                if g == 20 and len(p) >= 2:
                    break
                c = [
                    (cost(s)[t], s["date"], s)
                    for s in v
                    if abs(T[t] - doy(s["date"])) <= g and s["date"] not in p
                ]
                if c and not (g == 20 and any(q[0] == t for q in p.values())):
                    m = min(c, key=lambda q: q[:2])
                    p[m[1]] = (t, m[2])
        if p:
            out[y] = [p[d][1] for d in sorted(p)]
    return out, [int(T[t]) for t in best]


def band(area, scene, name, res):
    """One band of one date, put together from every tile the area touches."""
    out = None
    for q in scene["files"]:
        a = read(q[name], area, res)
        if res == 10 and baseline(q) < 400:
            a = np.where(a > 0, a + 1000, 0).astype(a.dtype)  # older files lack the +1000 offset
        out = a if out is None else np.where(out == 0, a, out)
    return out


def med(a):
    """Median that skips gaps."""
    a = np.sort(a, 0)
    n = np.isfinite(a).sum(0)
    lo, hi = np.maximum(n - 1, 0) // 2, n // 2
    g = lambda i: np.take_along_axis(a, np.minimum(i, len(a) - 1)[None], 0)[0]
    return np.where(n > 0, (g(lo) + g(np.minimum(hi, np.maximum(n - 1, 0)))) / 2, np.nan)


def flatten(stack, scl):
    """Clouds out, then the middle value of the dates -> ndvi, ndwi, rgb."""
    m = [np.kron(np.isin(s, CLEAR), np.ones((2, 2), bool)) for s in scl]
    r = {
        b: np.stack(
            [
                np.where(k & (a > 0), np.clip((a.astype("f4") - 1000) / 10000, 1e-4, 1.2), np.nan)
                for a, k in zip(v, m)
            ]
        ).astype("f4")
        for b, v in stack.items()
    }

    def part(i):
        c = {b: v[:, i : i + 250] for b, v in r.items()}
        return (
            med((c["B08"] - c["B04"]) / (c["B08"] + c["B04"])),
            med((c["B03"] - c["B08"]) / (c["B03"] + c["B08"])),
            np.stack([med(c[b]) for b in ("B04", "B03", "B02")], -1),
        )

    with ThreadPoolExecutor(4) as ex:
        p = list(ex.map(part, range(0, m[0].shape[0], 250)))
    return [np.concatenate([q[i] for q in p]).astype("f2") for i in range(3)]


def yearly(area, picks, say=print):
    """Download the chosen dates -> per year NDVI and true colour, plus one water mask."""
    z, wet = {}, []
    B = ("B02", "B03", "B04", "B08")
    with ThreadPoolExecutor(32) as ex:
        F = {
            y: (
                {b: [ex.submit(band, area, s, f"{b}_10m", 10) for s in v] for b in B},
                [ex.submit(band, area, s, "SCL_20m", 20) for s in v],
            )
            for y, v in picks.items()
        }
        for y in list(F):
            b, c = F.pop(y)
            z[f"{y}_ndvi"], w, z[f"{y}_rgb"] = flatten(
                {k: [f.result() for f in v] for k, v in b.items()}, [f.result() for f in c]
            )
            wet.append(w > 0)
            say(y, "ready")
    z["wat"] = np.mean(wet, 0) > 0.5
    return z
