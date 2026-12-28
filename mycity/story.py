"""The plain poster: the same city in the first and the last year, one close-up, one bar per year."""

import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import uniform_filter
from scipy.stats import kendalltau

F = Path(__file__).parent / "fonts"
font = lambda n, s: ImageFont.truetype(str(F / f"{n}.ttf"), s)
BG, INK, SOFT = (9, 12, 16), (240, 238, 231), (166, 172, 174)
GREEN, RED, WATER, NEW = (38, 160, 82), (240, 78, 50), (120, 160, 190), (255, 214, 64)
DIM = (128, 136, 140)
PLACE = {-1: "most green was lost", 1: "most new green appeared"}


def natural(rgb, ref):
    """True colour, stretched the same way for every year."""
    v = ref[np.isfinite(ref).all(-1)][::7].astype("f4")
    lo, hi = np.percentile(v, 1, 0), np.percentile(v, 98.8, 0)
    hi = np.maximum(hi, hi.max() * 0.8)
    a = np.clip((np.nan_to_num(rgb.astype("f4")) - lo) / (hi - lo), 0, 1) ** 0.57
    g = a.mean(-1, keepdims=True)
    return np.clip(g + (a - g) * 1.35, 0, 1)


def num(v, unit="%"):
    """One decimal below ten, none above."""
    return f"{v:.0f}{unit}" if v >= 9.95 else f"{v:.1f}{unit}"


def votes(G, ys):
    """In how many of these years each pixel was green."""
    return sum(G[y].astype(np.uint8) for y in ys)


def measure(z, t=0.40):
    """Green share per year, and the ground that lost or gained green."""
    ys = sorted(int(k[:4]) for k in z if k.endswith("_ndvi"))
    seen = np.all([np.isfinite(z[f"{y}_ndvi"]) for y in ys], 0)
    wat = z["wat"]
    land = ~wat & seen  # only ground that every year shows
    G = {y: (z[f"{y}_ndvi"] >= t) & land for y in ys}
    e, l = votes(G, ys[:3]), votes(G, ys[-3:])
    pct = {y: float(G[y].sum() / land.sum() * 100) for y in ys}
    return dict(
        ys=ys,
        G=G,
        land=land,
        wat=wat,
        unseen=float((~seen).mean()),
        pct=pct,
        gone=(e >= 2) & (l <= 1),
        came=(e <= 1) & (l >= 2),
        lost_km2=float(((e >= 2) & (l <= 1)).sum() / 1e4),
        gain_km2=float(((e <= 1) & (l >= 2)).sum() / 1e4),
    )


def words(s, season="summer"):
    """Headline, one sentence and the direction (-1, 0, 1), chosen by what the yearly numbers support."""
    ys, p = s["ys"], [s["pct"][y] for y in s["ys"]]
    a, b, n = np.mean(p[:3]), np.mean(p[-3:]), ys[-1] - ys[0]
    tau, chance = kendalltau(ys, p)  # is there one direction through all the years, or only ups and downs?
    if chance < 0.05 and (b - a) * tau > 0:
        sign = 1 if tau > 0 else -1
        h, w = ("Greener", "more") if sign > 0 else ("Less green", "less")
        gap, k = max(
            ((min(p[k:]) - max(p[:k]) if sign > 0 else min(p[:k]) - max(p[k:])), k)
            for k in range(3, len(ys) - 2)
        )
        if gap >= max(0.03 * np.mean(p), 0.2):
            return (
                f"{h} than {n} years ago.",
                f"Every {season} since {ys[k]} had {w} green than every {season} from {ys[0]} to {ys[k - 1]}.",
                sign,
            )
        return (
            f"{h} than {n} years ago.",
            f"Three-year average: {num(a)} at the start, {num(b)} now. Single years go up and down.",
            sign,
        )
    if abs(b - a) <= max(np.ptp(p[:3]), np.ptp(p[-3:])) and max(abs(b - a), abs(p[-1] - p[0])) <= max(
        1, 0.1 * np.mean(p)
    ):
        return (
            f"About as green as {n} years ago.",
            f"The difference is no bigger than the change from one {season} to the next.",
            0,
        )
    return (
        f"No clear change in {n} years.",
        f"Green goes up and down from one {season} to the next, with no steady direction.",
        0,
    )


def city(z, s, y, show=()):
    """The map of one year: green, water, everything else in grey."""
    lum = np.nan_to_num(z[f"{y}_rgb"].astype("f4").mean(-1))
    ref = np.nan_to_num(z[f"{s['ys'][0]}_rgb"].astype("f4").mean(-1))[s["land"]]
    lo, hi = np.percentile(ref, [1, 99.3])
    g = np.clip((lum - lo) / (hi - lo), 0, 1) ** 0.8
    im = (0.44 + 0.46 * g)[..., None] * np.array([1, 0.985, 0.95])
    im[s["wat"]] = np.array(WATER) / 255
    im[s["G"][y]] = np.array(GREEN) / 255
    if "gone" in show:
        im[s["gone"] & ~s["G"][y]] = np.array(RED) / 255
    if "came" in show:
        im[s["came"] & s["G"][y]] = np.array(NEW) / 255
    return Image.fromarray((np.clip(im, 0, 1) * 255).astype(np.uint8))


def spot(s, w, h, mark):
    """The w x h pixel window with the largest share of changed land."""
    f = uniform_filter(mark.astype("f4"), (h, w))
    m = 8
    f[: h // 2 + m] = f[-h // 2 - m :] = 0
    f[:, : w // 2 + m] = f[:, -w // 2 - m :] = 0
    i, j = np.unravel_index(f.argmax(), f.shape)
    return (j - w // 2, i - h // 2, j - w // 2 + w, i - h // 2 + h)


def where(box, n):
    """Where the close-up lies, seen from the centre."""
    x, y = ((box[0] + box[2]) / 2 - n / 2) / 100, (n / 2 - (box[1] + box[3]) / 2) / 100
    d = math.hypot(x, y)
    c = ("north", "north-east", "east", "south-east", "south", "south-west", "west", "north-west")[
        round(math.degrees(math.atan2(x, y)) / 45) % 8
    ]
    return f"{d:.0f} km {c} of the centre" if d >= 1.5 else "in the centre"


def fit(d, t, name, size, width):
    """The largest font, up to size, that keeps the text inside the width."""
    while d.textlength(t, font(name, size)) > width:
        size -= 2
    return font(name, size)


def story(name, country, z, s, path, season="summer", km=30):
    """Draw and save the poster. Returns the box of the close-up."""
    W, M, GAP = 2400, 120, 60
    P = (W - 2 * M - GAP) // 2
    CH = 860
    H = 4200
    page = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(page)
    R, B, S = "Archivo-Regular", "Archivo-SemiBold", "BigShoulders-Black"
    ys = s["ys"]
    y0, y1 = ys[0], ys[-1]
    head, line, sign = words(s, season)
    show = {-1: ("gone",), 0: ("gone", "came"), 1: ("came",)}[sign]
    dens = lambda k: uniform_filter(s[k].astype("f4"), (round(340 * CH / P), 340)).max()
    r = s["gain_km2"] / max(s["lost_km2"], 0.01)
    near = sign or (1 if r > 1.25 else -1 if r < 0.8 else -1 if dens("gone") >= dens("came") else 1)
    s["near"] = near
    mark = s["gone" if near < 0 else "came"]
    X = (M, M + P + GAP)
    n = s["land"].shape[0]
    f = fit(d, name.upper(), S, 400, W - 2 * M)
    d.text((M, 420), name.upper(), font=f, fill=INK, anchor="ls")
    d.text((M, 580), head, font=fit(d, head, B, 124, W - 2 * M), fill=INK, anchor="ls")
    d.text((M, 672), line, font=fit(d, line, R, 66, W - 2 * M), fill=SOFT, anchor="ls")
    y = 930
    box = spot(s, 340, round(340 * CH / P), mark)
    for x, yr in zip(X, (y0, y1)):
        d.text((x, y - 34), str(yr), font=font(S, 170), fill=INK, anchor="ls")
        d.text((x + P, y - 34), f"{num(s['pct'][yr])} green", font=font(B, 82), fill=INK, anchor="rs")
        page.paste(city(z, s, yr, show if yr == y1 else ()).resize((P, P), Image.LANCZOS), (x, y))
        k = P / n
        q = [x + box[0] * k - 6, y + box[1] * k - 6, x + box[2] * k + 6, y + box[3] * k + 6]
        d.rectangle([q[0] - 5, q[1] - 5, q[2] + 5, q[3] + 5], outline=BG, width=5)
        d.rectangle(q, outline=(255, 255, 255), width=9)
    y += P + 78
    lf = font(R, 54)
    right = {
        -1: ((RED, "Red: used to be green, not any more"),),
        1: ((NEW, "Yellow: new green"),),
        0: ((RED, "Red: green lost"), (NEW, "Yellow: new green")),
    }[sign]
    for i, (c, t) in enumerate(((GREEN, "Green: trees, grass, crops"),) + right):
        x = M if i == 0 else X[1] + (i - 1) * 530
        d.rounded_rectangle((x, y - 42, x + 48, y + 6), 8, fill=c)
        d.text((x + 70, y), t, font=lf, fill=INK, anchor="ls")
    lost, new = num(s["lost_km2"], " km²"), num(s["gain_km2"], " km²")
    y += 88
    d.text(
        (M, y),
        (
            f"{new} of new green appeared. {lost} of green disappeared elsewhere."
            if sign > 0
            else f"{lost} of green disappeared. {new} of new green appeared elsewhere."
        ),
        font=lf,
        fill=SOFT,
        anchor="ls",
    )
    y += 200
    d.text((M, y), "Look closer", font=font(S, 130), fill=INK, anchor="ls")
    d.text((W - M, y), f"The white box: where {PLACE[near]}", font=lf, fill=SOFT, anchor="rs")
    y += 44
    for x, yr in zip(X, (y0, y1)):
        page.paste(
            Image.fromarray((natural(z[f"{yr}_rgb"], z[f"{y0}_rgb"]) * 255).astype(np.uint8))
            .crop(box)
            .resize((P, CH), Image.LANCZOS),
            (x, y),
        )
        d.rectangle((x, y, x + 236, y + 118), fill=BG)
        d.text((x + 22, y + 100), str(yr), font=font(S, 104), fill=INK, anchor="ls")
    y += CH + 150
    d.text((M, y), "How much of the land was green, year by year", font=font(B, 62), fill=INK, anchor="ls")
    base = y + 420
    top = max(s["pct"].values())
    g = 26
    bw = (W - 2 * M - g * (len(ys) - 1)) / len(ys)
    for i, yr in enumerate(ys):
        x = M + i * (bw + g)
        v = s["pct"][yr]
        h = v / top * 290
        d.rounded_rectangle((x, base - h, x + bw, base), 10, fill=GREEN)
        d.rectangle((x, base - 12, x + bw, base), fill=GREEN)
        d.text((x + bw / 2, base - h - 16), num(v), font=font(B, 56), fill=INK, anchor="ms")
        d.text((x + bw / 2, base + 60), str(yr), font=font(R, 50), fill=SOFT, anchor="ms")
    y = base + 150
    ff = font(R, 34)
    foot = (
        f"{country}. {km} x {km} km around the centre, water left out. The white box is {where(box, n)}. Disappeared and new green: {ys[0]}–{ys[2]} against {ys[-3]}–{ys[-1]}. "
        f"Farmland counts, so dry years and crop changes matter. Green means NDVI of 0.40 or more in the median of the same {season} weeks each year. The headline says less or more only if a trend test over all years (Kendall, 5% level) agrees. "
        f"Contains modified Copernicus Sentinel-2 data {ys[0]}–{ys[-1]}."
    ).replace(" x ", " × ")
    t = ""
    for w in foot.split():
        if d.textlength(t + " " + w, ff) > W - 2 * M:
            d.text((M, y), t, font=ff, fill=DIM, anchor="ls")
            t, y = w, y + 48
        else:
            t = (t + " " + w).strip()
    d.text((M, y), t, font=ff, fill=DIM, anchor="ls")
    assert y < H - 60
    page.save(path, optimize=True, dpi=(200, 200))
    return box


def years_gif(name, z, s, box, path, season="summer"):
    """The close-up, one frame per year."""
    w, h = 1000, round(1000 * (box[3] - box[1]) / (box[2] - box[0]))
    ys = s["ys"]
    fr = []
    for yr in ys:
        im = Image.new("RGB", (w + 80, h + 330), BG)
        d = ImageDraw.Draw(im)
        d.text((40, 150), name.upper(), font=font("BigShoulders-Black", 150), fill=INK, anchor="ls")
        d.text((w + 40, 150), str(yr), font=font("BigShoulders-Black", 150), fill=INK, anchor="rs")
        im.paste(
            Image.fromarray((natural(z[f"{yr}_rgb"], z[f"{ys[0]}_rgb"]) * 255).astype(np.uint8))
            .crop(box)
            .resize((w, h), Image.LANCZOS),
            (40, 190),
        )
        k = (w + 10) / len(ys)
        for i, v in enumerate(ys):
            d.rounded_rectangle(
                (40 + i * k, h + 222, 40 + (i + 1) * k - 10, h + 236),
                7,
                fill=GREEN if v <= yr else (44, 52, 58),
            )
        d.text(
            (40, h + 292),
            f"Where {PLACE[s['near']]}, year by year",
            font=font("Archivo-Regular", 38),
            fill=SOFT,
            anchor="ls",
        )
        fr.append(im)
    pal = Image.new("RGB", (fr[0].width, fr[0].height * 3))
    [pal.paste(fr[i], (0, fr[0].height * j)) for j, i in enumerate((0, len(fr) // 2, -1))]
    pal = pal.quantize(255)
    fr = [f.quantize(palette=pal, dither=Image.Dither.FLOYDSTEINBERG) for f in fr]
    fr[0].save(
        path, save_all=True, append_images=fr[1:], duration=[1400] + [650] * (len(ys) - 2) + [2400], loop=0
    )
