#!/usr/bin/env python3
"""My City From Space: one poster that shows how a city's green cover changed since 2016.

    python my_city.py "Madrid"
    python my_city.py "Paris" --country US              # which Paris
    python my_city.py "Home" --lat 41.30 --lon 69.26    # any point on land

No account and no key. Data: Copernicus Sentinel-2 from Google Cloud's public bucket.
"""

import argparse
import datetime as dt
import json
import sys
import time
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from mycity.season import baseline, choose, months_for, yearly
from mycity.sentinel import Area, screen
from mycity.story import measure, story, words, years_gif

FIRST_YEAR = 2016
CENTRES = {  # better centres than the city list has
    "dubai": (25.12, 55.25, "United Arab Emirates"),
    "tashkent": (41.30, 69.26, "Uzbekistan"),
}


def find(name, country):
    """Latitude, longitude and country of a city, from a list that needs no internet."""
    import geonamescache

    g = geonamescache.GeonamesCache()
    C = g.get_countries()
    plain = lambda s: unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().lower().strip()
    q = plain(name)
    hit = [
        c
        for c in g.get_cities().values()
        if plain(c["name"]) in (q, q + " city") or q in map(plain, c["alternatenames"])
    ]
    if country:
        hit = [c for c in hit if c["countrycode"] == country.upper()]
    if q in CENTRES and not country:
        return CENTRES[q]
    if not hit:
        sys.exit(f"{name!r} is not in the offline list of cities. Give --lat and --lon.")
    c = max(hit, key=lambda c: c["population"])
    return c["latitude"], c["longitude"], C[c["countrycode"]]["name"]


def years_to_compare(months):
    """2016 up to the last year whose season is over."""
    today = dt.date.today()
    return range(FIRST_YEAR, today.year + (today.month > months[-1]))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("city", help="name of the city, also the title of the poster")
    p.add_argument("--country", default="", help="two letter code")
    p.add_argument("--lat", type=float, help="latitude of the centre, with --lon")
    p.add_argument("--lon", type=float, help="longitude of the centre, with --lat")
    p.add_argument("--where", default="", help="country name to print, with --lat and --lon")
    p.add_argument("--out", default="out", help="folder for the results")
    p.add_argument("--cache", default="cache", help="folder for data in between")
    p.add_argument(
        "--keep", action="store_true", help="keep that data, about 800 MB a city, to redraw in seconds"
    )
    a = p.parse_args()
    t0 = time.time()
    say = lambda *x: print(f"[{time.time() - t0:4.0f} s]", *x, flush=True)
    lat, lon, country = (
        (a.lat, a.lon, a.where) if a.lat is not None and a.lon is not None else find(a.city, a.country)
    )
    area = Area(lat, lon, 30)
    slug = "".join(c if c.isalnum() else "-" for c in a.city.lower())
    cache = Path(a.cache) / f"{slug}_{lat:.2f}_{lon:.2f}"
    cache.mkdir(parents=True, exist_ok=True)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    months, season = months_for(lat)
    say(f"{a.city}, {country}: {lat:.2f}, {lon:.2f}, {season}, months {months}")
    f = cache / "years.npz"
    g = cache / "dates.json"
    if f.exists() and g.exists():
        z, dates = dict(np.load(f)), json.loads(g.read_text())
    else:
        with ThreadPoolExecutor(3) as ex:
            years = years_to_compare(months)
            scr = dict(zip(years, ex.map(lambda y: screen(area, y, months, cache), years)))
        errors = [s["err"] for v in scr.values() for s in v if "err" in s]
        if len(errors) > sum(map(len, scr.values())) / 2:
            sys.exit(f"Most pictures could not be read. Check the connection and try again. {errors[0]}")
        say("dates over 75% clear:", {y: sum(s["clear"] >= 0.75 for s in v) for y, v in scr.items()})
        picks, targets = choose(scr)
        picks = {y: v for y, v in picks.items() if len(v) > 1}
        have = sorted(picks)
        if len(have) < 7 or have[0] > 2017 or have[-1] < 2025:
            sys.exit(f"Too cloudy: two or more clear pictures only in {have}. This method can't do {a.city}.")
        z = yearly(area, picks, say)
        dates = {
            str(y): [f"{s['date']} {s['clear']:.2f} N{min(map(baseline, s['files'])):04d}" for s in v]
            for y, v in picks.items()
        }
        if a.keep:
            np.savez(f, **z)
            g.write_text(json.dumps(dates))
    say("dates used:", {y: [d[4:8] for d in v] for y, v in dates.items()})
    s = measure(z)
    head, line, sign = words(s, season)
    say(
        head,
        line,
        {y: round(v, 1) for y, v in s["pct"].items()},
        f"lost {s['lost_km2']:.1f} gained {s['gain_km2']:.1f} km2, left out (no data in some year) {s['unseen']:.1%}",
    )
    box = story(a.city, country, z, s, out / f"{slug}.png", season)
    years_gif(a.city, z, s, box, out / f"{slug}.gif", season)
    (out / f"{slug}.json").write_text(
        json.dumps(
            dict(
                city=a.city,
                country=country,
                lat=lat,
                lon=lon,
                season=season,
                headline=head,
                sentence=line,
                green_percent=s["pct"],
                lost_km2=s["lost_km2"],
                gained_km2=s["gain_km2"],
                dates=dates,
            ),
            indent=1,
        )
    )
    say("done:", out / f"{slug}.png")


if __name__ == "__main__":
    main()
