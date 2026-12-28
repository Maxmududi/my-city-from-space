# My City From Space

**One command makes a poster of how any city's green cover changed since 2016, from free satellite pictures.**

![Four cities in 2016 and 2026: Cairo, Tashkent, Las Vegas and Dubai](samples/overview.jpg)

No account, no API key, no map service. Type a city name and wait three to five minutes on a fast connection.

## Try your city

```bash
git clone https://github.com/Maxmududi/my-city-from-space
cd my-city-from-space
pip install -r requirements.txt
python my_city.py "Athens"
```

You get three files in `out/`:

| File | What it is |
|---|---|
| `athens.png` | the poster, 2400 × 4200 pixels |
| `athens.gif` | the spot that changed most, year by year |
| `athens.json` | every number and every satellite date behind the poster |

Two cities share a name? Add the country. Want a village or your own street? Give a point.

```bash
python my_city.py "Paris" --country US
python my_city.py "Home" --lat 41.30 --lon 69.26 --where Uzbekistan
```

`python my_city.py --help` shows the rest.

<p align="center"><img src="samples/cairo.gif" width="420" alt="Cairo from 2016 to 2026: fields between two arms of the Nile turn into buildings, and a new bridge appears"></p>

## Ten cities

The share of land that is green, inside a 30 × 30 km square around the centre. Click a name for the full poster.

| City | 2016–18 | 2024–26 | Result |
|---|---|---|---|
| [Athens](samples/athens.jpg) | 23% | 18% | Less green |
| [Beijing](samples/beijing.jpg) | 40% | 51% | Greener, but see the limits |
| [Cairo](samples/cairo.jpg) | 21% | 18% | Less green |
| [Cape Town](samples/cape-town.jpg) | 30% | 34% | No clear change |
| [Dubai](samples/dubai.jpg) | 4.1% | 4.7% | About the same |
| [Istanbul](samples/istanbul.jpg) | 35% | 34% | About the same |
| [Las Vegas](samples/las-vegas.jpg) | 4.7% | 3.3% | Less green |
| [New York](samples/new-york.jpg) | 35% | 35% | About the same |
| [Santiago](samples/santiago.jpg) | 18% | 16% | No clear change |
| [Tashkent](samples/tashkent.jpg) | 36% | 32% | Less green |

[All ten on one picture](samples/ten-cities.jpg)

## How it works

1. **Look.** It checks every Sentinel-2 picture of the area for each year since 2016: summer outside the tropics, the dry season inside them.
2. **Match.** It picks the same three moments of the season in every year, so June is not compared with September. The dates may differ by 8 days, or by 20 at most in a cloudy year.
3. **Clean.** It removes clouds and takes the middle value of the dates.
4. **Count.** Ground is green when its NDVI, a standard plant index, is 0.40 or more. Water is left out. So is ground that is hidden in any of the years.
5. **Test.** The headline says "less green" or "greener" only if a trend test over all the years agrees (Kendall, 5% level). Otherwise the poster says that there is no clear change.

Only the parts of each picture that cover the city are downloaded, straight from Google Cloud's public copy of the Sentinel-2 archive.

## Limits

- **Farmland counts as green.** Dry years and crop changes move the numbers, not only new buildings.
- **Cloudy cities can fail.** London has too few clear pictures in 2016 and 2017. The program says so and stops.
- **Haze hides green.** Beijing's 2016 picture is hazy, so its rise may look bigger than it is.
- **Dry land hides building.** A new district on bare desert does not count as lost green. Dubai is an example.
- **One square for every city.** 30 × 30 km cuts off the edges of very large cities and takes in countryside around small ones.

These posters are a first look, not a scientific study of one city.

## Requirements

Python 3 and an internet connection. Tested on Linux with Python 3.13. A city took three to five minutes on four processor cores with a fast connection. The download is large, 2.7 GB for Athens, so a slow connection takes much longer.

## Credits and licence

- Code: [MIT](LICENSE).
- Satellite data: contains modified Copernicus Sentinel-2 data 2016–2026. Its [licence](https://ads.atmosphere.copernicus.eu/licences/ec-sentinel) lets you share and adapt it. Keep the credit line that is printed on each poster.
- City list: [GeoNames](https://www.geonames.org/), CC BY 4.0, through [geonamescache](https://github.com/yaph/geonamescache).
- Fonts: Archivo and Big Shoulders, SIL Open Font License. The licence texts are in `mycity/fonts`.
