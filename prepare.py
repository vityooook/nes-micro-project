"""Build the small, publishable model inputs from the original data files."""

from argparse import ArgumentParser
import csv
import json
from pathlib import Path
import re
import unicodedata

import numpy as np
import osmium
from pyproj import Transformer
import rasterio
from rasterio.windows import from_bounds
from shapely import contains_xy, from_wkb
from shapely.geometry import mapping, shape
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parent
DATA = ROOT / "data"
ARCHIVE = PROJECT / "archive" / "previous_2026-12-05"
DISTRICTS = {455222: "Марьино", 531287: "Братеево"}
BRANDS = {
    "wildberries": "Wildberries",
    "ozon": "Ozon",
    "yandex_market": "Яндекс Маркет",
}
TO_METRES = Transformer.from_crs(4326, 32637, always_xy=True).transform


def save_csv(path, rows):
    """Write a small tabular artifact with consistent encoding and columns."""
    rows = list(rows)
    if not rows:
        raise ValueError(f"No data for {path.name}")
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def district_geometry(osm_file):
    factory = osmium.geom.WKBFactory()
    polygons = {}
    for area in osmium.FileProcessor(osm_file).with_areas():
        if area.is_area() and not area.from_way() and area.orig_id() in DISTRICTS:
            polygons[area.orig_id()] = from_wkb(bytes.fromhex(factory.create_multipolygon(area)))
            if len(polygons) == len(DISTRICTS):
                break
    if set(polygons) != set(DISTRICTS) or not all(p.is_valid for p in polygons.values()):
        raise ValueError("Incomplete district boundaries in the PBF")
    return polygons


def write_geometry(path, features):
    collection = {
        "type": "FeatureCollection",
        "features": [
            {"type": "Feature", "properties": properties, "geometry": mapping(geometry)}
            for properties, geometry in features
        ],
    }
    path.write_text(json.dumps(collection, ensure_ascii=False, separators=(",", ":")) + "\n")


def normal_address(address):
    address = unicodedata.normalize("NFKC", address.casefold()).replace("ё", "е")
    address = re.sub(r"\b(россия|москва|город|г\.|улица|ул\.|дом|д\.)\b", " ", address)
    return "".join(character for character in address if character.isalnum())


def storefront_address(address):
    """Canonical address for comparing business positions across sources."""
    address = unicodedata.normalize("NFKC", address.casefold()).replace("ё", "е")
    address = re.sub(r"\b(?:россия|москва|город|г|улица|ул|дом|д)\b\.?", " ", address)
    address = re.sub(r"(?:корпус|корп\.?)(?=\s*\d)", "к", address)
    address = re.sub(r"(?:строение|стр\.?)(?=\s*\d)", "с", address)
    return "".join(character for character in address if character.isalnum())


def clean_facilities(originals, city):
    by_brand = {}
    stats = {}
    for slug, brand in BRANDS.items():
        rows = []
        outside = 0
        with (originals / f"main_{slug}.csv").open(encoding="utf-8-sig", newline="") as src:
            for row in csv.DictReader(src, delimiter=";"):
                if row["active_for_competition"].strip().lower() not in {"true", "1"}:
                    continue
                try:
                    lon, lat = float(row["lon"]), float(row["lat"])
                except ValueError:
                    continue
                if not contains_xy(city, lon, lat):
                    outside += 1
                    continue
                rows.append(dict(pvz_id=row["base_id"], brand=brand, address=row["address"],
                                 lon=lon, lat=lat, captured_at=row["registry_captured_at"],
                                 source=row["registry_origin"], duplicate_ids=""))
        rows.sort(key=lambda row: row["pvz_id"])
        xy = np.column_stack(TO_METRES([r["lon"] for r in rows], [r["lat"] for r in rows]))
        addresses = [normal_address(r["address"]) for r in rows]
        duplicates = {}
        for i, j in sorted(cKDTree(xy).query_pairs(25)):
            if addresses[i] and addresses[i] == addresses[j]:
                first = duplicates.get(i, i)
                duplicates[j] = first
        for j, first in duplicates.items():
            kept = rows[first]
            kept["duplicate_ids"] = "|".join(filter(None, (kept["duplicate_ids"], rows[j]["pvz_id"])))
        by_brand[slug] = [row for i, row in enumerate(rows) if i not in duplicates]
        stats[brand] = dict(retained=len(by_brand[slug]), outside_city=outside, merged=len(duplicates))
    save_csv(DATA / "pvz_wb_ozon.csv", by_brand["wildberries"] + by_brand["ozon"])
    save_csv(DATA / "competition_yandex.csv", by_brand["yandex_market"])
    return stats


def population_cells(raster, districts, city):
    population = []
    city_total = 0.0
    with rasterio.open(raster) as src:
        for index, (district_id, polygon) in enumerate([(102269, city), *districts.items()]):
            window = from_bounds(*polygon.bounds, transform=src.transform)
            r0, c0 = max(0, int(np.floor(window.row_off))), max(0, int(np.floor(window.col_off)))
            r1 = min(src.height, int(np.ceil(window.row_off + window.height)))
            c1 = min(src.width, int(np.ceil(window.col_off + window.width)))
            values = src.read(1, window=rasterio.windows.Window(c0, r0, c1 - c0, r1 - r0))
            ri, ci = np.where(np.isfinite(values) & (values > 0) & (values != src.nodata))
            rr, cc = ri + r0, ci + c0
            lon, lat = src.transform * (cc + 0.5, rr + 0.5)
            mask = contains_xy(polygon, lon, lat)
            significant = values[ri[mask], ci[mask]]
            if index == 0:
                city_total = float(significant.sum(dtype="float64"))
            else:
                population.extend(
                    dict(cell_id=f"{r}:{c}", district=DISTRICTS[district_id],
                         lon=round(x, 8), lat=round(y, 8), people=float(w))
                    for r, c, x, y, w in zip(rr[mask], cc[mask], lon[mask], lat[mask], significant)
                )
    save_csv(DATA / "pilot_population.csv", population)
    return city_total


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--osm", type=Path, required=True)
    parser.add_argument("--originals", type=Path, default=ARCHIVE / "data")
    parser.add_argument("--city", type=Path,
                        default=ARCHIVE / "analysis_2026-12-04" / "sources" / "moscow_osm_r102269.json",
                        help="Nominatim JSON for OSM R102269")
    parser.add_argument("--raster", type=Path,
                        default=ARCHIVE / "rus_pop_2025_CN_100m_R2025A_v1.tif")
    parser.add_argument("--ring", type=Path, default=DATA / "mkad.geojson")
    args = parser.parse_args()
    DATA.mkdir(exist_ok=True)
    ring = shape(json.loads(args.ring.read_text())["geometry"])
    city = shape(json.loads(args.city.read_text())[0]["geojson"]).intersection(ring)
    districts = {key: geometry.intersection(city) for key, geometry in district_geometry(args.osm).items()}
    write_geometry(DATA / "boundaries.geojson", [
        ({"name": "Москва внутри МКАД", "osm_id": 102269}, city),
        *(({"name": DISTRICTS[key], "osm_id": key}, polygon) for key, polygon in districts.items()),
    ])
    stats = clean_facilities(args.originals, city)
    people = population_cells(args.raster, districts, city)
    (DATA / "input_audit.json").write_text(json.dumps(
        {"city_population_worldpop": people, "facilities": stats},
        ensure_ascii=False, indent=2) + "\n")
    print(stats)


if __name__ == "__main__":
    main()
