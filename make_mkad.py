"""Generate the boundary inside the MKAD from its OSM road relation."""

from argparse import ArgumentParser
import json
from pathlib import Path

import osmium
import shapely
from shapely.geometry import mapping

from network import TO_XY
from prepare import DATA

RELATION = 2094222


def inner_ring(source):
    relation_filter = osmium.filter.EntityFilter(osmium.osm.RELATION)
    record_ids = osmium.filter.IdFilter({RELATION})
    routes = osmium.FileProcessor(source).with_filter(relation_filter).with_filter(record_ids)
    ways = next(({m.ref for m in r.members if m.type == "w"} for r in routes), None)
    if not ways:
        raise ValueError(f"The input PBF does not contain MKAD relation {RELATION}.")
    way_filter = osmium.filter.EntityFilter(osmium.osm.WAY)
    records = (osmium.FileProcessor(source).with_locations().with_filter(way_filter)
               .with_filter(osmium.filter.IdFilter(ways)))
    segments = [shapely.LineString([(n.lon, n.lat) for n in way.nodes])
                for way in records if all(n.location.valid() for n in way.nodes)]
    faces = shapely.get_parts(shapely.polygonize(segments))
    faces = [face for face in faces if shapely.contains_xy(face, 37.6177, 55.7558)]
    if not faces:
        raise ValueError("The MKAD ways do not form a ring around central Moscow.")
    boundary = min(faces, key=lambda face: face.area)
    area = shapely.transform(boundary, TO_XY, interleaved=False).area / 1e6
    if not boundary.is_valid or not 750 < area < 1000:
        raise ValueError(f"Unexpected MKAD boundary ({area:.1f} km²).")
    return boundary


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("osm", type=Path)
    parser.add_argument("--out", type=Path, default=DATA / "mkad.geojson")
    args = parser.parse_args()
    boundary = inner_ring(args.osm)
    with osmium.io.Reader(args.osm) as reader:
        source_date = reader.header().get("osmosis_replication_timestamp")
    result = {"type": "Feature", "properties": {"osm_relation": RELATION, "source_date": source_date},
              "geometry": mapping(boundary)}
    args.out.write_text(json.dumps(result, separators=(",", ":")) + "\n")
    print(f"Saved MKAD boundary from OSM {RELATION}.")


if __name__ == "__main__":
    main()
