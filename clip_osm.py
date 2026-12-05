"""Preserve the exact OSM snapshot needed for the pilot and a 2.4 km graph buffer."""

from argparse import ArgumentParser
import hashlib
import json
from pathlib import Path

import osmium

from prepare import DATA, DISTRICTS

# This envelope contains both districts and every graph buffer used in the report.
BOUNDS = (37.64, 55.58, 37.85, 55.71)


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("target", type=Path, nargs="?", default=DATA / "pilot.osm.pbf")
    args = parser.parse_args()
    with osmium.io.Reader(args.source) as reader:
        source_date = reader.header().get("osmosis_replication_timestamp")
    xmin, ymin, xmax, ymax = BOUNDS
    def in_bounds(lon, lat):
        return xmin <= lon <= xmax and ymin <= lat <= ymax

    selected = osmium.filter.KeyFilter("highway", "railway", "shop", "amenity", "building", "boundary")
    with osmium.BackReferenceWriter(args.target, args.source, remove_tags=False, relation_depth=2) as writer:
        for record in osmium.FileProcessor(args.source).with_locations().with_filter(selected):
            if record.is_relation() and record.id in DISTRICTS:
                writer.add(record)
            elif record.is_node() and in_bounds(record.lon, record.lat):
                writer.add(record)
            elif record.is_way() and any(n.location.valid() and in_bounds(n.lon, n.lat) for n in record.nodes):
                writer.add(record)
    manifest = dict(source_url="https://download.bbbike.org/osm/bbbike/Moscow/Moscow.osm.pbf",
                    source_date=source_date, bounds=list(BOUNDS),
                    source_sha256=sha256(args.source), clip_sha256=sha256(args.target))
    args.target.with_suffix(".json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(args.target.name, args.target.stat().st_size, "bytes")


if __name__ == "__main__":
    main()
