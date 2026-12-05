"""Extract and connect a local pedestrian graph from a fixed OpenStreetMap PBF."""

from dataclasses import dataclass

import numpy as np
import osmium
from pyproj import Transformer
from scipy.sparse import bmat, csr_matrix
from scipy.sparse.csgraph import connected_components, dijkstra
import shapely
from shapely.strtree import STRtree

TO_XY = Transformer.from_crs(4326, 32637, always_xy=True).transform
TO_WGS = Transformer.from_crs(32637, 4326, always_xy=True).transform
WALKABLE = {
    "primary", "primary_link", "secondary", "secondary_link", "tertiary", "tertiary_link",
    "unclassified", "residential", "living_street", "service", "pedestrian", "track",
    "footway", "path", "steps", "cycleway", "crossing", "corridor",
}
PRIVATE = {"private", "no", "customers", "permit", "delivery", "destination"}
FOOT_ALLOWED = {"yes", "designated", "official", "permissive"}
RESIDENTIAL = {"apartments", "residential", "house", "detached", "semidetached_house",
               "terrace", "dormitory"}
VEHICLE_AMENITIES = {"fuel", "car_wash", "charging_station"}
VEHICLE_SHOPS = {"car", "car_repair", "car_parts", "tyres", "motorcycle"}


@dataclass(frozen=True)
class Graph:
    coords: np.ndarray
    edges: np.ndarray
    lengths: np.ndarray
    sparse: csr_matrix


def is_walkable(tags):
    foot = tags.get("foot")
    road = tags.get("highway")
    if not road or foot in {"no", "private", "use_sidepath"}:
        return False
    if road in {"construction", "proposed", "motorway", "motorway_link"}:
        return False
    if tags.get("indoor") == "yes" or tags.get("service") == "private":
        return False
    if tags.get("access") in PRIVATE and foot not in FOOT_ALLOWED:
        return False
    if tags.get("oneway:foot") in {"yes", "1", "-1"}:
        return False
    return road in WALKABLE or foot in FOOT_ALLOWED


def is_retail(tags):
    shop = tags.get("shop")
    return tags.get("access") not in {"private", "no"} and (
        (shop and shop not in {"vacant", "no"}) or tags.get("amenity") == "marketplace"
        or tags.get("building") in {"retail", "commercial", "supermarket"}
    )


def make_graph(coords, edges):
    edges = np.unique(np.sort(np.asarray(edges, dtype=np.int32), axis=1), axis=0)
    edges = edges[edges[:, 0] != edges[:, 1]]
    vectors = coords[edges[:, 1]] - coords[edges[:, 0]]
    lengths = np.maximum(np.linalg.norm(vectors, axis=1), 1e-5)
    u, v = edges.T
    sparse = csr_matrix((np.tile(lengths, 2), (np.r_[u, v], np.r_[v, u])),
                        shape=(len(coords), len(coords)))
    return Graph(coords, edges, lengths, sparse)


def feature(item, lon, lat):
    tags = item.tags
    return dict(osm_id=f"{'n' if item.is_node() else 'w'}{item.id}",
                lon=lon, lat=lat, name=tags.get("name", ""),
                address=" ".join(filter(None, (tags.get("addr:street"), tags.get("addr:housenumber")))))


def extract(osm_file, region, buffer, address_ids=frozenset()):
    bounds = shapely.transform(region.buffer(buffer).envelope, TO_WGS, interleaved=False)
    xmin, ymin, xmax, ymax = bounds.bounds
    coordinates = {}
    pairs = set()
    exits, retail, stations, residential, vehicle_sites, buildings = [], [], [], [], [], []
    tags = osmium.filter.KeyFilter("highway", "railway", "shop", "amenity", "building")
    records = osmium.FileProcessor(osm_file).with_locations().with_filter(tags)

    def within(lon, lat):
        return xmin <= lon <= xmax and ymin <= lat <= ymax

    for item in records:
        if item.is_node():
            lon, lat = item.lon, item.lat
            if not within(lon, lat):
                continue
            if item.tags.get("railway") == "subway_entrance" and (
                item.tags.get("access") not in PRIVATE and item.tags.get("entrance") != "entrance_only"
            ):
                exits.append(feature(item, lon, lat))
            elif item.tags.get("railway") in {"station", "halt"} and item.tags.get("station") == "subway":
                stations.append(feature(item, lon, lat))
            if is_retail(item.tags):
                retail.append(feature(item, lon, lat))
            if item.tags.get("amenity") in VEHICLE_AMENITIES or item.tags.get("shop") in VEHICLE_SHOPS:
                vehicle_sites.append((lon, lat))
        elif item.is_way():
            if is_walkable(item.tags):
                previous = None
                for node in item.nodes:
                    if not node.location.valid() or not within(node.lon, node.lat):
                        previous = None
                        continue
                    coordinates[node.ref] = (node.lon, node.lat)
                    if previous is not None and previous != node.ref:
                        pairs.add(tuple(sorted((previous, node.ref))))
                    previous = node.ref
            home = item.tags.get("building") in RESIDENTIAL
            vehicle = (item.tags.get("amenity") in VEHICLE_AMENITIES
                       or item.tags.get("shop") in VEHICLE_SHOPS)
            shop = is_retail(item.tags) or item.id in address_ids
            building = item.tags.get("building") not in {None, "no", "construction", "proposed"}
            if (home or vehicle or shop or building) and item.is_closed():
                points = [(n.lon, n.lat) for n in list(item.nodes)[:-1] if n.location.valid()]
                if len(points) >= 3 and all(within(*pt) for pt in points):
                    polygon = shapely.Polygon(points)
                    point = polygon.representative_point()
                    if shop:
                        retail.append(feature(item, point.x, point.y))
                    if home:
                        residential.append((point.x, point.y))
                    if vehicle:
                        vehicle_sites.append((point.x, point.y))
                    if building and polygon.is_valid and polygon.area > 0:
                        buildings.append(polygon)

    keys = sorted(coordinates)
    indices = {key: i for i, key in enumerate(keys)}
    coords = np.column_stack(TO_XY(*np.asarray([coordinates[k] for k in keys]).T))
    graph = make_graph(coords, [(indices[u], indices[v]) for u, v in sorted(pairs)])
    _, components = connected_components(graph.sparse, directed=False)
    keep = components == np.argmax(np.bincount(components))
    index = np.cumsum(keep) - 1
    edges = graph.edges[keep[graph.edges[:, 0]]]
    return (make_graph(graph.coords[keep], index[edges]), exits, retail, stations,
            np.column_stack(TO_XY(*np.asarray(residential).T)),
            np.column_stack(TO_XY(*np.asarray(vehicle_sites).T)),
            shapely.transform(np.asarray(buildings, dtype=object), TO_XY, interleaved=False))


def xy(rows):
    return np.column_stack(TO_XY(
        np.array([float(row["lon"]) for row in rows]),
        np.array([float(row["lat"]) for row in rows]),
    ))


def attach(graph, positions):
    """Split segments at their nearest projection points and return connector lengths."""
    a, b = graph.coords[graph.edges].transpose(1, 0, 2)
    segments = shapely.linestrings(np.stack((a, b), axis=1))
    nearest = STRtree(segments).nearest(shapely.points(positions))
    base, vector = a[nearest], (b - a)[nearest]
    normalizer = np.einsum("ij,ij->i", vector, vector)
    normalizer[normalizer == 0] = 1
    t = np.clip(np.einsum("ij,ij->i", positions - base, vector) / normalizer, 0, 1)
    projections = base + t[:, None] * vector
    offsets = np.linalg.norm(positions - projections, axis=1)
    coords = graph.coords.tolist()
    result = np.empty(len(positions), dtype=np.int32)
    inserted = {}
    for idx in np.lexsort((t, nearest)):
        edge, fraction = nearest[idx], t[idx]
        start, end = graph.edges[edge]
        if fraction <= 1e-9:
            result[idx] = start
        elif fraction >= 1 - 1e-9:
            result[idx] = end
        else:
            records = inserted.setdefault(edge, [])
            if records and abs(fraction - records[-1][0]) < 1e-9:
                result[idx] = records[-1][1]
            else:
                result[idx] = len(coords)
                records.append((fraction, len(coords)))
                coords.append(projections[idx].tolist())
    edges = [edge for i, edge in enumerate(graph.edges) if i not in inserted]
    for i, records in inserted.items():
        a, b = graph.edges[i]
        chain = [a, *(node for _, node in records), b]
        edges.extend(zip(chain[:-1], chain[1:]))
    return make_graph(np.asarray(coords), edges), result, offsets


def nearest_sources(graph, nodes, offsets, with_owner=False):
    """Dijkstra with different starting distances, retaining the winning graph node."""
    count = len(graph.coords)
    seeds, inverse = np.unique(nodes, return_inverse=True)
    costs = np.full(len(seeds), np.inf)
    np.minimum.at(costs, inverse, offsets)
    # The virtual source has outbound arcs only. Explicit zeros are valid sparse edges.
    seed_arcs = csr_matrix((costs, (np.zeros(len(seeds), dtype=int), seeds)), shape=(1, count))
    extended = bmat([[graph.sparse, csr_matrix((count, 1))],
                     [seed_arcs, csr_matrix((1, 1))]], format="csr")
    if not with_owner:
        return dijkstra(extended, indices=count)[:count]
    distances, predecessor = dijkstra(extended, indices=count, return_predecessors=True)
    owner = np.full(count + 1, -1, dtype=np.int32)
    for seed in seeds:
        if predecessor[seed] == count:
            owner[seed] = seed
    for start in range(count):
        node = start
        chain = []
        while node >= 0 and node != count and owner[node] < 0:
            chain.append(node)
            node = predecessor[node]
        if node >= 0:
            owner[chain] = owner[node]
    return distances[:count], owner[:count]
