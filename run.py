"""Estimate pickup-point coverage, entry scores and closure impact."""

from argparse import ArgumentParser
import csv
from dataclasses import dataclass
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import osmium
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree
import shapely
from shapely.geometry import shape
from shapely.strtree import STRtree

from network import TO_XY, TO_WGS, attach, extract, nearest_sources, xy
from prepare import DATA, ROOT, save_csv, storefront_address

WB, OZON, YANDEX = "Wildberries", "Ozon", "Яндекс Маркет"
MODELS = ("straight", "walk", "metro25", "metro50", "metro100", "metro50_800",
          "metro50_1200", "pool_wb_ozon", "pool_all", "pool_wb_ozon_50", "pool_all_50")
EPS = 0.01  # Differences smaller than one centimetre count as ties.

@dataclass(frozen=True)
class Points:
    rows: list
    coords: np.ndarray
    nodes: np.ndarray
    offsets: np.ndarray

    def select(self, mask):
        return Points([self.rows[i] for i in np.flatnonzero(mask)],
                      self.coords[mask], self.nodes[mask], self.offsets[mask])


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def choose_candidates(retail, facilities, region, grid, residential, vehicles, buildings,
                      screen, check_occupancy):
    facility_groups = {brand: facilities.select(np.array([r["brand"] == brand for r in facilities.rows]))
                       for brand in (WB, OZON, YANDEX)}
    near = {brand: cKDTree(group.coords).query(retail.coords) for brand, group in facility_groups.items()}
    wb_distance = near[WB][0]
    home_distance = cKDTree(residential).query(retail.coords)[0]
    vehicle_distance = cKDTree(vehicles).query(retail.coords)[0]
    tree = STRtree(buildings)
    _, active_buildings = tree.query(shapely.points(facilities.coords), predicate="intersects")
    candidates_inside, candidate_buildings = tree.query(shapely.points(retail.coords), predicate="intersects")
    occupied_building = np.zeros(len(retail.rows), dtype=bool)
    occupied_building[candidates_inside[np.isin(candidate_buildings, active_buildings)]] = True
    address_book = {storefront_address(r["address"]) for r in facilities.rows if r["address"]}
    occupied_address = np.array([bool(r["address"] and storefront_address(r["address"]) in address_book)
                                 for r in retail.rows])
    competitor_near = np.minimum(near[OZON][0], near[YANDEX][0]) < 35
    occupied = occupied_building | occupied_address | competitor_near
    eligible = ((retail.offsets <= 80) & (wb_distance >= 80)
                & shapely.contains_xy(region, *retail.coords.T))
    if screen:
        eligible &= (home_distance <= 250) & (vehicle_distance >= 55)
    selected_before_occupancy = int(eligible.sum())
    if check_occupancy:
        eligible &= ~occupied
    for i, row in enumerate(retail.rows):
        row["nearest_residential_m"] = round(float(home_distance[i]), 1)
        row["nearest_vehicle_site_m"] = round(float(vehicle_distance[i]), 1)
        row["pvz_in_same_osm_building"] = bool(occupied_building[i])
        row["pvz_same_address"] = bool(occupied_address[i])
        row["rival_within_35m"] = bool(competitor_near[i])
        for key, brand in (("wb", WB), ("ozon", OZON), ("yandex", YANDEX)):
            dist, branch = near[brand]
            row[f"nearest_{key}_m"] = round(float(dist[i]), 1)
            row[f"nearest_{key}_address"] = facility_groups[brand].rows[branch[i]]["address"]
    if grid is not None:
        center = np.floor(retail.coords / grid)
        score = np.linalg.norm(retail.coords - grid * (center + 0.5), axis=1)
        ordered = np.lexsort((np.arange(len(score)), score))
        chosen = set()
        for i in ordered:
            if eligible[i]:
                key = tuple(center[i])
                if key in chosen:
                    eligible[i] = False
                chosen.add(key)
    for row, flag in zip(retail.rows, eligible):
        row["selected"] = bool(flag)
    return retail.select(eligible), selected_before_occupancy


def nearest_wb_index(owner_node, points):
    index = {}
    for i in np.argsort(points.offsets, kind="stable"):
        index.setdefault(points.nodes[i], i)
    return np.array([index[n] for n in owner_node])


def baseline(graph, homes, facilities, with_owner=False):
    if with_owner:
        dist, owner = nearest_sources(graph, facilities.nodes, facilities.offsets, with_owner=True)
        return dist[homes.nodes] + homes.offsets, nearest_wb_index(owner[homes.nodes], facilities)
    dist = nearest_sources(graph, facilities.nodes, facilities.offsets)
    return dist[homes.nodes] + homes.offsets


def metro_paths(graph, homes, exits, wb):
    distance, owner = nearest_sources(graph, exits.nodes, exits.offsets, with_owner=True)
    station_for_home = owner[homes.nodes]
    base = np.full(len(homes.nodes), np.nan)
    direct = np.full(len(homes.nodes), np.nan)
    groups = []
    eligible = (distance[homes.nodes] + homes.offsets) <= 1200
    for node in np.unique(station_for_home[eligible]):
        idx = np.flatnonzero((station_for_home == node) & eligible)
        from_metro = dijkstra(graph.sparse, indices=node, directed=True)
        direct[idx] = from_metro[homes.nodes[idx]]
        from_wb = nearest_sources(graph, wb.nodes, from_metro[wb.nodes] + 2 * wb.offsets)
        base[idx] = np.maximum(0, from_wb[homes.nodes[idx]] - direct[idx])
        groups.append((node, idx))
    return distance[homes.nodes] + homes.offsets, station_for_home, direct, base, groups


def entry_costs(candidates, graph, homes, exits, facilities, weights, output):
    wb = facilities.select(np.array([row["brand"] == WB for row in facilities.rows]))
    oz = facilities.select(np.array([row["brand"] == OZON for row in facilities.rows]))
    ya = facilities.select(np.array([row["brand"] == YANDEX for row in facilities.rows]))
    straight, euclid_owner = cKDTree(wb.coords).query(homes.coords)
    walk, walk_owner = baseline(graph, homes, wb, with_owner=True)
    oz_dist, ya_dist = baseline(graph, homes, oz), baseline(graph, homes, ya)
    pool_two = np.minimum(walk, oz_dist)
    pool_three = np.minimum(pool_two, ya_dist)
    pools = {"pool_wb_ozon": pool_two, "pool_all": pool_three,
             "pool_wb_ozon_50": pool_two, "pool_all_50": pool_three}
    # Allocate ties across brands evenly when measuring geographic presence.
    shares = (np.vstack([walk, oz_dist, ya_dist]) <= pools["pool_all"] + EPS).astype(float)
    shares /= shares.sum(axis=0)
    metro, metro_owner, direct, detour, groups = metro_paths(graph, homes, exits, wb)
    eligible = {radius: (metro <= radius) for radius in (800, 1000, 1200)}
    metro_spec = {"metro25": (0.25, 1000), "metro50": (0.5, 1000), "metro100": (1.0, 1000),
                  "metro50_800": (0.5, 800), "metro50_1200": (0.5, 1200)}
    total = weights.sum()
    rows = []
    for i, candidate in enumerate(candidates.rows):
        from_new = dijkstra(graph.sparse, indices=candidates.nodes[i], directed=True)
        new_walk = from_new[homes.nodes] + homes.offsets + candidates.offsets[i]
        raw_cost = {
            "straight": (2 * straight, 2 * np.linalg.norm(homes.coords - candidates.coords[i], axis=1)),
            "walk": (2 * walk, 2 * new_walk),
            **{name: (2 * base, 2 * new_walk) for name, base in pools.items()},
        }
        new_detour = np.full(len(weights), np.nan)
        for node, idx in groups:
            distance = from_new[node] + from_new[homes.nodes[idx]] - direct[idx]
            new_detour[idx] = np.maximum(0, distance + 2 * candidates.offsets[i])
        difference = {name: before - after for name, (before, after) in raw_cost.items()}
        renewed = difference["walk"]
        metro_gap = np.nan_to_num(detour - new_detour)
        old_score_q = (renewed > EPS).astype(float)
        old_score_s = np.maximum(renewed, 0)
        for name in MODELS:
            if name in metro_spec:
                prop, radius = metro_spec[name]
                mixed = prop * eligible[radius]
                scores_q = (1 - mixed) * old_score_q + mixed * (metro_gap > EPS)
                scores_s = (1 - mixed) * old_score_s + mixed * np.maximum(metro_gap, 0)
            else:
                gap = difference[name]
                min_gain = 100.0 if name.endswith("_50") else EPS
                scores_q = gap > min_gain
                scores_s = np.where(scores_q, gap, 0) if name.endswith("_50") else np.maximum(gap, 0)
            q, s = float(weights @ scores_q), float(weights @ scores_s)
            pool_from_ozon = pool_from_yandex = pool_from_wb = rival_switch = ""
            if name in pools:
                rivals = (oz_dist <= pools[name] + EPS).astype(float)
                own = (walk <= pools[name] + EPS).astype(float)
                third = ((ya_dist <= pools[name] + EPS).astype(float)
                         if name.startswith("pool_all") else np.zeros(len(weights)))
                rival_weight = weights * scores_q / (rivals + own + third)
                pool_from_ozon, pool_from_wb, pool_from_yandex = [
                    float(rival_weight @ brand) for brand in (rivals, own, third)
                ]
                rival_switch = pool_from_ozon + pool_from_yandex
            rows.append(dict(model=name, candidate_id=candidate["osm_id"], name=candidate["name"],
                             address=candidate["address"], district=candidate["district"],
                             lon=candidate["lon"], lat=candidate["lat"], capture_people=q,
                             capture_pct=100 * q / total, savings_person_m=s,
                             mean_saving_m=s / total,
                             nearest_residential_m=candidate["nearest_residential_m"],
                             nearest_vehicle_site_m=candidate["nearest_vehicle_site_m"],
                             from_ozon=pool_from_ozon,
                             from_yandex=pool_from_yandex, from_wb=pool_from_wb, rival_switch=rival_switch))
    assert all(0 <= row["capture_people"] <= total + 1e-6 for row in rows)
    assert all(row["mean_saving_m"] >= 0 for row in rows)
    records = []
    for i, home in enumerate(homes.rows):
        records.append(dict(**home, euclidean_wb=wb.rows[euclid_owner[i]]["pvz_id"],
                            walking_wb=wb.rows[walk_owner[i]]["pvz_id"],
                            euclidean_m=straight[i], walking_m=walk[i], metro_walk_m=metro[i],
                            metro_node=metro_owner[i], metro_pickup_detour_m=detour[i]))
    if output:
        save_csv(output / "accessibility.csv", records)
    metrics = dict(
        people_included=float(total),
        weighted_mean_euclid_m=float(weights @ straight / total),
        weighted_mean_walk_m=float(weights @ walk / total),
        weighted_share_wb_changed_after_routing=float(100 * (weights @ (euclid_owner != walk_owner)) / total),
        metro_eligible_pct={radius: float(100 * (weights @ flag) / total) for radius, flag in eligible.items()},
        metro_effective_exits=len(groups),
        brands_in_range_pct={radius: {
            f"{count}_brands": float(100 * (weights @ ((np.vstack((walk, oz_dist, ya_dist)) <= radius)
                                                        .sum(axis=0) == count)) / total)
            for count in range(4)} for radius in (500, 1000)},
        network_coverage_pct={brand: {radius: float(100 * (weights @ (dist <= radius)) / total)
                                      for radius in (500, 1000)}
                              for brand, dist in zip((WB, OZON, YANDEX), (walk, oz_dist, ya_dist))},
        pooled_presence_pct={brand: float(100 * (weights @ share) / total)
                             for brand, share in zip((WB, OZON, YANDEX), shares)},
    )
    return rows, metrics, wb, walk, walk_owner


def rankings(rows):
    by_model = {}
    for model in MODELS:
        by_model[model] = [row for row in rows if row["model"] == model]
    top = []
    for model, records in by_model.items():
        objectives = [("private", "capture_people"), ("access", "savings_person_m")]
        if model.startswith("pool_"):
            objectives.append(("rival", "rival_switch"))
        for label, key in objectives:
            ordered = sorted(records, key=lambda row: (-row[key], row["candidate_id"]))
            for index, row in enumerate(ordered, 1):
                row[f"rank_{label}"] = index
            chosen = []
            for row, coords in zip(ordered, xy(ordered)):
                if any(np.linalg.norm(coords - former) < 300 for former in chosen):
                    continue
                chosen.append(coords)
                top.append(dict(model=model, criterion=label, zone_rank=len(chosen),
                                candidate_id=row["candidate_id"]))
                if len(chosen) == 5:
                    break
    lookup = {(row["model"], row["candidate_id"]): row for row in rows}
    for row in rows:
        row.setdefault("rank_rival", "")
    return [dict(**lookup[t["model"], t["candidate_id"]], criterion=t["criterion"],
                 zone_rank=t["zone_rank"]) for t in top]


def closure_costs(graph, homes, weights, wb, walk, owner, region):
    closures = []
    inside = shapely.contains_xy(region, *wb.coords.T)
    for i in np.flatnonzero(inside):
        assigned = owner == i
        keep = np.arange(len(wb.nodes)) != i
        alternate = nearest_sources(graph, wb.nodes[keep], wb.offsets[keep])
        delta = np.maximum(alternate[homes.nodes] + homes.offsets - walk, 0)
        changed = delta > EPS
        boundary = float(shapely.Point(wb.coords[i]).distance(region.boundary))
        closures.append(dict(**wb.rows[i], assigned_people=float(weights @ assigned),
                             longer_path_people=float(weights @ changed),
                             mean_added_roundtrip_m=float(2 * (weights @ delta) / weights.sum()),
                             max_added_roundtrip_m=float(2 * delta.max()),
                             boundary_distance_m=boundary))
    return sorted(closures, key=lambda row: (row["mean_added_roundtrip_m"],
                                              row["longer_path_people"], row["pvz_id"]))


def passenger_flow(archive, station_names):
    records = []
    with ZipFile(archive) as source, source.open(source.namelist()[0]) as member:
        rows = csv.DictReader(io.TextIOWrapper(member, encoding="utf-8-sig"), delimiter=";")
        next(rows)
        for row in rows:
            name = row["Metro station name"]
            if row["Year"] != "2025" or name not in station_names:
                continue
            incoming, outgoing = int(row["Incoming passengers"]), int(row["Outgoing passengers"])
            records.append(dict(station=name, line=row["Line name"], year=2025,
                                quarter=row["Quarter"], entries=incoming, exits=outgoing,
                                review="check" if min(incoming, outgoing) <= 0 or
                                max(incoming, outgoing) > 3 * min(incoming, outgoing) else ""))
    return records


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--osm", type=Path, default=DATA / "pilot.osm.pbf")
    parser.add_argument("--out", type=Path, help="Defaults to results or results/address_check")
    parser.add_argument("--buffer", type=int, default=2400)
    parser.add_argument("--grid", type=int, default=200)
    parser.add_argument("--snap", type=int, default=100)
    parser.add_argument("--raw-candidates", action="store_true")
    parser.add_argument("--allow-occupied", action="store_true")
    parser.add_argument("--extra-pvz", type=Path,
                        help="A separate set of disputed or newly listed branches for a sensitivity run")
    parser.add_argument("--address-list", type=Path,
                        help="Test the listed OSM building ways without thinning them by grid")
    parser.add_argument("--residential-demand", action="store_true")
    parser.add_argument("--summary-only", action="store_true")
    args = parser.parse_args()
    if args.out is None:
        args.out = ROOT / "results"
        if args.address_list:
            args.out /= "address_check"
    args.out.mkdir(parents=True, exist_ok=True)
    features = json.loads((DATA / "boundaries.geojson").read_text())["features"]
    regions = {f["properties"]["name"]: shapely.transform(shape(f["geometry"]), TO_XY,
                                                          interleaved=False) for f in features[1:]}
    region = shapely.union_all(list(regions.values()))
    limits = region.buffer(args.buffer).envelope
    homes = read_csv(DATA / "pilot_population.csv")
    facilities = read_csv(DATA / "pvz_wb_ozon.csv") + read_csv(DATA / "competition_yandex.csv")
    if args.extra_pvz:
        facilities += read_csv(args.extra_pvz)
    facilities = [row for row, inside in zip(facilities, shapely.contains_xy(limits, *xy(facilities).T))
                  if inside]
    address_ids = (frozenset(int(row["osm_way_id"]) for row in read_csv(args.address_list))
                   if args.address_list else frozenset())
    graph, exits, retail, stations, residential, vehicles, buildings = extract(
        args.osm, region, args.buffer, address_ids)
    if args.address_list:
        retail = [row for row in retail if row["osm_id"].startswith("w")
                  and int(row["osm_id"][1:]) in address_ids]
        missing = address_ids - {int(row["osm_id"][1:]) for row in retail}
        if missing:
            raise ValueError(f"Building ways missing from the source snapshot: {sorted(missing)}")
    retail = [row for row, inside in zip(retail, shapely.contains_xy(region, *xy(retail).T)) if inside]
    groups = [homes, facilities, exits, retail]
    coordinates = [xy(rows) for rows in groups]
    graph, nodes, offsets = attach(graph, np.concatenate(coordinates))
    cuts = np.cumsum([len(x) for x in groups])[:-1]
    homes, facilities, exits, retail = [
        Points(rows, coords, idx, gap) for rows, coords, idx, gap in
        zip(groups, coordinates, np.split(nodes, cuts), np.split(offsets, cuts))
    ]
    full_people = float(sum(float(row["people"]) for row in homes.rows))
    homes = homes.select(homes.offsets <= args.snap)
    if args.residential_demand:
        homes = homes.select(cKDTree(residential).query(homes.coords)[0] <= 150)
    all_facilities = facilities
    facilities = facilities.select(facilities.offsets <= args.snap)
    exits = exits.select(exits.offsets <= min(args.snap, 80))
    all_weights = np.array([float(row["people"]) for row in homes.rows])
    # Occupied addresses still matter when a storefront fails the routing snap.
    candidates, before_occupancy = choose_candidates(
        retail, all_facilities, region, None if args.address_list else args.grid,
        residential, vehicles, buildings,
        not args.raw_candidates, not args.allow_occupied,
    )
    for row, coord in zip(candidates.rows, candidates.coords):
        row["district"] = next(name for name, poly in regions.items() if shapely.contains_xy(poly, *coord))
    print(f"Network {len(graph.coords):,}, cells {len(homes.rows):,}, anchors {len(candidates.rows):,}",
          flush=True)
    values, metrics, wb, walk, owner = entry_costs(
        candidates, graph, homes, exits, facilities, all_weights,
        None if args.summary_only else args.out,
    )
    top = rankings(values)
    save_csv(args.out / "scores.csv", values)
    save_csv(args.out / "top5_zones.csv", top)
    with osmium.io.Reader(args.osm) as reader:
        osm_date = reader.header().get("osmosis_replication_timestamp")
    if not osm_date and args.osm.with_suffix(".json").exists():
        osm_date = json.loads(args.osm.with_suffix(".json").read_text())["source_date"]
    stats = dict(**metrics, people_source=full_people, cells=len(homes.rows),
                 graph_nodes=len(graph.coords), graph_edges=len(graph.edges),
                 candidate_count=len(candidates.rows), buffer_m=args.buffer,
                 snap_m=args.snap, grid_m=None if args.address_list else args.grid, osm_date=osm_date,
                 residential_candidate_screen=not args.raw_candidates,
                 occupancy_screen=not args.allow_occupied,
                 anchors_before_occupancy=before_occupancy,
                 residential_demand_screen=args.residential_demand,
                 extra_pvz=args.extra_pvz.name if args.extra_pvz else None,
                 city=json.loads((DATA / "input_audit.json").read_text()))
    inside = shapely.contains_xy(region, *facilities.coords.T)
    stats["pilot_brand_counts"] = {name: sum(row["brand"] == name for row, flag in
                                            zip(facilities.rows, inside) if flag)
                                   for name in (WB, OZON, YANDEX)}
    stats["pilot_districts"] = {name: float(sum(float(row["people"]) for row in groups[0]
                                              if row["district"] == name)) for name in regions}
    if not args.summary_only or args.address_list:
        save_csv(args.out / "candidate_audit.csv", (
            {key: row.get(key, "") for key in ["osm_id", "name", "address", "lon", "lat", "district",
             "nearest_residential_m", "nearest_vehicle_site_m", "pvz_in_same_osm_building",
             "pvz_same_address", "rival_within_35m", "nearest_wb_m", "nearest_wb_address",
             "nearest_ozon_m", "nearest_ozon_address", "nearest_yandex_m", "nearest_yandex_address",
             "selected"]} for row in retail.rows
        ))
    if not args.summary_only:
        save_csv(args.out / "closure_audit_wb.csv",
                 closure_costs(graph, homes, all_weights, wb, walk, owner, region))
        save_csv(args.out / "metro_exits.csv", exits.rows)
        names = {row["name"] for row, inside in
                 zip(stations, shapely.distance(shapely.points(xy(stations)), region) <= 1000)
                 if inside and row["name"]}
        if names:
            save_csv(args.out / "station_flow_2025.csv", passenger_flow(DATA / "metro_62743.zip", names))
    (args.out / "summary.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2) + "\n")
    print(f"Outputs in {args.out}")


if __name__ == "__main__":
    main()
