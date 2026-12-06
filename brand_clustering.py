"""Test whether pickup-point brands are spatially mixed beyond a district-level null."""

from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist
import shapely
from shapely.geometry import shape

from network import TO_XY, attach, extract, xy
from prepare import DATA, ROOT, save_csv
from run import OZON, WB, YANDEX, read_csv

BRANDS = (WB, OZON, YANDEX)
DEFAULT_SEED = 20261112
SNAP_LIMIT_M = 100
WALK_BUFFER_M = 2400


def district_points():
    """Select all registry addresses inside the two study districts."""
    features = json.loads((DATA / "boundaries.geojson").read_text())["features"][1:]
    districts = [
        shapely.transform(shape(feature["geometry"]), TO_XY, interleaved=False)
        for feature in features
    ]
    rows = read_csv(DATA / "pvz_wb_ozon.csv") + read_csv(DATA / "competition_yandex.csv")
    positions = xy(rows)
    membership = np.stack([shapely.contains_xy(district, *positions.T) for district in districts])
    in_study = membership.any(axis=0)
    labels = np.array([BRANDS.index(row["brand"]) for row, keep in zip(rows, in_study) if keep])
    return shapely.union_all(districts), positions[in_study], labels, membership[:, in_study].argmax(axis=0)


def median_distances(distances, labels):
    """Median nearest same-brand and other-brand distance, by focal brand."""
    same_brand = labels[:, None] == labels[None, :]
    own = np.where(same_brand, distances, np.inf).min(axis=1)
    rival = np.where(same_brand, np.inf, distances).min(axis=1)
    return np.array([[np.median(own[labels == k]), np.median(rival[labels == k])]
                     for k in range(len(BRANDS))])


def permutation_test(sample, positions, labels, strata, permutations, seed):
    """Shuffle brand labels within districts and test the two directional tails."""
    distances = cdist(positions, positions)
    np.fill_diagonal(distances, np.inf)
    observed = median_distances(distances, labels)
    random = np.random.default_rng(seed)
    district_indices = [np.flatnonzero(strata == district) for district in np.unique(strata)]
    null = np.empty((permutations, len(BRANDS), 2))
    for draw in range(permutations):
        shuffled = labels.copy()
        for indices in district_indices:
            shuffled[indices] = random.permutation(labels[indices])
        null[draw] = median_distances(distances, shuffled)

    # H1 predicts larger distances to the same brand and smaller distances to a rival.
    at_least_as_extreme = np.column_stack((
        (null[:, :, 0] >= observed[:, 0]).sum(axis=0),
        (null[:, :, 1] <= observed[:, 1]).sum(axis=0),
    ))
    simulated_medians = np.median(null, axis=0)
    counts = np.bincount(labels, minlength=len(BRANDS))
    for k, brand in enumerate(BRANDS):
        for j, (neighbor, tail) in enumerate((("same_brand", "greater"), ("other_brand", "less"))):
            extreme = int(at_least_as_extreme[k, j])
            probability = (1 + extreme) / (1 + permutations)
            yield dict(
                sample=sample, points_total=len(labels), brand=brand, brand_points=int(counts[k]),
                neighbor=neighbor, alternative=tail, observed_m=round(observed[k, j], 3),
                null_median_m=round(simulated_medians[k, j], 3), extreme_draws=extreme,
                p_one_sided=probability,
                p_bonferroni=min(1.0, (1 + extreme) * (2 * len(BRANDS)) / (1 + permutations)),
                permutations=permutations, seed=seed,
            )


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--osm", type=Path, default=DATA / "pilot.osm.pbf")
    parser.add_argument("--permutations", type=int, default=999)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "brand_clustering.csv")
    args = parser.parse_args()
    if args.permutations < 1:
        parser.error("--permutations must be positive")
    if args.seed < 0:
        parser.error("--seed must be non-negative")

    region, positions, labels, strata = district_points()
    graph, *_ = extract(args.osm, region, WALK_BUFFER_M)
    _, _, distance_to_network = attach(graph, positions)
    samples = {
        "all_points": np.ones(len(labels), dtype=bool),
        "walk_connected": distance_to_network <= SNAP_LIMIT_M,
    }
    output = []
    for sample, keep in samples.items():
        output.extend(permutation_test(
            sample, positions[keep], labels[keep], strata[keep], args.permutations, args.seed,
        ))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    save_csv(args.out, output)
    print(f"H1: {len(labels)} points before snapping, {samples['walk_connected'].sum()} after. {args.out}")


if __name__ == "__main__":
    main()
