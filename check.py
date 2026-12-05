"""Check the model outputs and summarize sensitivity runs."""

from argparse import ArgumentParser
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
from scipy.sparse.csgraph import dijkstra

from network import make_graph, nearest_sources, xy
from prepare import DATA, ROOT, save_csv
from run import MODELS, read_csv


def check_distances():
    """Compare the weighted multi-source graph calculation to brute force."""
    graph = make_graph(np.array([[0., 0.], [1., 0.], [3., 0.], [4., 0.], [6., 0.]]),
                       [(0, 1), (1, 2), (2, 3), (3, 4)])
    vertices, access = np.array([0, 2, 4]), np.array([.4, .2, 0.])
    by_station = dijkstra(graph.sparse, indices=vertices, directed=True)
    actual, owner = nearest_sources(graph, vertices, access, with_owner=True)
    expected = by_station + access[:, None]
    np.testing.assert_allclose(actual, expected.min(axis=0))
    np.testing.assert_array_equal(owner, vertices[expected.argmin(axis=0)])
    metro = dijkstra(graph.sparse, indices=1, directed=True)
    seed_bonus = metro[vertices] + 2 * access
    computed = nearest_sources(graph, vertices, seed_bonus) - metro
    exact = (by_station + seed_bonus[:, None]).min(axis=0) - metro
    np.testing.assert_allclose(computed, exact)
    assert np.all(computed >= 0)


def verify_results(results):
    rows = read_csv(results / "scores.csv")
    lookup = {(row["model"], row["candidate_id"]): row for row in rows}
    assert len(lookup) == len(rows)
    stats = json.loads((results / "summary.json").read_text())
    assert len(lookup) == stats["candidate_count"] * len(MODELS)
    total = stats["people_included"]
    for row in rows:
        q, s = float(row["capture_people"]), float(row["savings_person_m"])
        assert 0 <= q <= total and 0 <= s
        assert np.isclose(float(row["mean_saving_m"]), s / total)
        assert np.isclose(float(row["capture_pct"]), 100 * q / total)
        if row["model"].startswith("pool"):
            assert np.isclose(q, sum(float(row[key]) for key in ("from_wb", "from_ozon", "from_yandex")))
            assert np.isclose(float(row["rival_switch"]), float(row["from_ozon"]) + float(row["from_yandex"]))
            if row["model"].endswith("_50"):
                assert q <= float(lookup[row["model"][:-3], row["candidate_id"]]["capture_people"]) + 1e-8
        if row["model"] in {"metro25", "metro50"}:
            prop = .25 if row["model"] == "metro25" else .50
            for key in ("capture_people", "savings_person_m"):
                initial = float(lookup["walk", row["candidate_id"]][key])
                final = float(lookup["metro100", row["candidate_id"]][key])
                assert np.isclose(float(row[key]), (1 - prop) * initial + prop * final)
    top = read_csv(results / "top5_zones.csv")
    for model in MODELS:
        criteria = ["private", "access", "rival"] if model.startswith("pool") else ["private", "access"]
        for criterion in criteria:
            choices = [r for r in top if r["model"] == model and r["criterion"] == criterion]
            assert len(choices) == 5 and int(choices[0][f"rank_{criterion}"]) == 1
            coords = xy(choices)
            i, j = np.triu_indices(5, k=1)
            assert np.min(np.linalg.norm(coords[i] - coords[j], axis=1)) >= 300
    homes = read_csv(results / "accessibility.csv")
    assert len(homes) == stats["cells"]
    assert np.isclose(sum(float(h["people"]) for h in homes), total)
    closed = read_csv(results / "closure_audit_wb.csv")
    assert len(closed) == stats["pilot_brand_counts"]["Wildberries"]
    assert all(0 <= float(r["mean_added_roundtrip_m"]) <= float(r["max_added_roundtrip_m"]) for r in closed)
    flows = read_csv(results / "station_flow_2025.csv")
    assert len(flows) == len({(r["station"], r["line"], r["quarter"]) for r in flows})
    assert any(r["station"] == "Алма-Атинская" and r["quarter"] == "I квартал" and
               r["review"] == "check" for r in flows)
    if stats.get("occupancy_screen"):
        screened = [r for r in read_csv(results / "candidate_audit.csv") if r["selected"] == "True"]
        assert len(screened) == stats["candidate_count"]
        assert all(r["pvz_in_same_osm_building"] == r["pvz_same_address"] ==
                   r["rival_within_35m"] == "False" for r in screened)
    return top


def collect_sensitivity(base, regions, target):
    baseline = {(r["model"], r["criterion"]): r for r in base if r["zone_rank"] == "1"}
    rows = []
    for case, folder in regions:
        summary = json.loads((folder / "summary.json").read_text())
        for row in read_csv(folder / "top5_zones.csv"):
            if row["zone_rank"] != "1":
                continue
            leader = baseline[row["model"], row["criterion"]]
            gap = float(np.linalg.norm(np.diff(xy([row, leader]), axis=0)))
            rows.append(dict(case=case, model=row["model"], criterion=row["criterion"],
                             leader_id=row["candidate_id"], base_leader_id=leader["candidate_id"],
                             district=row["district"], lon=row["lon"], lat=row["lat"],
                             leader_shift_m=round(gap, 3), people=summary["people_included"],
                             candidates=summary["candidate_count"], capture_pct=row["capture_pct"],
                             path_saving_m=row["mean_saving_m"], rival_switch=row["rival_switch"]))
    save_csv(target, rows)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    parser.add_argument("--case", action="append", default=[], metavar="NAME=FOLDER")
    parser.add_argument("--recompute-sensitivity", action="store_true")
    args = parser.parse_args()
    check_distances()
    top = verify_results(args.results)
    if args.case:
        cases = [(name, Path(path)) for name, path in (case.split("=", 1) for case in args.case)]
        collect_sensitivity(top, cases, args.results / "sensitivity.csv")
    if args.recompute_sensitivity:
        cases = {
            "buffer_1600": ["--buffer", "1600"],
            "grid_150": ["--grid", "150"],
            "snap_50": ["--snap", "50"],
            "demand_near_housing": ["--residential-demand"],
            "unscreened_candidates": ["--raw-candidates"],
            "allow_occupied": ["--allow-occupied"],
            "public_branches": ["--extra-pvz", str(DATA / "spot_checks_lyublinskaya.csv")],
        }
        with TemporaryDirectory(prefix="pvz-sensitivity-") as directory:
            folders = []
            for name, flags in cases.items():
                folder = Path(directory) / name
                subprocess.run([sys.executable, str(ROOT / "run.py"), "--osm",
                                str(DATA / "pilot.osm.pbf"), "--out", str(folder),
                                "--summary-only", *flags], check=True)
                folders.append((name, folder))
            collect_sensitivity(top, folders, args.results / "sensitivity.csv")
    print("Graph, scenario, candidate ranking and source checks passed.")


if __name__ == "__main__":
    main()
