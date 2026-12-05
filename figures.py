"""Generate the three figures used in the report from the saved model outputs."""

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch
import numpy as np
from shapely.geometry import shape
import shapely

from network import TO_XY, xy
from prepare import DATA, ROOT
from run import WB, OZON, YANDEX, read_csv

OUT = ROOT / "figures"
RESULTS = ROOT / "results"
BRAND_COLORS = {WB: "#873f9c", OZON: "#1675b7", YANDEX: "#bd8a12"}


def key_candidates():
    leaders = {(r["model"], r["criterion"], r["zone_rank"]): r["candidate_id"]
               for r in read_csv(RESULTS / "top5_zones.csv")}
    return {letter: leaders[case] for letter, case in {
        "A": ("walk", "access", "1"), "B": ("walk", "private", "1"),
        "C": ("metro50", "private", "1"), "D": ("walk", "access", "2"),
    }.items()}


def projected(feature):
    return shapely.transform(shape(feature["geometry"]), TO_XY, interleaved=False)


def fill_polygon(ax, geometry, color, outline="#a7aeb7", linewidth=.48):
    parts = list(geometry.geoms) if geometry.geom_type == "MultiPolygon" else [geometry]
    for part in parts:
        ax.fill(*np.asarray(part.exterior.coords).T, color, edgecolor=outline, linewidth=linewidth)
        for hole in part.interiors:
            ax.fill(*np.asarray(hole.coords).T, "white", edgecolor=outline, linewidth=linewidth)


def frame(ax, bounds, margin=0):
    xmin, ymin, xmax, ymax = bounds
    ax.set(xlim=(xmin - margin, xmax + margin), ylim=(ymin - margin, ymax + margin), aspect="equal")
    ax.axis("off")


def scale_bar(ax, xmin, ymin, length=1000):
    ax.plot([xmin, xmin + length], [ymin, ymin], color="#343e4a", lw=1.6)
    ax.text(xmin + length / 2, ymin + 95, "1 км", ha="center", color="#343e4a", fontsize=7)


def city_map(city, regions, facilities):
    fig, panels = plt.subplots(1, 3, figsize=(7.1, 2.64), layout="constrained")
    for brand, ax in zip((WB, OZON, YANDEX), panels):
        fill_polygon(ax, city, "#f2f2f2", outline="#cbd0d5", linewidth=.38)
        points = [row for row in facilities if row["brand"] == brand]
        ax.scatter(*xy(points).T, s=.42, color=BRAND_COLORS[brand], edgecolors="none", alpha=.67)
        for region in regions:
            fill_polygon(ax, region, "none", outline="#252932", linewidth=.72)
        frame(ax, city.bounds, margin=1000)
        ax.set_title(f"{brand} · {len(points):,}".replace(",", " "), fontsize=9, pad=2)
    fig.savefig(OUT / "map_networks.png", dpi=242, bbox_inches="tight")
    plt.close(fig)


def pilot_map(regions, facilities, origins, top, candidates):
    labels = {"A": ("#702b9d", -260, 145), "B": ("#2145a0", 155, 110),
              "C": ("#9b4717", 165, -130), "D": ("#176951", 150, -245)}
    union = shapely.union_all(regions)
    xmin, ymin, xmax, ymax = union.bounds
    fig, panels = plt.subplots(1, 2, figsize=(7.0, 3.03), layout="constrained")
    for ax in panels:
        for i, area in enumerate(regions):
            fill_polygon(ax, area, ("#eeeff2", "#f2f4f8")[i])
        frame(ax, union.bounds, margin=220)

    origin_coords = xy(origins)
    walks = np.array([float(o["walking_m"]) for o in origins])
    weights = np.array([float(o["people"]) for o in origins])
    sizes = 2.4 + 0.26 * np.sqrt(weights)
    density = panels[0].scatter(*origin_coords.T, c=np.minimum(walks, 1200), s=sizes,
                               cmap="viridis_r", vmin=0, vmax=1200, linewidths=0)
    bar = fig.colorbar(density, ax=panels[0], shrink=.74, fraction=.045,
                       ticks=[0, 400, 800, 1200], pad=.01)
    bar.ax.set_yticklabels(["0", "400", "800", "≥1 200"], fontsize=6)
    bar.set_label("метров пешком", fontsize=7)
    panels[0].set_title("Путь до ближайшего WB", fontsize=9)

    switched = np.array([r["euclidean_wb"] != r["walking_wb"] for r in origins])
    panels[1].scatter(*origin_coords[~switched].T, s=1.0, c="#c7cbd4", linewidths=0)
    panels[1].scatter(*origin_coords[switched].T, s=sizes[switched], c="#c18822", linewidths=0)
    west = [r for r in facilities if r["brand"] == WB and
            shapely.contains_xy(union, *xy([r])[0])]
    panels[1].scatter(*xy(west).T, s=5, c="#564463", linewidths=0, alpha=.72)
    for letter, object_id in candidates.items():
        candidate = top[object_id]
        coord = xy([candidate])[0]
        color, dx, dy = labels[letter]
        panels[1].scatter(*coord, marker="*", s=123, color=color, edgecolor="white", linewidth=.8, zorder=5)
        panels[1].annotate(letter, coord, xytext=coord + np.array([dx, dy]),
                           fontsize=9, fontweight="bold", color=color, zorder=6,
                           bbox={"facecolor": "white", "edgecolor": "none", "pad": .45})
    scale_bar(panels[0], xmin + 140, ymin + 120)
    panels[1].set_title("Смена ближайшего ПВЗ и кандидаты", fontsize=9)
    panels[1].legend(handles=[
        Line2D([0], [0], marker="o", linestyle="", color="#c18822", label="Ближайший WB изменился",
               markersize=4),
        Line2D([0], [0], marker="o", linestyle="", color="#564463", label="Действующий WB", markersize=4),
    ], loc="lower left", frameon=False, fontsize=6.6, borderpad=.15, labelspacing=.24)
    fig.savefig(OUT / "map_pilot.png", dpi=264, bbox_inches="tight")
    plt.close(fig)


def metro_chart(rows, candidates):
    by_key = {(r["model"], r["candidate_id"]): r for r in rows}
    line = np.linspace(0, 100, 101)
    fig, panels = plt.subplots(1, 2, figsize=(6.65, 2.25), layout="constrained")
    maxima = {"capture_pct": 0.0, "mean_saving_m": 0.0}
    for letter, color in zip(("A", "B", "C"), ("#702b9d", "#2145a0", "#ba6327")):
        oid = candidates[letter]
        initial, last = by_key["walk", oid], by_key["metro100", oid]
        for ax, metric in zip(panels, ("capture_pct", "mean_saving_m")):
            endpoints = [float(initial[metric]), float(last[metric])]
            maxima[metric] = max(maxima[metric], *endpoints)
            ax.plot(line, np.interp(line, [0, 100], endpoints),
                    lw=1.75, c=color, label=letter)
            ax.spines[["top", "right"]].set_visible(False)
            ax.set(xticks=[0, 25, 50, 75, 100], xlabel="Выдачи по пути от метро, %")
            ax.tick_params(labelsize=8, length=2)
            ax.xaxis.label.set_fontsize(8)
            ax.grid(axis="y", alpha=.18)
    panels[0].set(ylabel="Потенциальная база, %", ylim=(0, 1.09 * maxima["capture_pct"]))
    panels[1].set(ylabel="Средняя экономия пути, м", ylim=(0, 1.09 * maxima["mean_saving_m"]))
    for ax in panels:
        ax.yaxis.label.set_fontsize(8)
    panels[0].legend(loc="upper left", ncols=3, frameon=False, fontsize=7, handlelength=1.2)
    fig.savefig(OUT / "metro_tradeoff.png", dpi=250, bbox_inches="tight")
    plt.close(fig)


def travel_diagram():
    green, blue, gray = "#28775c", "#2c5595", "#728092"
    fig, panels = plt.subplots(1, 3, figsize=(7.1, 1.94), layout="constrained")
    for ax, title in zip(panels, ("1. По прямой", "2. По улицам", "3. По пути от метро")):
        ax.set(xlim=(0, 4), ylim=(0, 3), aspect="equal")
        ax.set_title(title, fontsize=9, fontweight="semibold", pad=4)
        ax.set_xticks([])
        ax.set_yticks([])
        for side in ax.spines.values():
            side.set_color("#d3d9e3")

    def mark(ax, label, coords, color, label_x=None, lift=.26):
        ax.scatter(*coords, s=39, color=color, edgecolor="white", linewidths=.6, zorder=6)
        ax.text(coords[0] if label_x is None else label_x, coords[1] + lift, label,
                ha="center", color=color, fontsize=7.6, zorder=7)

    def route(ax, coords, color, style="-"):
        ax.plot(*np.asarray(coords).T, linestyle=style, c=color, lw=1.6, zorder=2)

    home, across, nearby = (1.22, 1.66), (2.54, 1.64), (.40, .46)
    for ax in panels[:2]:
        ax.axvspan(1.63, 2.26, color="#e5f0f8", zorder=1)
        ax.text(1.945, .36, "река", ha="center", color="#6a93ad", fontsize=7)
        mark(ax, "Дом", home, blue)
        mark(ax, "ПВЗ А", across, green)
        mark(ax, "ПВЗ Б", nearby, green, label_x=.52, lift=-.29)
    route(panels[0], [home, across], gray, "--")
    route(panels[0], [home, nearby], green, "--")
    route(panels[1], [home, (1.17, 2.43), (2.54, 2.43), across], gray)
    route(panels[1], [home, (.49, 1.14), nearby], green)
    panels[1].text(1.945, 2.54, "мост", ha="center", color=gray, fontsize=7)
    ax = panels[2]
    metro_point, home_point, store = (.52, 1.08), (3.45, 1.08), (1.95, 1.86)
    route(ax, [metro_point, home_point], gray, "--")
    route(ax, [metro_point, store, home_point], green)
    mark(ax, "Метро", metro_point, blue, lift=-.34)
    mark(ax, "Дом", home_point, blue, lift=-.34)
    mark(ax, "ПВЗ", store, green)
    ax.add_patch(FancyArrowPatch((2.44, 1.63), (2.69, 1.49), arrowstyle="-|>",
                                 color=green, mutation_scale=10, linewidth=1.15))
    ax.text(2.0, .35, "Сравниваем добавочный путь", fontsize=7.4, ha="center", color=gray)
    fig.savefig(OUT / "three_steps.png", dpi=250, bbox_inches="tight")
    plt.close(fig)


def main():
    OUT.mkdir(exist_ok=True)
    features = json.loads((DATA / "boundaries.geojson").read_text())["features"]
    city = projected(features[0])
    regions = [projected(f) for f in features[1:]]
    facilities = read_csv(DATA / "pvz_wb_ozon.csv") + read_csv(DATA / "competition_yandex.csv")
    scores = read_csv(RESULTS / "scores.csv")
    candidates = key_candidates()
    city_map(city, regions, facilities)
    pilot_map(regions, facilities, read_csv(RESULTS / "accessibility.csv"),
              {r["candidate_id"]: r for r in scores if r["model"] == "walk"}, candidates)
    metro_chart(scores, candidates)
    travel_diagram()


if __name__ == "__main__":
    main()
