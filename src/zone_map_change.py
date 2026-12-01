"""Map where called-pitch accuracy changed between two seasons.

Each season is graded on its own strike zone; nothing is regraded or
reweighted across seasons. A 2-inch cell is compared only when it has
at least 100 called pitches in both seasons.

Usage:  python src/zone_map_change.py
"""

import math

import matplotlib.colors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import plot_style
from zone_maps import (
    FIGURES_DIR,
    GRID_WIDTH_IN,
    MIN_CELL_PITCHES,
    TABLES_DIR,
    add_location_bins,
    format_zone_axis,
    in_window,
    load_called_pitches,
    map_bin_edges,
    median_zone_heights,
    zone_edge_region,
)

COMPARISONS = ((2025, 2026), (2021, 2026))
REGION_LABELS = {
    "heart": "the heart of the zone",
    "edge": "within 3 inches of the zone edge",
    "outside": "well outside the zone",
}
LOCATION_NOTE = (
    "Locations are front-of-plate through 2025 and mid-plate in 2026."
)


def cell_accuracy(frame):
    """Count called and correct pitches per season and 2-inch cell."""
    frame = add_location_bins(frame, GRID_WIDTH_IN)
    frame = frame.loc[
        in_window(frame["x_bin_lower_in"], frame["z_bin_lower_in"])
    ]
    return (
        frame.groupby(["season", "x_bin_lower_in", "z_bin_lower_in"])
        .agg(
            called=("is_call_correct", "size"),
            correct=("is_call_correct", "sum"),
        )
        .reset_index()
    )


def accuracy_change(cells, earlier, later, zone_height_in):
    """Return later-minus-earlier accuracy per cell, in points."""
    keys = ["x_bin_lower_in", "z_bin_lower_in"]
    first = cells.loc[cells["season"].eq(earlier)].drop(columns="season")
    second = cells.loc[cells["season"].eq(later)].drop(columns="season")
    change = first.merge(
        second,
        on=keys,
        suffixes=("_earlier", "_later"),
        validate="one_to_one",
    )
    change = change.loc[
        change["called_earlier"].ge(MIN_CELL_PITCHES)
        & change["called_later"].ge(MIN_CELL_PITCHES)
    ].copy()

    for period in ("earlier", "later"):
        change[f"accuracy_{period}"] = (
            change[f"correct_{period}"] / change[f"called_{period}"]
        )
    change["change_pp"] = (
        change["accuracy_later"] - change["accuracy_earlier"]
    ) * 100
    variance = sum(
        change[f"accuracy_{p}"]
        * (1 - change[f"accuracy_{p}"])
        / change[f"called_{p}"]
        for p in ("earlier", "later")
    )
    change["se_pp"] = np.sqrt(variance) * 100
    change["is_significant_95"] = (
        change["change_pp"].abs() > 1.96 * change["se_pp"]
    )
    change["region"] = zone_edge_region(
        change["x_bin_lower_in"] + GRID_WIDTH_IN / 2,
        change["z_bin_lower_in"] + GRID_WIDTH_IN / 2,
        zone_height_in,
    )
    change.insert(0, "later_season", later)
    change.insert(0, "earlier_season", earlier)
    return change.rename(
        columns={
            "z_bin_lower_in": "height_above_zone_bottom_bin_lower_in"
        }
    )


def region_summary(change):
    """Pool the compared cells by region and return accuracy change."""
    pooled = change.groupby("region").agg(
        cells=("change_pp", "size"),
        called_earlier=("called_earlier", "sum"),
        correct_earlier=("correct_earlier", "sum"),
        called_later=("called_later", "sum"),
        correct_later=("correct_later", "sum"),
    )
    pooled["change_pp"] = (
        pooled["correct_later"] / pooled["called_later"]
        - pooled["correct_earlier"] / pooled["called_earlier"]
    ) * 100
    return pooled.reindex(["heart", "edge", "outside"]).dropna()


def change_title(change, earlier, later):
    """Write a title and subtitle that state the map's finding."""
    regions = region_summary(change)["change_pp"]
    best, worst = regions.idxmax(), regions.idxmin()
    lead = f"From {earlier} to {later}, calls"
    if regions[worst] < -0.5 < 0.5 < regions[best]:
        title = (
            f"{lead} improved {REGION_LABELS[best]} "
            f"({regions[best]:+.1f} pts)\nbut slipped "
            f"{REGION_LABELS[worst]} ({regions[worst]:+.1f} pts)"
        )
    elif regions[worst] >= -0.5:
        title = (
            f"{lead} improved most {REGION_LABELS[best]}\n"
            f"({regions[best]:+.1f} pts)"
        )
    else:
        title = (
            f"{lead} slipped most {REGION_LABELS[worst]}\n"
            f"({regions[worst]:+.1f} pts)"
        )

    up = int(change["change_pp"].gt(0).sum())
    down = int(change["change_pp"].lt(0).sum())
    same = len(change) - up - down
    subtitle = (
        f"{up} squares more accurate, {down} less, {same} unchanged. "
        "Pooled change: "
        + ", ".join(f"{name} {value:+.1f}" for name, value in
                    regions.items())
        + " pts."
    )
    return title, subtitle


def colour_limit(changes):
    """Return one symmetric colour limit shared by every change map."""
    values = pd.concat(changes)["change_pp"].abs()
    return max(2.0, math.ceil(np.nanpercentile(values, 98) / 2) * 2)


def plot_change_map(change, earlier, later, zone_heights, limit):
    """Save a diverging map of accuracy change for one season pair."""
    z_column = "height_above_zone_bottom_bin_lower_in"
    x_bins, z_bins = map_bin_edges(GRID_WIDTH_IN)
    matrix = change.pivot(
        index=z_column, columns="x_bin_lower_in", values="change_pp"
    ).reindex(index=z_bins, columns=x_bins)
    x_edges = np.append(x_bins, x_bins[-1] + GRID_WIDTH_IN)
    z_edges = np.append(z_bins, z_bins[-1] + GRID_WIDTH_IN)

    plot_style.use_study_font()
    figure, axis = plt.subplots(
        figsize=(8.5, 10), facecolor=plot_style.SURFACE
    )
    figure.subplots_adjust(left=0.1, right=0.9, top=0.82, bottom=0.13)
    cmap = plt.get_cmap("RdBu").copy()
    cmap.set_bad(plot_style.GRID)
    mesh = axis.pcolormesh(
        x_edges,
        z_edges,
        np.ma.masked_invalid(matrix.to_numpy(dtype=float)),
        shading="flat",
        cmap=cmap,
        norm=matplotlib.colors.TwoSlopeNorm(
            vmin=-limit, vcenter=0, vmax=limit
        ),
    )
    colorbar = figure.colorbar(mesh, ax=axis, pad=0.02, shrink=0.8)
    colorbar.set_label(
        f"Accuracy change, {later} minus {earlier} (points); "
        "blue = more accurate"
    )
    format_zone_axis(
        axis,
        zone_heights[earlier],
        linestyle="--",
        label=f"{earlier} median zone",
    )
    format_zone_axis(
        axis, zone_heights[later], label=f"{later} median zone"
    )
    axis.legend(loc="upper right", frameon=False, fontsize=9)
    axis.set_facecolor(plot_style.SURFACE)
    axis.set_xlabel("Plate x (inches; catcher view)")
    axis.set_ylabel("Height above that pitch's zone bottom (inches)")

    title, subtitle = change_title(change, earlier, later)
    plot_style.add_title(figure, title, subtitle)
    figure.text(
        0.02,
        0.015,
        "Each square is 2 x 2 inches with at least 100 called pitches in "
        "both seasons; grey squares have fewer.\nEach season is graded "
        "on its own strike zone, so the median zone top moved from "
        f"{zone_heights[earlier]:.1f} to {zone_heights[later]:.1f} in; "
        "squares near the top edge\nchange partly because the zone "
        f"moved, not only because calls changed. {LOCATION_NOTE}",
        fontsize=8.5,
        color=plot_style.INK_SECONDARY,
    )
    path = plot_style.save_figure(
        figure, f"zone_map_accuracy_change_{earlier}_{later}"
    )
    plt.close(figure)
    print(f"Saved {path}")
    return title


def print_summary(change, earlier, later):
    """Print the numbers behind one change map so they can be checked."""
    cells = len(change)
    up = int(change["change_pp"].gt(0).sum())
    down = int(change["change_pp"].lt(0).sum())
    significant = change["is_significant_95"]
    print(f"\n{earlier} -> {later}: {cells} cells compared")
    print(
        f"  more accurate: {up}; less: {down}; "
        f"unchanged: {cells - up - down}; "
        f"significant gains: "
        f"{int((significant & change['change_pp'].gt(0)).sum())}; "
        "significant losses: "
        f"{int((significant & change['change_pp'].lt(0)).sum())}"
    )
    print(
        f"  median cell change: {change['change_pp'].median():+.2f} pts"
    )
    summary = region_summary(change)
    print("  pooled change by region (pts):")
    print(summary[["cells", "change_pp"]].round(2).to_string())
    columns = [
        "x_bin_lower_in",
        "height_above_zone_bottom_bin_lower_in",
        "called_later",
        "change_pp",
    ]
    print("  three largest gains:")
    print(change.nlargest(3, "change_pp")[columns].round(2).to_string())


def main():
    """Build the change table and maps for each season pair."""
    seasons = sorted({s for pair in COMPARISONS for s in pair})
    frame = load_called_pitches(seasons=seasons)
    zone_heights = median_zone_heights(frame)
    cells = cell_accuracy(frame)

    changes = [
        accuracy_change(cells, earlier, later, zone_heights[later])
        for earlier, later in COMPARISONS
    ]
    table = pd.concat(changes, ignore_index=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    path = TABLES_DIR / "zone_map_change.csv"
    table.to_csv(path, index=False)
    print(f"Saved {len(table):,} rows: {path}")

    limit = colour_limit(changes)
    print(f"Shared colour limit: +/-{limit:g} points")
    for change, (earlier, later) in zip(changes, COMPARISONS):
        print_summary(change, earlier, later)
        title = plot_change_map(
            change, earlier, later, zone_heights, limit
        )
        print(f"  title: {title}")


if __name__ == "__main__":
    main()
