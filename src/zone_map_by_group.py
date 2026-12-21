"""Map where older and longer-serving umpires miss more calls in 2026.

Each umpire's age group and years-in-MLB group come from
reports/tables/umpire_all_measures.csv (built by
src/age_experience_summary.py). Only umpires with 10 or more plate
games count. The 2026 season is graded on its own strike zone.

A miss map shows the share of called pitches that were called wrong in
each 2-inch square; a square with fewer than 100 called pitches is
left blank. The difference map compares two groups square by square
and needs 100 called pitches in both groups.

Usage:  python src/zone_map_by_group.py
"""

import math

import matplotlib.colors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import plot_style
from big_miss_map import nearest_edge
from zone_maps import (
    GAMES_PATH,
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

SEASON = 2026
MEASURES_PATH = TABLES_DIR / "umpire_all_measures.csv"
OUTPUT_TABLE = TABLES_DIR / f"miss_map_by_group_{SEASON}.csv"
Z_COLUMN = "height_above_zone_bottom_bin_lower_in"
# Each comparison: name, group column, groups in A, groups in B,
# short labels and output figure name.
COMPARISONS = (
    {
        "name": "age",
        "column": "age_group",
        "a": ("55 and over",),
        "b": ("35 to 44",),
        "a_label": "Age 55 and over",
        "b_label": "Age 35 to 44",
        "figure": "zone_map_age_55_vs_35_44",
    },
    {
        "name": "years_in_mlb",
        "column": "experience_group",
        "a": ("More than 20 years",),
        "b": ("0 to 3 years", "4 to 10 years"),
        "a_label": "More than 20 years in MLB",
        "b_label": "0 to 10 years in MLB",
        "figure": "zone_map_years_20_vs_0_10",
    },
)
REGION_NAMES = {
    "heart": "heart of the zone",
    "edge": "within 3 in of the edge",
    "outside": "well outside",
}
EDGE_NAMES = {
    "top": "above the zone",
    "bottom": "below the zone",
    "side": "off the sides of the zone",
}
KIND_NAMES = {
    "balls_called_strikes": "balls called strikes",
    "strikes_called_balls": "strikes called balls",
}


def load_groups():
    """Return 2026 qualifying umpires with their age and years groups."""
    if not MEASURES_PATH.exists():
        raise FileNotFoundError(
            f"{MEASURES_PATH} not found. Run "
            "src/age_experience_summary.py first."
        )
    measures = pd.read_csv(MEASURES_PATH)
    measures = measures.loc[
        measures["season"].eq(SEASON) & measures["qualifies"].astype(bool),
        ["official_id", "age_group", "experience_group"],
    ]
    measures["official_id"] = measures["official_id"].astype("Int64")
    return measures


def load_pitches():
    """Load 2026 called pitches with miss kinds and umpire groups."""
    pitches = load_called_pitches(
        extra_columns=("game_pk",), seasons=[SEASON]
    )
    wrong = ~pitches["is_call_correct"]
    strike = pitches["original_call_code"].eq("C")
    pitches["missed"] = wrong
    pitches["balls_called_strikes"] = wrong & strike
    pitches["strikes_called_balls"] = wrong & ~strike
    pitches["edge"] = nearest_edge(pitches)

    games = pd.read_parquet(
        GAMES_PATH, columns=["game_pk", "plate_umpire_id"]
    ).drop_duplicates("game_pk")
    pitches = pitches.merge(
        games, on="game_pk", how="left", validate="many_to_one"
    )
    pitches["plate_umpire_id"] = pitches["plate_umpire_id"].astype("Int64")
    return pitches.merge(
        load_groups(),
        left_on="plate_umpire_id",
        right_on="official_id",
        how="inner",
        validate="many_to_one",
    )


def count_cells(pitches):
    """Count called pitches and misses per 2-inch square."""
    binned = add_location_bins(pitches, GRID_WIDTH_IN)
    binned = binned.loc[
        in_window(binned["x_bin_lower_in"], binned["z_bin_lower_in"])
    ]
    cells = (
        binned.groupby(["x_bin_lower_in", "z_bin_lower_in"])
        .agg(
            called=("missed", "size"),
            missed=("missed", "sum"),
            balls_called_strikes=("balls_called_strikes", "sum"),
            strikes_called_balls=("strikes_called_balls", "sum"),
        )
        .reset_index()
        .rename(columns={"z_bin_lower_in": Z_COLUMN})
    )
    cells["miss_rate"] = cells["missed"] / cells["called"]
    return cells


def compare_cells(group_a, group_b, zone_height_in):
    """Join two groups' squares and take the miss-rate difference."""
    keys = ["x_bin_lower_in", Z_COLUMN]
    cells = count_cells(group_a).merge(
        count_cells(group_b), on=keys, how="outer", suffixes=("_a", "_b")
    )
    for side in ("a", "b"):
        cells[f"called_{side}"] = cells[f"called_{side}"].fillna(0)
        enough = cells[f"called_{side}"].ge(MIN_CELL_PITCHES)
        cells[f"shown_{side}"] = enough
    both = cells["shown_a"] & cells["shown_b"]
    cells["difference_pp"] = np.where(
        both, (cells["miss_rate_a"] - cells["miss_rate_b"]) * 100, np.nan
    )
    variance = sum(
        cells[f"miss_rate_{s}"]
        * (1 - cells[f"miss_rate_{s}"])
        / cells[f"called_{s}"].where(cells[f"called_{s}"] > 0)
        for s in ("a", "b")
    )
    cells["difference_se_pp"] = np.where(
        both, np.sqrt(variance) * 100, np.nan
    )
    cells["is_significant_95"] = (
        cells["difference_pp"].abs() > 1.96 * cells["difference_se_pp"]
    )
    cells["region"] = zone_edge_region(
        cells["x_bin_lower_in"] + GRID_WIDTH_IN / 2,
        cells[Z_COLUMN] + GRID_WIDTH_IN / 2,
        zone_height_in,
    )
    return cells


def region_summary(cells):
    """Pool the squares both groups share, by region of the zone."""
    shared = cells.loc[cells["difference_pp"].notna()]
    pooled = shared.groupby("region")[
        ["called_a", "missed_a", "called_b", "missed_b"]
    ].sum()
    pooled["miss_rate_a_pct"] = pooled["missed_a"] / pooled["called_a"] * 100
    pooled["miss_rate_b_pct"] = pooled["missed_b"] / pooled["called_b"] * 100
    pooled["difference_pp"] = (
        pooled["miss_rate_a_pct"] - pooled["miss_rate_b_pct"]
    )
    return pooled.reindex(["heart", "edge", "outside"]).dropna()


def extra_misses_per_game(group_a, group_b):
    """Return misses a game by kind and edge, and the A-minus-B gap."""
    rows = []
    for kind in KIND_NAMES:
        for edge in EDGE_NAMES:
            row = {"kind": kind, "edge": edge}
            for side, frame in (("a", group_a), ("b", group_b)):
                games = frame["game_pk"].nunique()
                hits = frame[kind] & frame["edge"].eq(edge)
                row[f"per_game_{side}"] = hits.sum() / games
            rows.append(row)
    table = pd.DataFrame(rows)
    table["extra_per_game"] = table["per_game_a"] - table["per_game_b"]
    return table


def finding_sentence(spec, extra):
    """Say in plain words where group A's extra misses are."""
    top = extra.sort_values("extra_per_game", ascending=False).iloc[0]
    total = extra["extra_per_game"].sum()
    return (
        f"Umpires {lower_first(spec['a_label'])} miss {total:.1f} more "
        f"calls a game than umpires {lower_first(spec['b_label'])}; "
        f"{top['extra_per_game']:.1f} of them are "
        f"{KIND_NAMES[top['kind']]} {EDGE_NAMES[top['edge']]}."
    )


def lower_first(label):
    """Lower-case the first letter of a group label for a sentence."""
    return label[0].lower() + label[1:]


def chart_title(spec, extra):
    """Write a title that names where group A's extra misses are."""
    top = extra.sort_values("extra_per_game", ascending=False).iloc[0]
    return (
        f"Umpires {lower_first(spec['a_label'])} call more "
        f"{KIND_NAMES[top['kind']].replace(' called', '')},\nmostly just "
        f"{EDGE_NAMES[top['edge']]} ({top['extra_per_game']:+.1f} a game "
        f"against umpires {lower_first(spec['b_label'])})"
    )


def to_matrix(cells, column):
    """Pivot a cell column onto the map window."""
    x_bins, z_bins = map_bin_edges(GRID_WIDTH_IN)
    matrix = cells.pivot(
        index=Z_COLUMN, columns="x_bin_lower_in", values=column
    ).reindex(index=z_bins, columns=x_bins)
    return np.ma.masked_invalid(matrix.to_numpy(dtype=float))


def plot_comparison(spec, cells, counts, zone_height_in, title):
    """Save the three-panel map: group A, group B and A minus B."""
    x_bins, z_bins = map_bin_edges(GRID_WIDTH_IN)
    x_edges = np.append(x_bins, x_bins[-1] + GRID_WIDTH_IN)
    z_edges = np.append(z_bins, z_bins[-1] + GRID_WIDTH_IN)
    for side in ("a", "b"):
        cells[f"shown_rate_{side}"] = (
            cells[f"miss_rate_{side}"].where(cells[f"shown_{side}"]) * 100
        )
    rate_max = math.ceil(
        np.nanpercentile(
            cells[["shown_rate_a", "shown_rate_b"]].to_numpy(), 99
        )
        / 5
    ) * 5
    limit = max(
        2.0,
        math.ceil(
            np.nanpercentile(cells["difference_pp"].abs(), 98) / 2
        ) * 2,
    )

    plot_style.use_study_font()
    figure, axes = plt.subplots(
        1, 3, figsize=(16, 7.4), facecolor=plot_style.SURFACE
    )
    figure.subplots_adjust(
        left=0.05, right=0.97, top=0.8, bottom=0.08, wspace=0.25
    )
    rate_cmap = plt.get_cmap("OrRd").copy()
    rate_cmap.set_bad(plot_style.GRID)
    diff_cmap = plt.get_cmap("RdBu_r").copy()
    diff_cmap.set_bad(plot_style.GRID)

    panels = (
        ("a", f"{spec['a_label']}\n({counts['a']} umpires)"),
        ("b", f"{spec['b_label']}\n({counts['b']} umpires)"),
    )
    for axis, (side, label) in zip(axes, panels):
        mesh = axis.pcolormesh(
            x_edges,
            z_edges,
            to_matrix(cells, f"shown_rate_{side}"),
            cmap=rate_cmap,
            vmin=0,
            vmax=rate_max,
        )
        axis.set_title(label, fontsize=11, color=plot_style.INK)
    bar = figure.colorbar(
        mesh, ax=axes[:2], orientation="horizontal", pad=0.1,
        shrink=0.6, aspect=40,
    )
    bar.set_label("Share of called pitches called wrong (%)")

    diff = axes[2].pcolormesh(
        x_edges,
        z_edges,
        to_matrix(cells, "difference_pp"),
        cmap=diff_cmap,
        norm=matplotlib.colors.TwoSlopeNorm(
            vmin=-limit, vcenter=0, vmax=limit
        ),
    )
    axes[2].set_title(
        "Difference (left minus middle)", fontsize=11,
        color=plot_style.INK,
    )
    bar = figure.colorbar(
        diff, ax=axes[2], orientation="horizontal", pad=0.1,
        shrink=0.9, aspect=25,
    )
    bar.set_label("Points; red = older group misses more")

    for axis in axes:
        format_zone_axis(axis, zone_height_in)
        axis.set_facecolor(plot_style.SURFACE)
        axis.tick_params(colors=plot_style.INK_MUTED, labelsize=9)
        axis.set_xlabel("Plate x (inches; catcher view)")
    axes[0].set_ylabel("Height above zone bottom (inches)")

    regions = region_summary(cells)
    subtitle = (
        f"{SEASON}, plate umpires with 10 or more plate games. "
        "Difference by region: "
        + ", ".join(
            f"{REGION_NAMES[name]} {value:+.1f} pts"
            for name, value in regions["difference_pp"].items()
        )
        + "."
    )
    plot_style.add_title(figure, title, subtitle)
    figure.text(
        0.02,
        0.02,
        "Each square is 2 x 2 inches. Grey squares have fewer than 100 "
        "called pitches (in either group, for the difference). The box "
        f"is the median {SEASON} zone ({zone_height_in:.1f} in tall); "
        "heights are measured from each pitch's own zone bottom.",
        fontsize=8.5,
        color=plot_style.INK_SECONDARY,
    )
    path = plot_style.save_figure(figure, spec["figure"])
    plt.close(figure)
    print(f"Saved {path}")


def main():
    """Build the group miss table and the two comparison maps."""
    pitches = load_pitches()
    zone_height_in = median_zone_heights(pitches)[SEASON]
    tables = []
    for spec in COMPARISONS:
        in_a = pitches[spec["column"]].isin(spec["a"])
        in_b = pitches[spec["column"]].isin(spec["b"])
        group_a, group_b = pitches.loc[in_a], pitches.loc[in_b]
        counts = {
            "a": group_a["plate_umpire_id"].nunique(),
            "b": group_b["plate_umpire_id"].nunique(),
        }
        cells = compare_cells(group_a, group_b, zone_height_in)
        extra = extra_misses_per_game(group_a, group_b)
        sentence = finding_sentence(spec, extra)
        regions = region_summary(cells)
        title = chart_title(spec, extra)
        plot_comparison(spec, cells, counts, zone_height_in, title)

        print(f"\n{spec['a_label']} ({counts['a']} umpires, "
              f"{len(group_a):,} calls) vs {spec['b_label']} "
              f"({counts['b']} umpires, {len(group_b):,} calls)")
        for side, frame in (("A", group_a), ("B", group_b)):
            games = frame["game_pk"].nunique()
            strikes = frame["balls_called_strikes"].sum() / games
            balls = frame["strikes_called_balls"].sum() / games
            print(
                f"  {side}: {games} games, miss rate "
                f"{frame['missed'].mean():.2%}, balls called strikes a "
                f"game {strikes:.2f}, strikes called balls a game "
                f"{balls:.2f}"
            )
        print("  pooled by region (shared squares):")
        print(regions.round(2).to_string())
        print("  misses a game by kind and edge:")
        print(extra.round(2).to_string(index=False))
        print(f"  squares compared: {cells['difference_pp'].notna().sum()}"
              f"; significant: {int(cells['is_significant_95'].sum())}")
        print(f"  FINDING: {sentence}")

        cells.insert(0, "group_b", " + ".join(spec["b"]))
        cells.insert(0, "group_a", " + ".join(spec["a"]))
        cells.insert(0, "comparison", spec["name"])
        cells.insert(0, "season", SEASON)
        tables.append(
            cells.drop(columns=[c for c in cells if c.startswith("shown_")])
        )
    table = pd.concat(tables, ignore_index=True)
    table.to_csv(OUTPUT_TABLE, index=False)
    print(f"\nSaved {OUTPUT_TABLE} ({len(table)} rows)")


if __name__ == "__main__":
    main()
