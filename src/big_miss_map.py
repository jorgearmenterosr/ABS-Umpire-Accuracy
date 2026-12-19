"""Map 2026 big misses and compare the top and bottom umpire tiers.

A big miss is a wrong call at least 2 inches from the line the call is
graded against (1.45 inches outside the zone edge, the ball radius):
abs(distance_from_edge_in - 1.45) >= 2.

Usage:  python src/big_miss_map.py
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import plot_style
from zone_maps import (
    FIGURES_DIR,
    GAMES_PATH,
    GRID_WIDTH_IN,
    PLATE_HALF_WIDTH_IN,
    TABLES_DIR,
    add_location_bins,
    format_zone_axis,
    in_window,
    load_called_pitches,
    map_bin_edges,
    median_zone_heights,
)

SEASON = 2026
BALL_RADIUS_IN = 1.45
BIG_MISS_IN = 2.0
TIERS_PATH = TABLES_DIR / "umpire_tiers.csv"
COMPARED_TIERS = (1, 5)
PER_PITCHES = 10_000
MISS_TYPES = {
    "balls_called_strikes": "Balls called strikes",
    "strikes_called_balls": "Strikes called balls",
}
LOCATION_NOTE = "Locations are mid-plate in 2026."


def load_tiers():
    """Return qualifying 2026 tiers with names read from the CSV."""
    if not TIERS_PATH.exists():
        raise FileNotFoundError(
            f"Tier table not found: {TIERS_PATH}\n"
            "Run src/umpire_tiers.py first."
        )
    tiers = pd.read_csv(TIERS_PATH)
    tiers = tiers.loc[
        tiers["season"].eq(SEASON) & tiers["qualifies"].astype(bool)
    ]
    tiers = tiers[["official_id", "tier", "tier_name"]].copy()
    tiers["tier"] = tiers["tier"].astype(int)
    return tiers


def load_big_misses():
    """Load 2026 called pitches, flag big misses and attach tiers."""
    pitches = load_called_pitches(
        extra_columns=("game_pk", "distance_from_edge_in"),
        seasons=[SEASON],
    )
    missing_distance = int(pitches["distance_from_edge_in"].isna().sum())
    if missing_distance:
        print(f"Pitches without distance_from_edge_in: {missing_distance}")

    wrong = ~pitches["is_call_correct"]
    far = (
        pitches["distance_from_edge_in"] - BALL_RADIUS_IN
    ).abs().ge(BIG_MISS_IN)
    called_strike = pitches["original_call_code"].eq("C")
    pitches["balls_called_strikes"] = (
        wrong & far & called_strike & ~pitches["is_strike_zone"]
    )
    pitches["strikes_called_balls"] = (
        wrong & far & ~called_strike & pitches["is_strike_zone"]
    )
    pitches["big_miss"] = wrong & far
    unsplit = pitches["big_miss"] & ~(
        pitches["balls_called_strikes"] | pitches["strikes_called_balls"]
    )
    if unsplit.any():
        raise ValueError(
            f"{int(unsplit.sum())} big misses fit neither miss type."
        )

    games = pd.read_parquet(
        GAMES_PATH, columns=["game_pk", "plate_umpire_id"]
    ).drop_duplicates("game_pk")
    pitches = pitches.merge(
        games, on="game_pk", how="left", validate="many_to_one"
    )
    tiers = load_tiers().rename(columns={"official_id": "plate_umpire_id"})
    pitches["plate_umpire_id"] = pitches["plate_umpire_id"].astype("Int64")
    tiers["plate_umpire_id"] = tiers["plate_umpire_id"].astype("Int64")
    return pitches.merge(
        tiers, on="plate_umpire_id", how="left", validate="many_to_one"
    )


def nearest_edge(pitches):
    """Label each pitch by the zone edge it is closest to or beyond."""
    x_in = pitches["plate_x_ft"] * 12
    z_in = (pitches["plate_z_ft"] - pitches["sz_bot_ft"]) * 12
    height_in = (pitches["sz_top_ft"] - pitches["sz_bot_ft"]) * 12
    overshoot = pd.DataFrame(
        {
            "top": z_in - height_in,
            "bottom": -z_in,
            "side": x_in.abs() - PLATE_HALF_WIDTH_IN,
        }
    )
    return overshoot.idxmax(axis=1)


def count_cells(pitches, group):
    """Count called pitches and big misses per 2-inch cell for a group."""
    binned = add_location_bins(pitches, GRID_WIDTH_IN)
    binned = binned.loc[
        in_window(binned["x_bin_lower_in"], binned["z_bin_lower_in"])
    ]
    cells = (
        binned.groupby(["x_bin_lower_in", "z_bin_lower_in"])
        .agg(
            called_pitches=("big_miss", "size"),
            big_misses=("big_miss", "sum"),
            balls_called_strikes=("balls_called_strikes", "sum"),
            strikes_called_balls=("strikes_called_balls", "sum"),
        )
        .reset_index()
    )
    group_called = len(pitches)
    for column in ["big_misses", *MISS_TYPES]:
        cells[f"{column}_per_10k_group_pitches"] = (
            cells[column] / group_called * PER_PITCHES
        )
    cells.insert(0, "group_called_pitches", group_called)
    cells.insert(0, "group", group)
    return cells.rename(
        columns={
            "z_bin_lower_in": "height_above_zone_bottom_bin_lower_in"
        }
    )


def to_matrix(cells, column):
    """Pivot one cell column onto the map window, blank where zero."""
    x_bins, z_bins = map_bin_edges(GRID_WIDTH_IN)
    matrix = cells.pivot(
        index="height_above_zone_bottom_bin_lower_in",
        columns="x_bin_lower_in",
        values=column,
    ).reindex(index=z_bins, columns=x_bins)
    return np.ma.masked_where(
        ~(matrix.to_numpy(dtype=float) > 0),
        matrix.to_numpy(dtype=float),
    )


def draw_panels(figure, axes, panels, zone_height_in, colour_label):
    """Draw count panels on a shared colour scale with one colour bar."""
    x_bins, z_bins = map_bin_edges(GRID_WIDTH_IN)
    x_edges = np.append(x_bins, x_bins[-1] + GRID_WIDTH_IN)
    z_edges = np.append(z_bins, z_bins[-1] + GRID_WIDTH_IN)
    vmax = max(float(matrix.max()) for _, matrix in panels)
    cmap = plt.get_cmap("OrRd").copy()
    cmap.set_bad(plot_style.SURFACE)
    mesh = None
    for axis, (label, matrix) in zip(axes.flat, panels):
        mesh = axis.pcolormesh(
            x_edges, z_edges, matrix, cmap=cmap, vmin=0, vmax=vmax
        )
        format_zone_axis(axis, zone_height_in)
        axis.set_title(label, fontsize=11, color=plot_style.INK)
        axis.set_facecolor(plot_style.SURFACE)
        axis.tick_params(colors=plot_style.INK_MUTED, labelsize=9)
    for axis in axes[-1] if axes.ndim > 1 else axes:
        axis.set_xlabel("Plate x (inches; catcher view)")
    for axis in axes[:, 0] if axes.ndim > 1 else axes[:1]:
        axis.set_ylabel("Height above zone bottom (inches)")
    colorbar = figure.colorbar(mesh, ax=axes, shrink=0.8, pad=0.02)
    colorbar.set_label(colour_label)


def edge_shares(big):
    """Return the share of big misses at each zone edge, by miss type."""
    big = big.assign(edge=nearest_edge(big))
    rows = {}
    for column, label in MISS_TYPES.items():
        rows[label] = (
            big.loc[big[column], "edge"].value_counts(normalize=True)
        )
    return pd.DataFrame(rows).fillna(0)


def plot_league_map(cells, big, zone_height_in):
    """Save the two-panel 2026 big-miss count map for all umpires."""
    shares = edge_shares(big)
    total = len(big)
    strikes_share = big["balls_called_strikes"].mean()
    top_type = "Balls called strikes" if strikes_share >= 0.5 else (
        "Strikes called balls"
    )
    top_edge = shares[top_type].idxmax()
    edge_words = {"side": "on the two sides", "top": "at the top",
                  "bottom": "at the bottom"}
    title = (
        f"{top_type} are {max(strikes_share, 1 - strikes_share):.0%} of "
        f"2026's big misses,\nmost of them {edge_words[top_edge]} of "
        "the zone"
    )
    subtitle = (
        f"{total:,} wrong calls at least 2 inches from the graded line. "
        + "; ".join(
            f"{label}: "
            + ", ".join(
                f"{edge} {share:.0%}"
                for edge, share in shares[label].items()
            )
            for label in MISS_TYPES.values()
        )
    )

    plot_style.use_study_font()
    figure, axes = plt.subplots(
        1, 2, figsize=(13, 8.5), facecolor=plot_style.SURFACE
    )
    figure.subplots_adjust(left=0.07, right=0.88, top=0.8, bottom=0.12)
    panels = [
        (
            f"{label} (n={int(cells[column].sum()):,})",
            to_matrix(cells, column),
        )
        for column, label in MISS_TYPES.items()
    ]
    draw_panels(
        figure, axes, panels, zone_height_in, "Big misses per square"
    )
    plot_style.add_title(figure, title, subtitle)
    figure.text(
        0.02,
        0.02,
        "Each square is 2 x 2 inches; blank squares have no big misses. "
        "Box: plate width, zone bottom to the 2026 median zone top "
        f"({zone_height_in:.1f} in). {LOCATION_NOTE}",
        fontsize=8.5,
        color=plot_style.INK_SECONDARY,
    )
    path = plot_style.save_figure(figure, f"big_miss_map_{SEASON}")
    plt.close(figure)
    print(f"Saved {path}\n  title: {title}")


def plot_tier_map(tier_cells, names, zone_height_in):
    """Save top-tier versus bottom-tier big misses per 10,000 calls."""
    rates = {
        tier: cells["big_misses"].sum()
        / cells["group_called_pitches"].iloc[0]
        * PER_PITCHES
        for tier, cells in tier_cells.items()
    }
    low, high = COMPARED_TIERS
    title = (
        f"Tier {high} ({names[high]}) umpires make "
        f"{rates[high] / rates[low]:.1f} times as many big misses\n"
        f"per call as Tier {low} ({names[low]}) umpires"
    )
    subtitle = (
        f"Big misses per 10,000 called pitches: {names[low]} "
        f"{rates[low]:.0f}, {names[high]} {rates[high]:.0f} "
        f"(qualifying {SEASON} plate umpires)"
    )

    plot_style.use_study_font()
    figure, axes = plt.subplots(
        2, 2, figsize=(12, 15), facecolor=plot_style.SURFACE
    )
    figure.subplots_adjust(
        left=0.08, right=0.86, top=0.88, bottom=0.07, hspace=0.18
    )
    panels = []
    for tier in COMPARED_TIERS:
        cells = tier_cells[tier]
        for column, label in MISS_TYPES.items():
            panels.append(
                (
                    f"Tier {tier} ({names[tier]}): {label.lower()} "
                    f"(n={int(cells[column].sum())})",
                    to_matrix(cells, f"{column}_per_10k_group_pitches"),
                )
            )
    draw_panels(
        figure,
        axes,
        panels,
        zone_height_in,
        "Big misses per 10,000 of that tier's called pitches",
    )
    plot_style.add_title(figure, title, subtitle)
    figure.text(
        0.02,
        0.02,
        "Each square is 2 x 2 inches; blank squares have no big misses. "
        "Counts are scaled by each tier's total called pitches so the "
        f"tiers compare fairly.\n{LOCATION_NOTE}",
        fontsize=8.5,
        color=plot_style.INK_SECONDARY,
    )
    path = plot_style.save_figure(figure, f"big_miss_map_{SEASON}_by_tier")
    plt.close(figure)
    print(f"Saved {path}\n  title: {title}")
    return rates


def main():
    """Build the 2026 big-miss table, league map and tier map."""
    pitches = load_big_misses()
    zone_height_in = median_zone_heights(pitches)[SEASON]
    tiers = load_tiers()
    names = tiers.drop_duplicates("tier").set_index("tier")["tier_name"]

    tables = [count_cells(pitches, "All umpires")]
    tier_cells = {}
    for tier in COMPARED_TIERS:
        group = pitches.loc[pitches["tier"].eq(tier)]
        cells = count_cells(group, f"Tier {tier}: {names[tier]}")
        tier_cells[tier] = cells
        tables.append(cells)

    table = pd.concat(tables, ignore_index=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    path = TABLES_DIR / f"big_miss_map_{SEASON}.csv"
    table.to_csv(path, index=False)
    print(f"Saved {len(table):,} rows: {path}")

    big = pitches.loc[pitches["big_miss"]]
    wrong = int((~pitches["is_call_correct"]).sum())
    print(
        f"{SEASON} called pitches: {len(pitches):,}; wrong calls: "
        f"{wrong:,}; big misses: {len(big):,} "
        f"({len(big) / wrong:.1%} of wrong calls, "
        f"{len(big) / len(pitches) * PER_PITCHES:.0f} per 10,000)"
    )
    for column, label in MISS_TYPES.items():
        print(f"  {label}: {int(big[column].sum()):,}")
    print("Share of big misses by nearest zone edge:")
    print(edge_shares(big).round(3).to_string())

    plot_league_map(table.loc[table["group"].eq("All umpires")], big,
                    zone_height_in)
    rates = plot_tier_map(tier_cells, names, zone_height_in)
    for tier in COMPARED_TIERS:
        group = pitches.loc[pitches["tier"].eq(tier)]
        print(
            f"Tier {tier} ({names[tier]}): "
            f"{group['plate_umpire_id'].nunique()} umpires, "
            f"{len(group):,} called pitches, "
            f"{int(group['big_miss'].sum())} big misses, "
            f"{rates[tier]:.1f} per 10,000"
        )


if __name__ == "__main__":
    main()
