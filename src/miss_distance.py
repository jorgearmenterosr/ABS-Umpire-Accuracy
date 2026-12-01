"""What umpires miss: how far from the strike zone, and how often.

A call is graded with the whole ball: a pitch is a strike when any part
of the ball touches the zone. So the line a call is graded against sits
one ball radius (1.45 inches) outside the edge of the zone. The miss
distance of a wrong call is how far the pitch was from that line.
- A ball called a strike with a miss distance of 2 inches passed 2
  inches clear of the zone.
- A strike called a ball with a miss distance of 2 inches was a strike
  by 2 inches.

Each season is graded on its own strike zone. Nothing is standardised.

Tables (reports/tables)
- miss_distance_league.csv: missed calls a game by distance band and by
  kind of miss, every season.
- miss_distance_summary.csv: the typical miss distance and the share of
  close and big misses, every season.
- miss_rate_by_distance.csv: how often a pitch at each distance from the
  line is called wrong.
- miss_distance_by_tier.csv: the distance bands for each tier.
- miss_distance_by_umpire.csv: one row per umpire per season: his misses
  a game in each band and of each kind, his typical miss, and the
  part of the zone where he misses most.

Figures (reports/figures)
- miss_rate_by_distance.png
- misses_by_distance_and_season.png
- misses_by_distance_and_tier.png
- slide_big_misses.png: the umpires with the fewest and the most big
  misses a game, as a table picture for a slide.

Run from the project folder:  python src/miss_distance.py
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.patches import Patch

import plot_style
import slide_tables
import umpire_tiers
from umpire_profiles import LINE_IN
from umpire_tiers import NEW_ZONE_FIRST_SEASON, UMPIRE_SEASON

PROJECT_DIR = plot_style.PROJECT_DIR
TABLES_DIR = PROJECT_DIR / "data" / "tables"
PITCH_COLUMNS = [
    "season",
    "game_pk",
    "original_call_code",
    "is_call_correct",
    "distance_from_edge_in",
    "zone_region",
]
FALSE_STRIKE = "ball called a strike"
FALSE_BALL = "strike called a ball"
ALL_MISSES = "all missed calls"
ALL_DISTANCES = "All distances"
# Each band of miss distance and where it ends, in inches from the line.
BANDS = {
    "Under 1 inch": 1.0,
    "1 to 2 inches": 2.0,
    "2 to 3 inches": 3.0,
    "Over 3 inches": np.inf,
}
# The column of the umpire table that holds each band and each kind.
BAND_COLUMNS = {
    "Under 1 inch": "misses_per_game_under_1_in",
    "1 to 2 inches": "misses_per_game_1_to_2_in",
    "2 to 3 inches": "misses_per_game_2_to_3_in",
    "Over 3 inches": "misses_per_game_over_3_in",
}
KIND_COLUMNS = {
    "ball called a strike": "false_strike",
    "strike called a ball": "false_ball",
}
# The bands are in order, so they share one hue: darker = farther.
BAND_COLORS = {
    "Under 1 inch": plot_style.TIER_COLORS[4],
    "1 to 2 inches": plot_style.TIER_COLORS[3],
    "2 to 3 inches": plot_style.TIER_COLORS[2],
    "Over 3 inches": plot_style.TIER_COLORS[1],
}
# Plain names for the parts of the zone. Inside is the batter's side.
# A pitch above the zone counts as high, one below it as low.
REGION_NAMES = {
    "high-inside": "High and inside",
    "high-middle": "High, over the middle",
    "high-outside": "High and outside",
    "mid-inside": "Belt high, inside",
    "mid-middle": "Heart of the zone",
    "mid-outside": "Belt high, outside",
    "low-inside": "Low and inside",
    "low-middle": "Low, over the middle",
    "low-outside": "Low and outside",
    "corner": "Off a corner",
}
CLOSE_IN = 1.0
BIG_IN = 2.0
# One-inch steps from the line: negative is the strike side.
FIRST_STEP = -4
LAST_STEP = 4
OLD_ZONE = "old zone"
BEST_TIER = 1
WORST_TIER = 5
OFFSET = 0.15
# The table picture: how many umpires a panel lists, and its columns.
SLIDE_ROWS = 8
SLIDE_WIDTH = 12.5
BIG_MISS_COLUMNS = [
    ("Umpire", 0.0, "left"),
    ("Tier", 0.45, "right"),
    ("Missed\na game", 0.61, "right"),
    ("Big misses\na game", 0.81, "right"),
    ("Typical\nmiss", 1.0, "right"),
]
BIG_MISS_PANELS = {
    "Fewest big misses a game": True,
    "Most big misses a game": False,
}


def load_calls() -> pd.DataFrame:
    """Return every graded call with its plate umpire and miss distance."""
    pitches = pd.read_parquet(
        TABLES_DIR / "pitches_graded" / "all_seasons.parquet",
        columns=PITCH_COLUMNS,
    )
    pitches = pitches[pitches["is_call_correct"].notna()]
    umpires = umpire_tiers.load_plate_umpires()[["game_pk", "official_id"]]
    calls = pitches.merge(umpires, on="game_pk", how="inner")
    missed = ~calls["is_call_correct"].astype(bool)
    called_strike = calls["original_call_code"].eq("C")
    calls["from_line_in"] = calls["distance_from_edge_in"] - LINE_IN
    calls["missed"] = missed
    calls["kind"] = np.select(
        [missed & called_strike, missed & ~called_strike],
        [FALSE_STRIKE, FALSE_BALL],
        default="right call",
    )
    calls["miss_in"] = calls["from_line_in"].abs().where(missed)
    calls["band"] = pd.cut(
        calls["miss_in"],
        bins=[0.0, *BANDS.values()],
        labels=list(BANDS),
        right=False,
    )
    keep = [*UMPIRE_SEASON, "game_pk", "zone_region", "from_line_in"]
    return calls[[*keep, "missed", "kind", "miss_in", "band"]]


def games_by(calls: pd.DataFrame, keys: list[str]) -> pd.Series:
    """Count the plate games behind each group of calls."""
    return calls.groupby(keys)["game_pk"].nunique().rename("plate_games")


def band_counts(misses: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    """Count the misses in each distance band, and in all bands."""
    by_band = (
        misses.groupby([*keys, "band"], observed=True)
        .size()
        .rename("misses")
        .reset_index()
    )
    by_band["band"] = by_band["band"].astype(str)
    every = misses.groupby(keys).size().rename("misses").reset_index()
    every["band"] = ALL_DISTANCES
    return pd.concat([by_band, every], ignore_index=True)


def league_table(calls: pd.DataFrame) -> pd.DataFrame:
    """Return missed calls a game by distance band and kind, by season."""
    misses = calls[calls["missed"]]
    by_kind = band_counts(misses, ["season", "kind"])
    both = band_counts(misses, ["season"]).assign(kind=ALL_MISSES)
    table = pd.concat([by_kind, both], ignore_index=True)
    games = games_by(calls, ["season"])
    table = table.merge(games, on="season")
    table["misses_per_game"] = table["misses"] / table["plate_games"]
    in_kind = table.loc[
        table["band"] == ALL_DISTANCES, ["season", "kind", "misses"]
    ].rename(columns={"misses": "misses_of_kind"})
    table = table.merge(in_kind, on=["season", "kind"])
    table["share_of_kind"] = table["misses"] / table["misses_of_kind"]
    order = [*BANDS, ALL_DISTANCES]
    table["band"] = pd.Categorical(table["band"], categories=order)
    return table.sort_values(["season", "kind", "band"]).reset_index(drop=True)


def describe_misses(misses: pd.DataFrame, games: int) -> dict:
    """Return how far and how often one group of misses is off the line."""
    distance = misses["miss_in"]
    big = distance >= BIG_IN
    return {
        "plate_games": games,
        "misses": len(misses),
        "misses_per_game": len(misses) / games,
        "mean_miss_in": distance.mean(),
        "median_miss_in": distance.median(),
        "share_under_1_in": (distance < CLOSE_IN).mean(),
        "share_under_2_in": (distance < BIG_IN).mean(),
        "big_misses": int(big.sum()),
        "big_misses_per_game": big.sum() / games,
    }


def summary_table(calls: pd.DataFrame) -> pd.DataFrame:
    """Return the typical miss and the share of close and big misses."""
    misses = calls[calls["missed"]]
    games = games_by(calls, ["season"])
    out = []
    for season, in_season in misses.groupby("season"):
        parts = list(in_season.groupby("kind"))
        parts.append((ALL_MISSES, in_season))
        for kind, group in parts:
            numbers = describe_misses(group, int(games[season]))
            out.append({"season": season, "kind": kind, **numbers})
    return pd.DataFrame(out)


def step_label(step: int) -> str:
    """Name a one-inch step from the line the way a slide would."""
    side = "inside" if step < 0 else "outside"
    near = -step - 1 if step < 0 else step
    last = step in (FIRST_STEP, LAST_STEP)
    reach = f"{near}+" if last else f"{near} to {near + 1}"
    return f"{reach} in {side}"


def rate_by_distance(calls: pd.DataFrame) -> pd.DataFrame:
    """Return how often a pitch at each distance is called wrong.

    One row per one-inch step from the line, for every season and for
    the old-zone seasons added together. Inside means the strike side
    of the line: the pitch was a strike by that much.
    """
    step = np.floor(calls["from_line_in"]).clip(FIRST_STEP, LAST_STEP)
    counted = (
        calls.assign(step=step)
        .dropna(subset=["step"])
        .groupby(["season", "step"])["missed"]
        .agg(called="size", missed="sum")
        .reset_index()
    )
    old = counted[counted["season"] < NEW_ZONE_FIRST_SEASON]
    pooled = old.groupby("step")[["called", "missed"]].sum().reset_index()
    pooled["period"] = OLD_ZONE
    counted["period"] = counted["season"].astype(str)
    rates = pd.concat(
        [counted.drop(columns="season"), pooled], ignore_index=True
    )
    rates["step"] = rates["step"].astype(int)
    rates["distance"] = rates["step"].map(step_label)
    rates["miss_rate"] = rates["missed"] / rates["called"]
    in_period = rates.groupby("period")["missed"].transform("sum")
    rates["share_of_misses"] = rates["missed"] / in_period
    columns = ["period", "step", "distance", "called", "missed"]
    return rates[[*columns, "miss_rate", "share_of_misses"]]


def tier_table(calls: pd.DataFrame, tiers: pd.DataFrame) -> pd.DataFrame:
    """Return missed calls a game by distance band for each tier."""
    labels = tiers.loc[tiers["qualifies"], [*UMPIRE_SEASON, "tier"]]
    labels = labels.astype({"tier": int})
    calls = calls.merge(labels, on=UMPIRE_SEASON, how="inner")
    keys = ["season", "tier"]
    table = band_counts(calls[calls["missed"]], keys)
    table = table.merge(games_by(calls, keys), on=keys)
    table["misses_per_game"] = table["misses"] / table["plate_games"]
    order = [*BANDS, ALL_DISTANCES]
    table["band"] = pd.Categorical(table["band"], categories=order)
    return table.sort_values([*keys, "band"]).reset_index(drop=True)


def umpire_table(calls: pd.DataFrame, tiers: pd.DataFrame) -> pd.DataFrame:
    """Return one row per umpire per season: what he misses and how far.

    Misses a game are given for each distance band and for each kind of
    miss. Umpires with under 10 plate games stay in, without a tier.
    """
    misses = calls[calls["missed"]]
    games = games_by(calls, UMPIRE_SEASON)
    rows = []
    for (season, umpire), group in misses.groupby(UMPIRE_SEASON):
        plate_games = int(games[(season, umpire)])
        row = {"season": season, "official_id": umpire}
        row.update(describe_misses(group, plate_games))
        for band, count in group["band"].value_counts().items():
            row[BAND_COLUMNS[band]] = count / plate_games
        for kind, name in KIND_COLUMNS.items():
            of_kind = group.loc[group["kind"] == kind, "miss_in"]
            row[f"{name}s_per_game"] = len(of_kind) / plate_games
            row[f"{name}_mean_miss_in"] = of_kind.mean()
        places = group["zone_region"].value_counts(normalize=True)
        row["most_missed_place"] = REGION_NAMES[places.index[0]]
        row["share_of_misses_there"] = places.iloc[0]
        rows.append(row)
    table = pd.DataFrame(rows)
    names = [
        *UMPIRE_SEASON,
        "official_name",
        "qualifies",
        "tier",
        "tier_name",
        "rank_in_season",
        "accuracy",
    ]
    table = tiers[names].merge(table, on=UMPIRE_SEASON, how="left")
    return table.sort_values(["season", "rank_in_season"]).reset_index(
        drop=True
    )


def plot_rate_by_distance(rates: pd.DataFrame, title: str) -> Figure:
    """Draw how often a pitch is called wrong at each distance."""
    seasons = sorted(
        period for period in rates["period"].unique() if period.isdigit()
    )
    old = [s for s in seasons if int(s) < NEW_ZONE_FIRST_SEASON]
    periods = {
        OLD_ZONE: f"Old zone, {old[0]} to {old[-1]}",
        seasons[-1]: f"{seasons[-1]} (new zone)",
    }
    fig, ax = plot_style.new_figure(height=4.9, top=0.7)
    fig.subplots_adjust(left=0.09, bottom=0.2)
    for index, (period, name) in enumerate(periods.items()):
        rows = rates[rates["period"] == period].sort_values("step")
        ax.plot(
            rows["step"] + 0.5,
            rows["miss_rate"] * 100,
            color=plot_style.SERIES[index],
            linewidth=2,
            marker="o",
            markersize=8,
            markeredgecolor=plot_style.SURFACE,
            markeredgewidth=2,
            label=name,
            zorder=3,
        )
    ax.axvline(0, color=plot_style.BASELINE, linewidth=1.2, zorder=1)
    ax.set_ylim(0, None)
    steps = range(FIRST_STEP, LAST_STEP + 1)
    ax.set_xticks(
        [step + 0.5 for step in steps],
        [step_label(step).replace(" in ", " in\n") for step in steps],
    )
    ax.tick_params(axis="x", labelsize=8.5)
    ax.yaxis.set_major_formatter(lambda value, _: f"{value:.0f}%")
    ax.set_xlabel(
        "Distance of the pitch from the line that decides the call "
        "(inside = it was a strike)",
        fontsize=10,
        color=plot_style.INK_SECONDARY,
        labelpad=8,
    )
    ax.legend(
        loc="lower left",
        bbox_to_anchor=(0.008, 0.71),
        bbox_transform=fig.transFigure,
        ncol=2,
        frameon=False,
        fontsize=10,
        labelcolor=plot_style.INK_SECONDARY,
        columnspacing=1.6,
    )
    plot_style.add_title(
        fig,
        title,
        "Share of called pitches that were called wrong, by how far the "
        "pitch was from the line.\nEach season is graded on its own "
        "strike zone.",
    )
    return fig


def plot_bands_by_season(league: pd.DataFrame, title: str) -> Figure:
    """Draw missed calls a game in each distance band, season by season."""
    rows = league[
        (league["kind"] == ALL_MISSES) & (league["band"] != ALL_DISTANCES)
    ].astype({"band": str})
    wide = rows.pivot(index="season", columns="band", values="misses_per_game")
    seasons = [int(season) for season in wide.index]
    fig, ax = plot_style.new_figure(height=4.9, top=0.7)
    fig.subplots_adjust(right=0.93, bottom=0.1)
    for band, color in BAND_COLORS.items():
        values = wide[band].to_numpy()
        ax.plot(
            seasons,
            values,
            color=color,
            linewidth=2,
            marker="o",
            markersize=8,
            markeredgecolor=plot_style.SURFACE,
            markeredgewidth=2,
            label=band,
            zorder=3,
        )
        ends = {seasons[0]: (-10, "right"), seasons[-1]: (10, "left")}
        for season, (shift, side) in ends.items():
            value = float(wide.at[season, band])
            ax.annotate(
                f"{value:.1f}",
                (season, value),
                xytext=(shift, 0),
                textcoords="offset points",
                ha=side,
                va="center",
                fontsize=10,
                color=plot_style.INK,
            )
    ax.set_ylim(0, None)
    ax.set_xlim(seasons[0] - 0.6, seasons[-1] + 0.6)
    ax.set_xticks(seasons, [str(season) for season in seasons])
    ax.legend(
        loc="lower left",
        bbox_to_anchor=(0.008, 0.71),
        bbox_transform=fig.transFigure,
        ncol=len(BAND_COLORS),
        frameon=False,
        fontsize=10,
        labelcolor=plot_style.INK_SECONDARY,
        columnspacing=1.6,
    )
    plot_style.add_title(
        fig,
        title,
        "Missed calls a game, by how far the pitch was from the line that "
        "decides the call.\nEach season is graded on its own strike zone.",
    )
    return fig


def plot_bands_by_tier(by_tier: pd.DataFrame, title: str) -> Figure:
    """Draw misses a game in each distance band, best and worst tier."""
    season = int(by_tier["season"].max())
    rows = by_tier[
        (by_tier["season"] == season) & (by_tier["band"] != ALL_DISTANCES)
    ]
    bands = list(BANDS)
    tallest = rows["misses_per_game"].max()
    fig, ax = plot_style.new_figure(height=4.9, top=0.7)
    fig.subplots_adjust(bottom=0.12)
    ax.set_xlim(-0.6, len(bands) - 0.4)
    ax.set_ylim(0, tallest * 1.15)
    handles = []
    for index, tier in enumerate((BEST_TIER, WORST_TIER)):
        of_tier = rows[rows["tier"] == tier].set_index("band")
        heights = [
            float(of_tier.at[band, "misses_per_game"]) for band in bands
        ]
        shift = (2 * index - 1) * OFFSET
        positions = [place + shift for place in range(len(bands))]
        color = plot_style.SERIES[index]
        plot_style.rounded_columns(
            ax, positions, heights, [color] * len(bands)
        )
        plot_style.label_columns(
            ax, positions, heights, [f"{height:.1f}" for height in heights]
        )
        name = f"Tier {tier} ({umpire_tiers.TIER_NAMES[tier]})"
        handles.append(Patch(facecolor=color, label=name))
    ax.set_xticks(range(len(bands)), bands)
    ax.legend(
        handles=handles,
        loc="lower left",
        bbox_to_anchor=(0.008, 0.71),
        bbox_transform=fig.transFigure,
        ncol=2,
        frameon=False,
        fontsize=10,
        labelcolor=plot_style.INK_SECONDARY,
        handlelength=1.0,
        handleheight=1.0,
        columnspacing=1.6,
    )
    plot_style.add_title(
        fig,
        title,
        f"Missed calls a game in {season}, by how far the pitch was from "
        "the line that decides the call.",
    )
    return fig


def big_miss_rows(pool: pd.DataFrame, fewest_first: bool) -> list:
    """Return the table rows of the umpires at one end of the list."""
    chosen = pool.sort_values(
        "big_misses_per_game", ascending=fewest_first
    ).head(SLIDE_ROWS)
    return [
        [
            row.official_name,
            f"{int(row.tier)}",
            f"{row.misses_per_game:.1f}",
            f"{row.big_misses_per_game:.1f}",
            f"{row.median_miss_in:.2f} in",
        ]
        for row in chosen.itertuples()
    ]


def big_miss_picture(by_umpire: pd.DataFrame) -> Figure:
    """Draw the umpires with the fewest and the most big misses a game."""
    season = int(by_umpire["season"].max())
    pool = by_umpire[by_umpire["qualifies"] & (by_umpire["season"] == season)]
    fig, axes = slide_tables.new_table(
        SLIDE_WIDTH, SLIDE_ROWS, panels=len(BIG_MISS_PANELS), heading=True
    )
    panels = zip(axes, BIG_MISS_PANELS.items(), strict=True)
    for place, (ax, (heading, fewest_first)) in enumerate(panels):
        rows = big_miss_rows(pool, fewest_first)
        slide_tables.draw_table(ax, BIG_MISS_COLUMNS, rows)
        slide_tables.panel_heading(ax, heading, plot_style.SERIES[place])
    least = umpire_tiers.MIN_PLATE_GAMES
    slide_tables.add_note(
        fig,
        f"{season} regular season. {len(pool)} plate umpires with {least} "
        "or more games behind the plate.\n"
        f"Big miss = a wrong call {BIG_IN:.0f} inches or more from the line "
        "that decides the call. Typical miss = the middle one of his "
        "misses.",
    )
    return fig


def build(tiers: pd.DataFrame | None = None) -> dict[str, pd.DataFrame]:
    """Build every table, keyed by the name of the CSV it is saved as."""
    if tiers is None:
        tiers = umpire_tiers.build()["umpire_tiers"]
    calls = load_calls()
    return {
        "miss_distance_league": league_table(calls),
        "miss_distance_summary": summary_table(calls),
        "miss_rate_by_distance": rate_by_distance(calls),
        "miss_distance_by_tier": tier_table(calls, tiers),
        "miss_distance_by_umpire": umpire_table(calls, tiers),
    }


def make_figures(tables: dict[str, pd.DataFrame]) -> dict[str, Figure]:
    """Draw the charts and save them to reports/figures."""
    figures = {
        "miss_rate_by_distance": plot_rate_by_distance(
            tables["miss_rate_by_distance"],
            "Far pitches are missed less often now. Close ones are not.",
        ),
        "misses_by_distance_and_season": plot_bands_by_season(
            tables["miss_distance_league"],
            "Big misses fell by half since 2021. Close ones did not move.",
        ),
        "misses_by_distance_and_tier": plot_bands_by_tier(
            tables["miss_distance_by_tier"],
            "The bottom tier misses more at every distance",
        ),
        "slide_big_misses": big_miss_picture(
            tables["miss_distance_by_umpire"]
        ),
    }
    for name, fig in figures.items():
        path = plot_style.save_figure(fig, name)
        print(f"saved {path.relative_to(PROJECT_DIR)}")
    return figures


def main() -> None:
    """Build the tables and charts, save them and print a short summary."""
    tables = build()
    umpire_tiers.save(tables)
    for fig in make_figures(tables).values():
        plt.close(fig)
    print()
    print(tables["miss_distance_summary"].round(3).to_string(index=False))
    league = tables["miss_distance_league"]
    wide = league[league["kind"] == ALL_MISSES].pivot(
        index="season", columns="band", values="misses_per_game"
    )
    print()
    print(wide.round(2).to_string())
    rates = tables["miss_rate_by_distance"]
    print()
    print(
        rates.pivot(index="distance", columns="period", values="miss_rate")
        .loc[[step_label(s) for s in range(FIRST_STEP, LAST_STEP + 1)]]
        .round(3)
        .to_string()
    )


if __name__ == "__main__":
    main()
