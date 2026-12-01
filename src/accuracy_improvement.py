"""Where accuracy improved, by how much, and for whom.

The league got more accurate between 2021 and 2026. This script breaks
that gain into its steps and its parts:
- the step from each season to the next,
- the kind of miss, the distance and the part of the zone it came from,
- which tier gained the most,
- which umpires gained the most.

Each season is graded on its own strike zone. Nothing is standardised.

How a gain is split into parts
Accuracy is 1 minus missed calls over all calls. So the gain between two
seasons is the fall in missed calls per call. Missed calls can be sorted
into parts (by kind, by distance, by place), and the fall in each part
is its share of the gain. The parts of one split add up to the gain.

Tables (reports/tables)
- accuracy_steps_by_season.csv: league accuracy and missed calls a game
  every season, with the step from the season before.
- accuracy_gain_by_part.csv: every step split by kind of miss, by
  distance from the line and by part of the zone.
- tier_steps_by_season.csv: the same steps for each tier. A tier is
  formed again every season, so its umpires change.
- tier_followed_next_season.csv: the umpires of each tier, followed
  into the next season. The same people, one year later.
- umpire_improvement.csv: one row per umpire: his change in accuracy
  between two seasons, with a 95% range.
- stayed_left_joined.csv: umpires who worked both seasons, who left and
  who joined, with their accuracy.

Figures (reports/figures)
- accuracy_gain_by_distance.png
- accuracy_gain_by_place.png
- tier_accuracy_by_season.png
- slide_accuracy_steps.png: the steps as a table picture for a slide.
- slide_most_improved.png: the biggest gains and drops as a table.

Run from the project folder:  python src/accuracy_improvement.py
"""

from itertools import pairwise

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.patches import Patch
from matplotlib.ticker import MultipleLocator

import miss_distance
import plot_style
import slide_tables
import umpire_tiers
from miss_distance import BANDS, FALSE_BALL, FALSE_STRIKE, REGION_NAMES
from umpire_tiers import NEW_ZONE_FIRST_SEASON, TIER_NAMES, UMPIRE_SEASON, Z_95

PROJECT_DIR = plot_style.PROJECT_DIR
BY_KIND = "kind of miss"
BY_DISTANCE = "distance from the line"
BY_PLACE = "part of the zone"
# Each way to sort the missed calls and the column that holds its parts.
SPLITS = {BY_KIND: "kind", BY_DISTANCE: "band", BY_PLACE: "place"}
STAYED = "stayed"
LEFT = "left"
JOINED = "joined"
OLD_PAIRS = "old-zone seasons"
OFFSET = 0.15
COLUMN_WIDTH = 0.26
LABEL_GAP_POINTS = 4
# How far apart the marks on an axis are: points of gain, and percent.
GAIN_TICK = 0.1
PERCENT_TICK = 1
PAIR_COLUMNS = [
    "official_id",
    "official_name",
    "plate_games",
    "accuracy",
    "se_game_pp",
    "aal_pp",
    "misses_per_game",
    "rank_in_season",
    "tier",
]
# The table pictures: how many umpires a panel lists, and the columns.
SLIDE_ROWS = 8
SLIDE_WIDTH = 12.5
STEP_COLUMNS = [
    ("Seasons", 0.0, "left"),
    ("Calls right", 0.33, "right"),
    ("Gain", 0.43, "right"),
    ("From fewer balls\ncalled strikes", 0.62, "right"),
    ("From fewer strikes\ncalled balls", 0.81, "right"),
    ("Missed a game", 1.0, "right"),
]
IMPROVED_PANELS = {"Biggest gains": False, "Biggest drops": True}


def league_steps(calls: pd.DataFrame) -> pd.DataFrame:
    """Return league accuracy every season and the step from the last."""
    table = calls.groupby("season").agg(
        plate_games=("game_pk", "nunique"),
        called_pitches=("missed", "size"),
        missed=("missed", "sum"),
    )
    accuracy = 1 - table["missed"] / table["called_pitches"]
    per_game = table["missed"] / table["plate_games"]
    table["accuracy"] = accuracy
    table["accuracy_step_pp"] = accuracy.diff() * 100
    table["accuracy_since_first_pp"] = (accuracy - accuracy.iloc[0]) * 100
    table["misses_per_game"] = per_game
    table["misses_per_game_step"] = per_game.diff()
    table["misses_per_game_since_first"] = per_game - per_game.iloc[0]
    return table.reset_index()


def spans(seasons: list[int]) -> list[tuple[int, int]]:
    """Return the pairs of seasons a gain is measured between.

    Every season and the next, then the old-zone seasons as a whole and
    the whole study.
    """
    steps = list(pairwise(seasons))
    last_old = NEW_ZONE_FIRST_SEASON - 1
    whole = [(seasons[0], last_old), (seasons[0], seasons[-1])]
    return steps + [pair for pair in whole if pair not in steps]


def gain_by_part(calls: pd.DataFrame) -> pd.DataFrame:
    """Split every gain by kind of miss, by distance and by place.

    accuracy_gain_pp is the points of accuracy that part gave: positive
    when it has fewer missed calls per call than before.
    """
    calls = calls.assign(
        band=calls["band"].astype(str),
        place=calls["zone_region"].map(REGION_NAMES),
    )
    called = calls.groupby("season").size()
    games = calls.groupby("season")["game_pk"].nunique()
    misses = calls[calls["missed"]]
    rows = []
    for split, column in SPLITS.items():
        counts = misses.groupby(["season", column]).size().unstack(0)
        counts = counts.fillna(0)
        per_call = counts / called
        per_game = counts / games
        for season_from, season_to in spans(list(called.index)):
            gain = (per_call[season_from] - per_call[season_to]) * 100
            step = pd.DataFrame(
                {
                    "split": split,
                    "part": counts.index,
                    "season_from": season_from,
                    "season_to": season_to,
                    "misses_per_game_from": per_game[season_from].to_numpy(),
                    "misses_per_game_to": per_game[season_to].to_numpy(),
                    "accuracy_gain_pp": gain.to_numpy(),
                    "share_of_step": (gain / gain.sum()).to_numpy(),
                }
            )
            rows.append(step)
    table = pd.concat(rows, ignore_index=True)
    table.insert(
        6,
        "misses_per_game_change",
        table["misses_per_game_to"] - table["misses_per_game_from"],
    )
    return table


def tier_steps(summary: pd.DataFrame) -> pd.DataFrame:
    """Return each tier's accuracy every season, with its steps.

    A tier is formed again every season, so this follows the level of
    the tier, not the same umpires.
    """
    columns = ["season", "tier", "tier_name", "umpires"]
    table = summary[[*columns, "accuracy", "misses_per_game"]]
    table = table.sort_values(["tier", "season"]).reset_index(drop=True)
    by_tier = table.groupby("tier")
    first = by_tier[["accuracy", "misses_per_game"]].transform("first")
    table["accuracy_step_pp"] = by_tier["accuracy"].diff() * 100
    table["accuracy_since_first_pp"] = (
        table["accuracy"] - first["accuracy"]
    ) * 100
    table["misses_per_game_step"] = by_tier["misses_per_game"].diff()
    table["misses_per_game_since_first"] = (
        table["misses_per_game"] - first["misses_per_game"]
    )
    return table


def followed_table(tiers: pd.DataFrame) -> pd.DataFrame:
    """Follow the umpires of each tier into the next season.

    The same umpires are compared with themselves one season later. The
    best umpires of a season tend to come back a little and the worst to
    climb a little, because part of any season is luck. So the newest
    step is set beside the usual step between two old-zone seasons.
    """
    columns = [*UMPIRE_SEASON, "tier", "accuracy", "aal_pp"]
    pool = tiers.loc[tiers["qualifies"], columns]
    following = pool.assign(season=pool["season"] - 1)
    pairs = pool.merge(following, on=UMPIRE_SEASON, suffixes=("_from", "_to"))
    last_old = NEW_ZONE_FIRST_SEASON - 1
    newest = f"{last_old} to {NEW_ZONE_FIRST_SEASON}"
    pairs["period"] = np.where(pairs["season"] == last_old, newest, OLD_PAIRS)
    table = (
        pairs.groupby(["period", "tier_from"])
        .agg(
            umpires=("official_id", "size"),
            accuracy_from=("accuracy_from", "mean"),
            accuracy_to=("accuracy_to", "mean"),
            aal_from_pp=("aal_pp_from", "mean"),
            aal_to_pp=("aal_pp_to", "mean"),
        )
        .reset_index()
        .rename(columns={"tier_from": "tier"})
        .astype({"tier": int})
    )
    table.insert(2, "tier_name", table["tier"].map(TIER_NAMES))
    table["accuracy_change_pp"] = (
        table["accuracy_to"] - table["accuracy_from"]
    ) * 100
    table["aal_change_pp"] = table["aal_to_pp"] - table["aal_from_pp"]
    return table


def improvement_table(
    tiers: pd.DataFrame, season_from: int, season_to: int
) -> pd.DataFrame:
    """Return each umpire's change in accuracy between two seasons.

    Only umpires with 10 or more plate games in both seasons. The range
    is a 95% range built from the game-to-game spread of both seasons:
    a change whose range does not hold zero is marked as secure.
    change_beyond_league_pp takes out the change of the league itself.
    """
    pool = tiers[tiers["qualifies"]]
    start = pool.loc[pool["season"] == season_from, PAIR_COLUMNS]
    end = pool.loc[pool["season"] == season_to, PAIR_COLUMNS]
    both = start.merge(
        end.drop(columns="official_name"),
        on="official_id",
        suffixes=("_from", "_to"),
    )
    both.insert(0, "span", f"{season_from} to {season_to}")
    change = (both["accuracy_to"] - both["accuracy_from"]) * 100
    spread = np.hypot(both["se_game_pp_from"], both["se_game_pp_to"])
    beyond = both["aal_pp_to"] - both["aal_pp_from"]
    both["accuracy_change_pp"] = change
    both["se_change_pp"] = spread
    both["change_low_pp"] = change - Z_95 * spread
    both["change_high_pp"] = change + Z_95 * spread
    both["secure"] = change.abs() > Z_95 * spread
    both["change_beyond_league_pp"] = beyond
    both["secure_beyond_league"] = beyond.abs() > Z_95 * spread
    both["misses_per_game_change"] = (
        both["misses_per_game_to"] - both["misses_per_game_from"]
    )
    both["improvement_rank"] = (
        change.rank(ascending=False, method="first").astype(int).to_numpy()
    )
    return both.sort_values("improvement_rank").reset_index(drop=True)


def turnover_table(
    tiers: pd.DataFrame, season_from: int, season_to: int
) -> pd.DataFrame:
    """Compare umpires who stayed, left and joined between two seasons.

    Every plate umpire counts here, also those with under 10 games.
    """
    two = tiers[tiers["season"].isin([season_from, season_to])]
    worked = two.groupby("official_id")["season"].agg(["min", "max"])
    group = pd.Series(STAYED, index=worked.index, name="group")
    group[worked["max"] == season_from] = LEFT
    group[worked["min"] == season_to] = JOINED
    two = two.merge(group, left_on="official_id", right_index=True)
    table = (
        two.groupby(["group", "season"])
        .agg(
            umpires=("official_id", "size"),
            plate_games=("plate_games", "sum"),
            called_pitches=("called_pitches", "sum"),
            correct=("correct", "sum"),
        )
        .reset_index()
    )
    table["accuracy"] = table["correct"] / table["called_pitches"]
    in_season = table.groupby("season")["called_pitches"].transform("sum")
    table["share_of_calls"] = table["called_pitches"] / in_season
    return table


def signed_text(value: float) -> str:
    """Write a gain with its sign, and a bare 0.00 for no change."""
    text = f"{value:+.2f}"
    return "0.00" if text in ("+0.00", "-0.00") else text


def signed_columns(
    ax: Axes, positions: list, heights: list, color: str
) -> None:
    """Draw thin columns that point up or down from zero, with values."""
    ax.bar(positions, heights, width=COLUMN_WIDTH, color=color, zorder=3)
    for position, height in zip(positions, heights, strict=True):
        above = height >= 0
        ax.annotate(
            signed_text(height),
            (position, height),
            xytext=(0, LABEL_GAP_POINTS if above else -LABEL_GAP_POINTS),
            textcoords="offset points",
            ha="center",
            va="bottom" if above else "top",
            fontsize=10,
            color=plot_style.INK,
        )


def span_rows(parts: pd.DataFrame, split: str, span: tuple) -> pd.DataFrame:
    """Return the parts of one split for one pair of seasons."""
    chosen = (
        (parts["split"] == split)
        & (parts["season_from"] == span[0])
        & (parts["season_to"] == span[1])
    )
    return parts[chosen].set_index("part")


def plot_gain_by_distance(parts: pd.DataFrame, title: str) -> Figure:
    """Draw the accuracy gained in each distance band, old zone and new."""
    first = int(parts["season_from"].min())
    newest = int(parts["season_to"].max())
    last_old = NEW_ZONE_FIRST_SEASON - 1
    names = {
        (first, last_old): f"{first} to {last_old} (old zone, "
        f"{last_old - first} seasons)",
        (last_old, newest): f"{last_old} to {newest} (first season with "
        "challenges)",
    }
    bands = list(BANDS)
    fig, ax = plot_style.new_figure(height=4.9, top=0.7)
    fig.subplots_adjust(bottom=0.1)
    handles = []
    for index, (span, name) in enumerate(names.items()):
        rows = span_rows(parts, BY_DISTANCE, span)
        heights = [float(rows.at[band, "accuracy_gain_pp"]) for band in bands]
        shift = (2 * index - 1) * OFFSET
        positions = [place + shift for place in range(len(bands))]
        color = plot_style.SERIES[index]
        signed_columns(ax, positions, heights, color)
        handles.append(Patch(facecolor=color, label=name))
    ax.axhline(0, color=plot_style.BASELINE, linewidth=1.2, zorder=2)
    ax.spines["bottom"].set_visible(False)
    ax.margins(y=0.2)
    ax.set_xticks(range(len(bands)), bands)
    ax.yaxis.set_major_locator(MultipleLocator(GAIN_TICK))
    ax.yaxis.set_major_formatter(lambda value, _: f"{value:+.1f}")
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
        "Points of accuracy gained from fewer missed calls at each "
        "distance from the line.\nOne point = one more call right in "
        "every 100.",
    )
    return fig


def plot_gain_by_place(parts: pd.DataFrame, title: str) -> Figure:
    """Draw the accuracy gained in each part of the zone, newest step."""
    newest = int(parts["season_to"].max())
    span = (NEW_ZONE_FIRST_SEASON - 1, newest)
    rows = span_rows(parts, BY_PLACE, span).sort_values("accuracy_gain_pp")
    gains = rows["accuracy_gain_pp"].to_numpy()
    fig, ax = plot_style.new_figure(height=5.2, top=0.78)
    fig.subplots_adjust(left=0.27, right=0.93, bottom=0.08)
    ax.barh(
        range(len(rows)),
        gains,
        height=0.5,
        color=plot_style.SERIES[0],
        zorder=3,
    )
    for place, gain in enumerate(gains):
        right = gain >= 0
        ax.annotate(
            signed_text(gain),
            (gain, place),
            xytext=(LABEL_GAP_POINTS if right else -LABEL_GAP_POINTS, 0),
            textcoords="offset points",
            ha="left" if right else "right",
            va="center",
            fontsize=10,
            color=plot_style.INK,
        )
    ax.axvline(0, color=plot_style.BASELINE, linewidth=1.2, zorder=2)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color=plot_style.GRID, linewidth=1)
    ax.spines["bottom"].set_visible(False)
    ax.margins(x=0.12)
    ax.set_yticks(range(len(rows)), rows.index)
    ax.tick_params(axis="y", labelsize=10.5, colors=plot_style.INK)
    ax.xaxis.set_major_formatter(lambda value, _: f"{value:+.2f}")
    plot_style.add_title(
        fig,
        title,
        f"Points of accuracy gained from {span[0]} to {span[1]}, by where "
        "the pitch was.\nInside = the batter's side. High and low also "
        "count pitches above and below the zone.",
    )
    return fig


def plot_tier_lines(by_tier: pd.DataFrame, title: str) -> Figure:
    """Draw each tier's share of calls right, season by season."""
    wide = by_tier.pivot(index="season", columns="tier", values="accuracy")
    seasons = [int(season) for season in wide.index]
    fig, ax = plot_style.new_figure(height=4.9, top=0.7)
    fig.subplots_adjust(left=0.09, right=0.93, bottom=0.1)
    for tier in wide.columns:
        values = wide[tier].to_numpy() * 100
        ax.plot(
            seasons,
            values,
            color=plot_style.TIER_COLORS[int(tier)],
            linewidth=2,
            marker="o",
            markersize=8,
            markeredgecolor=plot_style.SURFACE,
            markeredgewidth=2,
            label=f"Tier {int(tier)}: {TIER_NAMES[int(tier)]}",
            zorder=3,
        )
        ends = {0: (-10, "right"), -1: (10, "left")}
        for end, (shift, side) in ends.items():
            ax.annotate(
                f"{values[end]:.1f}%",
                (seasons[end], values[end]),
                xytext=(shift, 0),
                textcoords="offset points",
                ha=side,
                va="center",
                fontsize=10,
                color=plot_style.INK,
            )
    ax.set_xlim(seasons[0] - 0.75, seasons[-1] + 0.75)
    ax.set_xticks(seasons, [str(season) for season in seasons])
    ax.yaxis.set_major_locator(MultipleLocator(PERCENT_TICK))
    ax.yaxis.set_major_formatter(lambda value, _: f"{value:.0f}%")
    ax.legend(
        loc="lower left",
        bbox_to_anchor=(0.008, 0.71),
        bbox_transform=fig.transFigure,
        ncol=len(wide.columns),
        frameon=False,
        fontsize=9.5,
        labelcolor=plot_style.INK_SECONDARY,
        columnspacing=1.2,
        handlelength=1.4,
    )
    plot_style.add_title(
        fig,
        title,
        "Share of ball and strike calls that were right, by tier.\nA tier "
        "is formed again every season, on that season's strike zone.",
    )
    return fig


def steps_picture(league: pd.DataFrame, parts: pd.DataFrame) -> Figure:
    """Draw every step of league accuracy as a table for a slide."""
    league = league.set_index("season")
    seasons = [int(season) for season in league.index]
    pairs = list(pairwise(seasons))
    pairs.append((seasons[0], seasons[-1]))
    rows = []
    for season_from, season_to in pairs:
        start = league.loc[season_from]
        end = league.loc[season_to]
        kinds = span_rows(parts, BY_KIND, (season_from, season_to))
        gain = (end["accuracy"] - start["accuracy"]) * 100
        rows.append(
            [
                f"{season_from} to {season_to}",
                f"{start['accuracy']:.1%} to {end['accuracy']:.1%}",
                f"{gain:+.2f}",
                f"{kinds.at[FALSE_STRIKE, 'accuracy_gain_pp']:+.2f}",
                f"{kinds.at[FALSE_BALL, 'accuracy_gain_pp']:+.2f}",
                f"{start['misses_per_game']:.1f} to "
                f"{end['misses_per_game']:.1f}",
            ]
        )
    fig, (ax,) = slide_tables.new_table(SLIDE_WIDTH, len(rows))
    slide_tables.draw_table(ax, STEP_COLUMNS, rows)
    slide_tables.add_note(
        fig,
        "Gain = change in the share of calls right, in points (1 point = "
        "1 more call right in every 100). The two parts add up to the "
        "gain.\nThe parts swing in 2025 and 2026: umpires called a tighter "
        "zone in 2025, and the zone itself changed in 2026. Each season "
        "is graded on its own zone.",
    )
    return fig


def improved_rows(pool: pd.DataFrame, drops_first: bool) -> list:
    """Return the table rows of the umpires at one end of the list."""
    chosen = pool.sort_values(
        "accuracy_change_pp", ascending=drops_first
    ).head(SLIDE_ROWS)
    return [
        [
            row.official_name,
            f"{row.accuracy_from:.1%}",
            f"{row.accuracy_to:.1%}",
            f"{row.accuracy_change_pp:+.1f}" + ("*" if row.secure else ""),
            f"{int(row.tier_from)} to {int(row.tier_to)}",
        ]
        for row in chosen.itertuples()
    ]


def improved_picture(improvement: pd.DataFrame, span: str) -> Figure:
    """Draw the biggest gains and the biggest drops between two seasons."""
    pool = improvement[improvement["span"] == span]
    season_from, season_to = span.split(" to ")
    columns = [
        ("Umpire", 0.0, "left"),
        (season_from, 0.5, "right"),
        (season_to, 0.66, "right"),
        ("Change", 0.82, "right"),
        ("Tier", 1.0, "right"),
    ]
    fig, axes = slide_tables.new_table(
        SLIDE_WIDTH, SLIDE_ROWS, panels=len(IMPROVED_PANELS), heading=True
    )
    panels = zip(axes, IMPROVED_PANELS.items(), strict=True)
    for place, (ax, (heading, drops_first)) in enumerate(panels):
        slide_tables.draw_table(ax, columns, improved_rows(pool, drops_first))
        slide_tables.panel_heading(
            ax, f"{heading}, {span}", plot_style.SERIES[place]
        )
    chance = Z_95 * pool["se_change_pp"].median()
    league = (
        pool["accuracy_change_pp"] - pool["change_beyond_league_pp"]
    ).mean()
    least = umpire_tiers.MIN_PLATE_GAMES
    slide_tables.add_note(
        fig,
        f"Share of calls right. {len(pool)} umpires with {least} or more "
        f"plate games in both seasons. The league moved {league:+.1f} "
        "points.\n* = more than chance alone would explain. A change of "
        f"under about {chance:.1f} points can be chance.",
    )
    return fig


def build(
    tier_tables: dict[str, pd.DataFrame] | None = None,
) -> dict[str, pd.DataFrame]:
    """Build every table, keyed by the name of the CSV it is saved as."""
    if tier_tables is None:
        tier_tables = umpire_tiers.build()
    tiers = tier_tables["umpire_tiers"]
    calls = miss_distance.load_calls()
    first = int(tiers["season"].min())
    newest = int(tiers["season"].max())
    last_old = NEW_ZONE_FIRST_SEASON - 1
    improvement = [
        improvement_table(tiers, last_old, newest),
        improvement_table(tiers, first, newest),
    ]
    return {
        "accuracy_steps_by_season": league_steps(calls),
        "accuracy_gain_by_part": gain_by_part(calls),
        "tier_steps_by_season": tier_steps(tier_tables["tier_summary"]),
        "tier_followed_next_season": followed_table(tiers),
        "umpire_improvement": pd.concat(improvement, ignore_index=True),
        "stayed_left_joined": turnover_table(tiers, last_old, newest),
    }


def make_figures(tables: dict[str, pd.DataFrame]) -> dict[str, Figure]:
    """Draw the charts and save them to reports/figures."""
    parts = tables["accuracy_gain_by_part"]
    improvement = tables["umpire_improvement"]
    figures = {
        "accuracy_gain_by_distance": plot_gain_by_distance(
            parts, "All of the gain came from misses of 1 inch or more"
        ),
        "accuracy_gain_by_place": plot_gain_by_place(
            parts, "The gain came from the outside edge and the high corners"
        ),
        "tier_accuracy_by_season": plot_tier_lines(
            tables["tier_steps_by_season"],
            "Every tier got better. The bottom tier gained the most.",
        ),
        "slide_accuracy_steps": steps_picture(
            tables["accuracy_steps_by_season"], parts
        ),
        "slide_most_improved": improved_picture(
            improvement, improvement["span"].iloc[0]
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
    for name in ("accuracy_steps_by_season", "tier_followed_next_season"):
        print()
        print(tables[name].round(4).to_string(index=False))
    print()
    print(tables["stayed_left_joined"].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
