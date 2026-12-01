"""ABS challenges against each umpire, set beside his accuracy.

A challenge is an outside check on an umpire. A player thinks the call
was wrong, and the ABS system says who is right. If our grading is sound,
the umpires we grade as more accurate should lose fewer challenges.

Only the seasons with the challenge system are used (2026 so far), and
only umpires with 10 or more plate games.

Tables (reports/tables)
- abs_challenges_by_umpire.csv: challenges, overturned calls and accuracy.
- abs_challenge_correlations.csv: how each challenge number moves with
  accuracy across umpires, with a 95% range.
- abs_challenges_by_tier.csv: the same numbers added up by tier, with
  each tier's share of all overturned calls and the kind of call.
- abs_overturned_by_distance.csv: how far from the line the overturned
  calls were, by tier.

Figures (reports/figures)
- overturn_rate_vs_accuracy.png
- overturn_rate_by_tier.png
- overturned_per_game_by_tier.png
- slide_overturned_by_tier.png: the tier numbers as a table picture.

Run from the project folder:  python src/abs_challenges.py
"""

import math

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.figure import Figure

import plot_style
import slide_tables
import umpire_profiles
import umpire_tiers
from miss_distance import ALL_DISTANCES, BANDS
from umpire_profiles import LINE_IN
from umpire_tiers import TIER_NAMES, UMPIRE_SEASON, Z_95

PROJECT_DIR = plot_style.PROJECT_DIR
TABLES_DIR = PROJECT_DIR / "data" / "tables"
# A correlation's range is worked out on n - 3 (Fisher's method).
FISHER_LOSS = 3
PITCH_KEYS = ["game_pk", "at_bat_index", "pitch_number"]
CHALLENGE_COLUMNS = [
    "season",
    *PITCH_KEYS,
    "original_call_code",
    "is_overturned",
]
# The call the umpire first made, and the columns that count it.
KIND_COLUMNS = {"C": "called_strikes", "B": "called_balls"}
ALL_TIERS = "All tiers"
MEASURES = {
    "overturn_rate": "share of challenges that overturned his call",
    "challenges_per_game": "challenges against him per plate game",
    "overturns_per_game": "overturned calls per plate game",
}
COUNT_COLUMNS = [
    "challenges",
    "overturned",
    "called_strikes_challenged",
    "called_strikes_overturned",
    "called_balls_challenged",
    "called_balls_overturned",
]
UMPIRE_COLUMNS = [
    "season",
    "official_id",
    "official_name",
    "tier",
    "tier_name",
    "plate_games",
    "called_pitches",
    "accuracy",
    "challenges",
    "overturned",
    "overturn_rate",
    "overturn_low",
    "overturn_high",
    "challenges_per_game",
    "overturns_per_game",
    "called_strikes_challenged",
    "called_strikes_overturned",
    "called_balls_challenged",
    "called_balls_overturned",
]
SLIDE_WIDTH = 12.5
SLIDE_COLUMNS = [
    ("Tier", 0.0, "left"),
    ("Umpires", 0.33, "right"),
    ("Challenges", 0.46, "right"),
    ("Overturned", 0.59, "right"),
    ("Share of all\noverturned", 0.73, "right"),
    ("Overturned\na game", 0.87, "right"),
    ("Share\noverturned", 1.0, "right"),
]


def load_challenges() -> pd.DataFrame:
    """Return every ABS challenge with its plate umpire and its pitch.

    from_line_in is how far the pitch was from the line that decides the
    call, in inches. It is empty when the pitch has no tracking.
    """
    challenges = pd.read_parquet(
        TABLES_DIR / "challenges" / "all_seasons.parquet",
        columns=CHALLENGE_COLUMNS,
    )
    challenges["is_overturned"] = challenges["is_overturned"].eq(True)
    umpires = umpire_tiers.load_plate_umpires()[["game_pk", "official_id"]]
    challenges = challenges.merge(umpires, on="game_pk", how="inner")
    pitches = pd.read_parquet(
        TABLES_DIR / "pitches_graded" / "all_seasons.parquet",
        columns=[*PITCH_KEYS, "distance_from_edge_in"],
    )
    challenges = challenges.merge(pitches, on=PITCH_KEYS, how="left")
    challenges["from_line_in"] = (
        challenges["distance_from_edge_in"] - LINE_IN
    ).abs()
    return challenges.drop(columns="distance_from_edge_in")


def challenge_counts(challenges: pd.DataFrame) -> pd.DataFrame:
    """Count each umpire's challenged and overturned calls.

    The counts are given in all and for each kind of call: a called
    strike (the batter asks) and a called ball (the defence asks).
    """
    counts = (
        challenges.groupby(UMPIRE_SEASON)["is_overturned"]
        .agg(challenges="size", overturned="sum")
        .reset_index()
    )
    counts["overturn_rate"] = counts["overturned"] / counts["challenges"]
    counts["overturn_low"], counts["overturn_high"] = (
        umpire_profiles.wilson_columns(
            counts["overturned"], counts["challenges"]
        )
    )
    by_kind = (
        challenges.groupby([*UMPIRE_SEASON, "original_call_code"])[
            "is_overturned"
        ]
        .agg(challenged="size", overturned="sum")
        .unstack("original_call_code", fill_value=0)
    )
    by_kind.columns = [
        f"{KIND_COLUMNS[code]}_{what}" for what, code in by_kind.columns
    ]
    return counts.merge(by_kind.reset_index(), on=UMPIRE_SEASON)


def umpire_table(
    tiers: pd.DataFrame, challenges: pd.DataFrame | None = None
) -> pd.DataFrame:
    """Return each qualifying umpire's challenges beside his accuracy."""
    if challenges is None:
        challenges = load_challenges()
    counts = challenge_counts(challenges)
    umpires = tiers[tiers["qualifies"]].merge(counts, on=UMPIRE_SEASON)
    umpires["challenges_per_game"] = (
        umpires["challenges"] / umpires["plate_games"]
    )
    umpires["overturns_per_game"] = (
        umpires["overturned"] / umpires["plate_games"]
    )
    return umpires.sort_values("overturn_rate")[UMPIRE_COLUMNS].reset_index(
        drop=True
    )


def correlation_table(umpires: pd.DataFrame) -> pd.DataFrame:
    """Return how each challenge number moves with accuracy.

    A correlation of -1 would mean the most accurate umpire always has
    the lowest number; 0 would mean no link at all.
    """
    half_width = Z_95 / math.sqrt(len(umpires) - FISHER_LOSS)
    rows = []
    for column, meaning in MEASURES.items():
        correlation = umpires["accuracy"].corr(umpires[column])
        centre = math.atanh(correlation)
        rows.append(
            {
                "measure": column,
                "meaning": meaning,
                "umpires": len(umpires),
                "correlation_with_accuracy": correlation,
                "low": math.tanh(centre - half_width),
                "high": math.tanh(centre + half_width),
            }
        )
    return pd.DataFrame(rows)


def tier_table(umpires: pd.DataFrame) -> pd.DataFrame:
    """Add the challenges up by performance tier.

    share_of_overturned is the tier's part of all overturned calls. A
    tier with more umpires has more of them, so the numbers for one
    game and one umpire are given too.
    """
    sums = {column: (column, "sum") for column in COUNT_COLUMNS}
    by_tier = (
        umpires.groupby(["tier", "tier_name"])
        .agg(
            umpires=("official_id", "count"),
            plate_games=("plate_games", "sum"),
            **sums,
        )
        .reset_index()
    )
    by_tier["overturn_rate"] = by_tier["overturned"] / by_tier["challenges"]
    by_tier["overturn_low"], by_tier["overturn_high"] = (
        umpire_profiles.wilson_columns(
            by_tier["overturned"], by_tier["challenges"]
        )
    )
    by_tier["challenges_per_game"] = (
        by_tier["challenges"] / by_tier["plate_games"]
    )
    by_tier["overturns_per_game"] = (
        by_tier["overturned"] / by_tier["plate_games"]
    )
    by_tier["overturned_per_umpire"] = (
        by_tier["overturned"] / by_tier["umpires"]
    )
    by_tier["share_of_overturned"] = (
        by_tier["overturned"] / by_tier["overturned"].sum()
    )
    by_tier["share_of_umpires"] = by_tier["umpires"] / by_tier["umpires"].sum()
    for kind in KIND_COLUMNS.values():
        by_tier[f"{kind}_overturn_rate"] = (
            by_tier[f"{kind}_overturned"] / by_tier[f"{kind}_challenged"]
        )
    return by_tier


def distance_table(
    challenges: pd.DataFrame, umpires: pd.DataFrame
) -> pd.DataFrame:
    """Return how far from the line the overturned calls were, by tier.

    One row per tier and distance band, and the same for all tiers. Only
    overturned calls whose pitch has tracking are counted.
    """
    labels = umpires[[*UMPIRE_SEASON, "tier"]].astype({"tier": int})
    lost = challenges[
        challenges["is_overturned"] & challenges["from_line_in"].notna()
    ].merge(labels, on=UMPIRE_SEASON, how="inner")
    lost["band"] = pd.cut(
        lost["from_line_in"],
        bins=[0.0, *BANDS.values()],
        labels=list(BANDS),
        right=False,
    ).astype(str)
    groups = {TIER_NAMES[tier]: part for tier, part in lost.groupby("tier")}
    groups[ALL_TIERS] = lost
    rows = []
    for name, part in groups.items():
        counts = part["band"].value_counts()
        for band in [*BANDS, ALL_DISTANCES]:
            count = len(part) if band == ALL_DISTANCES else counts.get(band, 0)
            rows.append(
                {
                    "tier_name": name,
                    "band": band,
                    "overturned": int(count),
                    "share_of_tier": count / len(part),
                    "median_distance_in": part["from_line_in"].median(),
                }
            )
    return pd.DataFrame(rows)


def plot_overturn_vs_accuracy(
    umpires: pd.DataFrame, correlations: pd.DataFrame
) -> Figure:
    """Draw each umpire's accuracy against his overturn rate."""
    season = int(umpires["season"].iloc[0])
    row = correlations.set_index("measure").loc["overturn_rate"]
    fig, ax = plot_style.new_figure(height=5.0, top=0.76)
    fig.subplots_adjust(bottom=0.15)
    ax.scatter(
        umpires["accuracy"] * 100,
        umpires["overturn_rate"] * 100,
        s=80,
        color=plot_style.SERIES[0],
        edgecolor=plot_style.SURFACE,
        linewidth=2,
        zorder=3,
    )
    ax.xaxis.set_major_formatter(lambda value, _: f"{value:.1f}%")
    ax.yaxis.set_major_formatter(lambda value, _: f"{value:.0f}%")
    ax.set_xlabel(
        "Share of his calls that were right (our grading)",
        fontsize=10,
        color=plot_style.INK_SECONDARY,
        labelpad=8,
    )
    correlation = f"{row['correlation_with_accuracy']:.2f}"
    plot_style.add_title(
        fig,
        "More accurate umpires get fewer calls overturned",
        "Share of ABS challenges that overturned the umpire's call.\n"
        f"Each dot is one plate umpire, {season}. Correlation: {correlation}.",
    )
    return fig


def tier_columns(by_tier: pd.DataFrame, column: str, pattern: str) -> Figure:
    """Draw one number for each tier as a column in the tier's colour."""
    tiers = by_tier["tier"].astype(int).tolist()
    heights = by_tier[column].tolist()
    positions = list(range(len(tiers)))
    fig, ax = plot_style.new_figure()
    ax.set_xlim(-0.6, len(tiers) - 0.4)
    ax.set_ylim(0, max(heights) * 1.2)
    plot_style.rounded_columns(
        ax,
        positions,
        heights,
        [plot_style.TIER_COLORS[tier] for tier in tiers],
    )
    plot_style.label_columns(
        ax, positions, heights, [pattern.format(height) for height in heights]
    )
    ax.set_xticks(
        positions,
        [
            f"Tier {tier}\n{name}"
            for tier, name in zip(tiers, by_tier["tier_name"], strict=True)
        ],
    )
    return fig


def plot_overturn_by_tier(by_tier: pd.DataFrame, season: int) -> Figure:
    """Draw the share of challenges lost by the umpires of each tier."""
    rates = by_tier.assign(percent=by_tier["overturn_rate"] * 100)
    fig = tier_columns(rates, "percent", "{:.0f}%")
    fig.axes[0].yaxis.set_major_formatter(lambda value, _: f"{value:.0f}%")
    plot_style.add_title(
        fig,
        "Players win more challenges against lower-tier umpires",
        "Share of ABS challenges that overturned the umpire's call, by "
        f"tier, {season}.",
    )
    return fig


def plot_overturned_per_game(by_tier: pd.DataFrame, season: int) -> Figure:
    """Draw the overturned calls a game of the umpires of each tier."""
    fig = tier_columns(by_tier, "overturns_per_game", "{:.1f}")
    plot_style.add_title(
        fig,
        "Bottom-tier umpires have the most calls overturned a game",
        "Calls overturned by an ABS challenge for each game behind the "
        f"plate, by tier, {season}.",
    )
    return fig


def tier_picture(by_tier: pd.DataFrame, season: int) -> Figure:
    """Draw the challenge numbers of each tier as a table for a slide."""
    rows = [
        [
            f"Tier {int(row.tier)}   {row.tier_name}",
            f"{int(row.umpires)}",
            f"{int(row.challenges):,}",
            f"{int(row.overturned):,}",
            f"{row.share_of_overturned:.0%}",
            f"{row.overturns_per_game:.1f}",
            f"{row.overturn_rate:.0%}",
        ]
        for row in by_tier.itertuples()
    ]
    challenges = int(by_tier["challenges"].sum())
    overturned = int(by_tier["overturned"].sum())
    games = int(by_tier["plate_games"].sum())
    rows.append(
        [
            ALL_TIERS,
            f"{int(by_tier['umpires'].sum())}",
            f"{challenges:,}",
            f"{overturned:,}",
            "100%",
            f"{overturned / games:.1f}",
            f"{overturned / challenges:.0%}",
        ]
    )
    chips = [plot_style.TIER_COLORS[int(tier)] for tier in by_tier["tier"]]
    chips.append(plot_style.BASELINE)
    fig, (ax,) = slide_tables.new_table(SLIDE_WIDTH, len(rows))
    slide_tables.draw_table(ax, SLIDE_COLUMNS, rows, chips)
    most = by_tier.loc[by_tier["overturned"].idxmax()]
    most_a_game = by_tier.loc[by_tier["overturns_per_game"].idxmax()]
    least = umpire_tiers.MIN_PLATE_GAMES
    slide_tables.add_note(
        fig,
        f"{season} regular season, plate umpires with {least} or more "
        "games behind the plate. Overturned = the ABS system showed the "
        f"call was wrong.\nTier {int(most.tier)} has the most overturned "
        f"calls in all: it holds {most.share_of_umpires:.0%} of the "
        f"umpires. For each game, Tier {int(most_a_game.tier)} has the "
        "most.",
    )
    return fig


def build() -> dict[str, pd.DataFrame]:
    """Build every table, keyed by the name of the CSV it is saved as."""
    tiers = umpire_tiers.build()["umpire_tiers"]
    challenges = load_challenges()
    umpires = umpire_table(tiers, challenges)
    return {
        "abs_challenges_by_umpire": umpires,
        "abs_challenge_correlations": correlation_table(umpires),
        "abs_challenges_by_tier": tier_table(umpires),
        "abs_overturned_by_distance": distance_table(challenges, umpires),
    }


def make_figures(tables: dict[str, pd.DataFrame]) -> dict[str, Figure]:
    """Draw the charts and save them to reports/figures."""
    umpires = tables["abs_challenges_by_umpire"]
    by_tier = tables["abs_challenges_by_tier"]
    season = int(umpires["season"].iloc[0])
    figures = {
        "overturn_rate_vs_accuracy": plot_overturn_vs_accuracy(
            umpires, tables["abs_challenge_correlations"]
        ),
        "overturn_rate_by_tier": plot_overturn_by_tier(by_tier, season),
        "overturned_per_game_by_tier": plot_overturned_per_game(
            by_tier, season
        ),
        "slide_overturned_by_tier": tier_picture(by_tier, season),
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
    print(tables["abs_challenge_correlations"].round(3).to_string(index=False))
    print()
    print(tables["abs_challenges_by_tier"].round(3).T.to_string())
    print()
    print(tables["abs_overturned_by_distance"].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
