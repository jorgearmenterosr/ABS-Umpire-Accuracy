"""How each experience and age group misses its calls.

umpire_experience.py shows that umpires with more years, and older
umpires, are less accurate. This script asks what kind of calls they
miss. It sets the same groups beside the other measures of the study.

Measures for each group
- False strikes a game: balls called strikes. False balls a game: strikes
  called balls. Added together they are the missed calls a game.
- Lean: strike calls a game beyond the league's (umpire_profiles.py), and
  how many umpires of the group lean for sure to strikes or to balls.
- ABS challenges against the group's calls and the share that overturned
  the call. Only seasons with the challenge system have these.
- The share of the group that worked a postseason game that season.

Each season is graded on its own strike zone. The old-zone seasons are
added together as one period; the newest season stands alone.

Tables (reports/tables)
- experience_profile_measures.csv: one row per qualifying umpire-season.
- profile_by_experience.csv, profile_by_plate_years.csv,
  profile_by_age.csv: one row per group and period, and a row for all
  umpires.

Figures (reports/figures)
- false_calls_by_plate_years.png
- false_calls_by_age.png (only with birth dates)

Run from the project folder:  python src/experience_profiles.py
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.patches import Patch

import plot_style
import umpire_experience
import umpire_master
import umpire_profiles
import umpire_tiers
from umpire_experience import (
    BOOTSTRAP_REPS,
    BOOTSTRAP_SEED,
    MIN_UMPIRES_FOR_RANGE,
)
from umpire_tiers import UMPIRE_SEASON

PROJECT_DIR = plot_style.PROJECT_DIR
ALL_UMPIRES = "All umpires"
# The name of each table's split and the column that holds its groups.
SPLITS = {
    "experience": "experience_group",
    "plate_years": "plate_group",
    "age": "age_group",
}
PROFILE_COLUMNS = [
    "true_balls",
    "true_strikes",
    "false_strikes",
    "false_balls",
    "lean_per_game",
    "lean_side",
]
KINDS = {
    "false_strikes": "Balls called strikes",
    "false_balls": "Strikes called balls",
}
TITLES = {
    "plate_group": "Veteran umpires call more balls as strikes",
    "age_group": "Umpires aged 55 and over call more balls as strikes",
}
SPLIT_WORDS = {
    "experience_group": "years in MLB",
    "plate_group": "years behind the plate",
    "age_group": "age",
}
# How far each of the two columns stands from the middle of its group.
OFFSET = 0.15


def measures_table(
    labels: pd.DataFrame, profiles: pd.DataFrame
) -> pd.DataFrame:
    """Add the study's other measures to every qualifying umpire-season.

    The labels come from umpire_experience.py and the kinds of miss and
    the lean from umpire_profiles.py. Challenges and postseason work are
    counted from the data tables.
    """
    rows = labels[labels["qualifies"]].merge(
        profiles[[*UMPIRE_SEASON, *PROFILE_COLUMNS]],
        on=UMPIRE_SEASON,
        how="left",
        validate="one_to_one",
    )
    counts = umpire_master.challenge_counts()
    counts = counts[[*UMPIRE_SEASON, "challenges", "overturned"]]
    rows = rows.merge(counts, on=UMPIRE_SEASON, how="left")
    # No challenge at all in a season with the system counts as zero. In
    # a season without the system the cells stay empty.
    with_system = rows["season"].isin(counts["season"].unique())
    for column in ("challenges", "overturned"):
        rows[column] = rows[column].where(~with_system, rows[column].fillna(0))
    rows = rows.merge(
        umpire_master.postseason_work(), on=UMPIRE_SEASON, how="left"
    )
    rows["worked_postseason"] = rows["postseason_games"].fillna(0) > 0
    return rows


def ratio_interval(
    rows: pd.DataFrame, top: str, bottom: str, rng: np.random.Generator
) -> tuple[float, float]:
    """Return a 95% range for one sum divided by another.

    Umpires are resampled whole, so the seasons of one umpire stay
    together and are not counted as separate evidence.
    """
    by_umpire = rows.groupby("official_id")[[top, bottom]].sum()
    if len(by_umpire) < MIN_UMPIRES_FOR_RANGE:
        return float("nan"), float("nan")
    sums = by_umpire.to_numpy(dtype=float)
    picks = rng.integers(0, len(sums), size=(BOOTSTRAP_REPS, len(sums)))
    totals = sums[picks].sum(axis=1)
    low, high = np.percentile(totals[:, 0] / totals[:, 1], [2.5, 97.5])
    return float(low), float(high)


def challenge_numbers(group: pd.DataFrame, rng: np.random.Generator) -> dict:
    """Return the group's challenges, or empty cells without the system."""
    challenged = group[group["challenges"].notna()]
    numbers = dict.fromkeys(
        [
            "challenges",
            "overturned",
            "overturn_rate",
            "overturn_low",
            "overturn_high",
            "challenges_per_game",
            "overturns_per_game",
        ],
        float("nan"),
    )
    if challenged.empty or not challenged["challenges"].sum():
        return numbers
    games = challenged["plate_games"].sum()
    challenges = challenged["challenges"].sum()
    overturned = challenged["overturned"].sum()
    low, high = ratio_interval(challenged, "overturned", "challenges", rng)
    numbers.update(
        challenges=int(challenges),
        overturned=int(overturned),
        overturn_rate=overturned / challenges,
        overturn_low=low,
        overturn_high=high,
        challenges_per_game=challenges / games,
        overturns_per_game=overturned / games,
    )
    return numbers


def profile_row(group: pd.DataFrame, rng: np.random.Generator) -> dict:
    """Return every measure of one group of umpire-seasons."""
    games = group["plate_games"].sum()
    row = {
        "umpire_seasons": len(group),
        "umpires": group["official_id"].nunique(),
        "plate_games": int(games),
        "misses_per_game": group["missed"].sum() / games,
    }
    for kind in KINDS:
        low, high = ratio_interval(group, kind, "plate_games", rng)
        row[f"{kind}_per_game"] = group[kind].sum() / games
        row[f"{kind}_low"] = low
        row[f"{kind}_high"] = high
    row["false_strike_rate"] = (
        group["false_strikes"].sum() / group["true_balls"].sum()
    )
    row["false_ball_rate"] = (
        group["false_balls"].sum() / group["true_strikes"].sum()
    )
    row["mean_lean_per_game"] = group["lean_per_game"].mean()
    row["lean_to_strikes"] = int(group["lean_side"].eq("strikes").sum())
    row["lean_to_balls"] = int(group["lean_side"].eq("balls").sum())
    row.update(challenge_numbers(group, rng))
    row["share_worked_postseason"] = group["worked_postseason"].mean()
    return row


def group_profile(rows: pd.DataFrame, column: str) -> pd.DataFrame:
    """Return every measure for each group, and for all umpires.

    One row per group for every season, and for the old-zone seasons
    added together. The row for all umpires holds every qualifying
    umpire of the period, with or without a group.
    """
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    stacked = umpire_experience.with_periods(rows, column)
    everyone = umpire_experience.with_periods(rows, "official_id")
    out = []
    for period, in_period in stacked.groupby("period", observed=True):
        parts = list(in_period.groupby(column, observed=True))
        parts.append((ALL_UMPIRES, everyone[everyone["period"] == period]))
        for label, group in parts:
            out.append(
                {"period": period, column: label, **profile_row(group, rng)}
            )
    return pd.DataFrame(out)


def plot_false_calls(
    profile: pd.DataFrame, column: str, footnote: str = ""
) -> Figure:
    """Draw the two kinds of miss a game for each group, newest season.

    A group with very few umpires is not drawn: two or three umpires
    say little about a whole group. The footnote names it.
    """
    profile = profile.astype({"period": str, column: str})
    period = umpire_experience.periods_to_draw(profile)[-1]
    rows = profile[profile["period"] == period].set_index(column)
    rows = rows.loc[
        [
            group
            for group in umpire_experience.GROUP_ORDER[column]
            if group in rows.index
        ]
    ]
    small = rows["umpires"] < MIN_UMPIRES_FOR_RANGE
    notes = [footnote] if footnote else []
    notes += [
        f"Not drawn: {group} ({count} umpires)."
        for group, count in rows.loc[small, "umpires"].items()
    ]
    rows = rows[~small]
    groups = list(rows.index)
    tallest = max(rows[f"{kind}_per_game"].max() for kind in KINDS)

    fig, ax = plot_style.new_figure(height=4.9, top=0.7)
    fig.subplots_adjust(bottom=0.16)
    fig.text(
        0.02,
        0.02,
        " ".join(notes),
        fontsize=9,
        color=plot_style.INK_MUTED,
        ha="left",
        va="bottom",
    )
    ax.set_xlim(-0.6, len(groups) - 0.4)
    ax.set_ylim(0, tallest * 1.15)
    handles = []
    for index, (kind, name) in enumerate(KINDS.items()):
        heights = rows[f"{kind}_per_game"].tolist()
        shift = (2 * index - 1) * OFFSET
        positions = [place + shift for place in range(len(groups))]
        color = plot_style.SERIES[index]
        plot_style.rounded_columns(
            ax, positions, heights, [color] * len(groups)
        )
        plot_style.label_columns(
            ax, positions, heights, [f"{height:.1f}" for height in heights]
        )
        handles.append(Patch(facecolor=color, label=name))
    ax.set_xticks(
        range(len(groups)),
        [
            f"{group}\n{count} umpires"
            for group, count in zip(groups, rows["umpires"], strict=True)
        ],
    )
    ax.legend(
        handles=handles,
        loc="lower left",
        bbox_to_anchor=(0.008, 0.71),
        bbox_transform=fig.transFigure,
        ncol=len(handles),
        frameon=False,
        fontsize=10,
        labelcolor=plot_style.INK_SECONDARY,
        handlelength=1.0,
        handleheight=1.0,
        columnspacing=1.6,
    )
    plot_style.add_title(
        fig,
        TITLES[column],
        f"Missed calls a game in {period} by {SPLIT_WORDS[column]}, split "
        "by the kind of miss.\nThe two columns of a group add up to its "
        "missed calls a game.",
    )
    return fig


def build(tiers: pd.DataFrame | None = None) -> dict[str, pd.DataFrame]:
    """Build every table, keyed by the name of the CSV it is saved as.

    Pass the tier table if it is already built, to save building it twice.
    """
    if tiers is None:
        tiers = umpire_tiers.build()["umpire_tiers"]
    labels = umpire_experience.experience_table(
        tiers,
        umpire_experience.load_career(),
        umpire_experience.load_umpire_dates(),
    )
    profiles = umpire_profiles.build(tiers)["umpire_profiles"]
    rows = measures_table(labels, profiles)
    tables = {"experience_profile_measures": rows}
    for name, column in SPLITS.items():
        if rows[column].notna().any():
            tables[f"profile_by_{name}"] = group_profile(rows, column)
    return tables


def plot_plate_years(tables: dict[str, pd.DataFrame]) -> Figure:
    """Draw the kinds of miss for each group of years behind the plate."""
    return plot_false_calls(tables["profile_by_plate_years"], "plate_group")


def plot_age(tables: dict[str, pd.DataFrame]) -> Figure:
    """Draw the kinds of miss for each age group."""
    return plot_false_calls(
        tables["profile_by_age"],
        "age_group",
        umpire_experience.missing_age_note(
            tables["experience_profile_measures"]
        ),
    )


def make_figures(tables: dict[str, pd.DataFrame]) -> dict[str, Figure]:
    """Draw the charts and save them to reports/figures."""
    figures = {"false_calls_by_plate_years": plot_plate_years(tables)}
    if "profile_by_age" in tables:
        figures["false_calls_by_age"] = plot_age(tables)
    for name, fig in figures.items():
        path = plot_style.save_figure(fig, name)
        print(f"saved {path.relative_to(PROJECT_DIR)}")
    return figures


def main() -> None:
    """Build the tables and charts, save them and print a short summary."""
    if not umpire_experience.CAREER_PATH.exists():
        name = umpire_experience.CAREER_PATH.relative_to(PROJECT_DIR)
        print(f"no career file yet ({name}): run umpire_experience.py first")
        return
    tables = build()
    umpire_tiers.save(tables)
    for fig in make_figures(tables).values():
        plt.close(fig)
    show = [
        "period",
        "umpires",
        "misses_per_game",
        "false_strikes_per_game",
        "false_strikes_low",
        "false_strikes_high",
        "false_balls_per_game",
        "false_balls_low",
        "false_balls_high",
        "mean_lean_per_game",
        "lean_to_strikes",
        "lean_to_balls",
        "overturn_rate",
        "overturn_low",
        "overturn_high",
        "overturns_per_game",
        "share_worked_postseason",
    ]
    for name, column in SPLITS.items():
        key = f"profile_by_{name}"
        if key in tables:
            table = tables[key]
            keep = table["period"].isin(
                umpire_experience.periods_to_draw(table)
            )
            print()
            print(
                table.loc[keep, [column, *show]]
                .round(3)
                .to_string(index=False)
            )


if __name__ == "__main__":
    main()
