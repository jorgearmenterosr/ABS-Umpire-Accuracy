"""Count 2026 ABS challenges and overturns by month.

Challenges per game divides by every 2026 game played that month
(cancelled games left out), not only games that had a challenge.

Usage:  python src/challenges_by_month.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import plot_style
from stats_helpers import wilson_interval

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_TABLES = PROJECT_DIR / "data" / "tables"
CHALLENGES_PATH = DATA_TABLES / "challenges_enriched" / "all_seasons.parquet"
GAMES_PATH = DATA_TABLES / "games" / "all_seasons.parquet"
TABLES_DIR = PROJECT_DIR / "reports" / "tables"

SEASON = 2026
PLAYED_STATUSES = ("Final", "Completed Early")
MONTH_NAMES = {
    3: "Mar", 4: "Apr", 5: "May", 6: "Jun", 7: "Jul", 8: "Aug", 9: "Sep",
    10: "Oct",
}
REQUIRED_COLUMNS = [
    "game_pk",
    "game_date",
    "plate_umpire_id",
    "original_call_code",
    "is_overturned",
]


def load_challenges():
    """Load 2026 challenges and check the columns this task needs."""
    if not CHALLENGES_PATH.exists():
        raise FileNotFoundError(
            f"Challenges file not found: {CHALLENGES_PATH}\n"
            "Run src/enrich_challenges.py first."
        )
    challenges = pd.read_parquet(CHALLENGES_PATH)
    missing = set(REQUIRED_COLUMNS) - set(challenges.columns)
    if missing:
        raise ValueError(f"Challenges file lacks columns: {sorted(missing)}")
    if challenges["is_overturned"].isna().any():
        raise ValueError("Some challenges have no is_overturned value.")
    challenges["game_date"] = pd.to_datetime(challenges["game_date"])
    challenges = challenges.loc[
        challenges["game_date"].dt.year.eq(SEASON)
    ].copy()
    challenges["month"] = challenges["game_date"].dt.month
    challenges["is_overturned"] = challenges["is_overturned"].astype(bool)
    return challenges


def games_by_month():
    """Count 2026 games played in each month."""
    games = pd.read_parquet(
        GAMES_PATH, columns=["game_pk", "season", "game_date", "status"]
    )
    games = games.loc[
        games["season"].eq(SEASON) & games["status"].isin(PLAYED_STATUSES)
    ].drop_duplicates("game_pk")
    games["month"] = pd.to_datetime(games["game_date"]).dt.month
    return games.groupby("month")["game_pk"].nunique().rename("games")


def monthly_table(challenges, games):
    """Return challenges, overturns, rate with CI and per-game rate."""
    table = (
        challenges.groupby("month")
        .agg(
            challenges=("is_overturned", "size"),
            overturned=("is_overturned", "sum"),
        )
        .join(games, how="outer")
        .fillna(0)
        .astype(int)
        .reset_index()
    )
    table.insert(1, "month_name", table["month"].map(MONTH_NAMES))
    table["overturn_rate"] = table["overturned"] / table["challenges"]
    bounds = [
        wilson_interval(int(won), int(total))
        for won, total in zip(table["overturned"], table["challenges"])
    ]
    table["ci_low"] = [bound[0] for bound in bounds]
    table["ci_high"] = [bound[1] for bound in bounds]
    table["challenges_per_game"] = table["challenges"] / table["games"]
    return table


def plot_monthly(table, season_rate):
    """Save overturn rate by month with Wilson bars and volume labels."""
    first = table.iloc[0]
    last = table.iloc[-1]
    change = (last["overturn_rate"] - first["overturn_rate"]) * 100
    overlap = (
        first["ci_low"] <= last["ci_high"]
        and last["ci_low"] <= first["ci_high"]
    )
    if overlap:
        trend = "held roughly steady"
    elif change > 0:
        trend = "rose"
    else:
        trend = "fell"
    title = (
        f"Teams challenged more often as {SEASON} went on "
        f"({first['challenges_per_game']:.1f} to "
        f"{last['challenges_per_game']:.1f} per game),\n"
        f"but the overturn rate {trend} "
        f"({first['overturn_rate']:.0%} in {first['month_name']}, "
        f"{last['overturn_rate']:.0%} in {last['month_name']})"
    )
    subtitle = (
        f"{table['challenges'].sum():,} challenges, "
        f"{season_rate:.1%} overturned; teams challenged "
        f"{table['challenges'].sum() / table['games'].sum():.2f} "
        "times per game"
    )

    fig, ax = plot_style.new_figure(width=9, height=6.2, top=0.76)
    fig.subplots_adjust(bottom=0.2)
    rate = table["overturn_rate"].to_numpy() * 100
    ax.errorbar(
        table["month"],
        rate,
        yerr=[
            rate - table["ci_low"].to_numpy() * 100,
            table["ci_high"].to_numpy() * 100 - rate,
        ],
        color=plot_style.SERIES[0],
        marker="o",
        linewidth=2.2,
        capsize=3,
    )
    ax.axhline(
        season_rate * 100,
        color=plot_style.BASELINE,
        linestyle="--",
        linewidth=1,
    )
    ax.text(
        table["month"].max() + 0.25,
        season_rate * 100,
        "season",
        va="center",
        fontsize=9,
        color=plot_style.INK_MUTED,
    )
    ax.set_xticks(
        table["month"],
        [
            f"{row.month_name}\n{row.challenges:,} ch.\n"
            f"{row.challenges_per_game:.2f}/game"
            for row in table.itertuples()
        ],
    )
    ax.set_xlim(table["month"].min() - 0.5, table["month"].max() + 0.8)
    low = np.floor(table["ci_low"].min() * 100 / 5) * 5
    high = np.ceil(table["ci_high"].max() * 100 / 5) * 5
    ax.set_ylim(low, high)
    ax.set_ylabel("Challenges overturned (%)", color=plot_style.INK_MUTED)
    plot_style.add_title(fig, title, subtitle)
    fig.text(
        0.02,
        0.02,
        "Bars are 95% Wilson intervals. Per-game counts divide by every "
        f"game played that month. March is the {SEASON} season's "
        "opening week.",
        fontsize=8.5,
        color=plot_style.INK_SECONDARY,
    )
    path = plot_style.save_figure(fig, f"challenges_by_month_{SEASON}")
    plt.close(fig)
    print(f"Saved {path.relative_to(PROJECT_DIR)}\n  title: {title}")


def main():
    """Build the monthly challenge table and chart for 2026."""
    challenges = load_challenges()
    games = games_by_month()
    unmatched = set(challenges["month"]) - set(games.index)
    if unmatched:
        raise ValueError(f"Challenge months with no games: {unmatched}")

    table = monthly_table(challenges, games)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    path = TABLES_DIR / f"challenges_by_month_{SEASON}.csv"
    table.to_csv(path, index=False)
    print(f"Saved {path.relative_to(PROJECT_DIR)} ({len(table)} rows)")

    season_rate = table["overturned"].sum() / table["challenges"].sum()
    print(
        f"{SEASON}: {table['challenges'].sum():,} challenges, "
        f"{table['overturned'].sum():,} overturned ({season_rate:.2%}), "
        f"{table['games'].sum():,} games"
    )
    shown = table.assign(
        overturn_pct=table["overturn_rate"] * 100,
        ci_low_pct=table["ci_low"] * 100,
        ci_high_pct=table["ci_high"] * 100,
    )
    print(
        shown[
            [
                "month_name",
                "games",
                "challenges",
                "overturned",
                "overturn_pct",
                "ci_low_pct",
                "ci_high_pct",
                "challenges_per_game",
            ]
        ]
        .round(2)
        .to_string(index=False)
    )
    plot_monthly(table, season_rate)


if __name__ == "__main__":
    main()
