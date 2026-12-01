"""The umpires of each World Series and their regular-season numbers.

For every World Series in the data: who worked it, who was behind the
plate in each game, and how each of them did in the regular season of
that year (accuracy, tier), with his age and his years in MLB.

The grades are from the regular season. Postseason pitches are not
graded in this study. Each season is graded on its own strike zone.

Where the numbers come from
- data/tables/postseason_games and postseason_umpire_assignments: the
  games of type W (World Series) and who worked them, from the MLB Stats
  API.
- umpire_tiers.py: accuracy, accuracy above the league, rank and tier.
- umpire_experience.py: years in MLB and age.

Tables (reports/tables)
- world_series_umpires.csv: one row per umpire per World Series.
- world_series_plate_umpires.csv: the plate umpire of every game.
- world_series_summary.csv: each crew beside all umpires of the season.

Figures (reports/figures)
- slide_world_series.png: the newest crew as a table picture.
- slide_world_series_by_season.png: every crew by tier, age and years.
- world_series_accuracy.png: every World Series umpire against the league.

Run from the project folder:  python src/world_series_umpires.py
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

import plot_style
import slide_tables
import umpire_experience
import umpire_tiers
from umpire_tiers import TIER_NAMES, UMPIRE_SEASON

PROJECT_DIR = plot_style.PROJECT_DIR
TABLES_DIR = PROJECT_DIR / "data" / "tables"
WORLD_SERIES = "W"
PLATE = "Home Plate"
TOP_TIERS = (1, 2)
BOTTOM_TIERS = (4, 5)
CREW = "World Series crew"
EVERYONE = "All umpires"
ALL_SEASONS = "All seasons"
LABEL_COLUMNS = [
    "season",
    "official_id",
    "qualifies",
    "plate_games",
    "called_pitches",
    "correct",
    "missed",
    "accuracy",
    "league_accuracy",
    "aal_pp",
    "aal_shrunk_pp",
    "rank_in_season",
    "tier",
    "tier_name",
    "misses_per_game",
    "first_mlb_season",
    "years_in_mlb",
    "years_behind_plate",
    "experience_group",
    "age_at_season_start",
    "age_group",
]
# Where each column of the crew picture sits (0 = left edge, 1 = right
# edge) and the side its text is lined up on.
CREW_COLUMNS = [
    ("Umpire", 0.0, "left"),
    ("Plate in\ngame", 0.3, "right"),
    ("Age", 0.39, "right"),
    ("Years\nin MLB", 0.5, "right"),
    ("Tier", 0.56, "left"),
    ("Calls\nright", 0.87, "right"),
    ("Missed\na game", 1.0, "right"),
]
SEASON_COLUMNS = [
    ("World Series", 0.0, "left"),
    ("Tier 1", 0.25, "right"),
    ("Tier 2", 0.34, "right"),
    ("Tier 3", 0.43, "right"),
    ("Tier 4", 0.52, "right"),
    ("Tier 5", 0.61, "right"),
    ("Against\nthe league", 0.76, "right"),
    ("Average\nage", 0.88, "right"),
    ("Average\nyears in MLB", 1.0, "right"),
]
# How far apart the dots of one season stand on the chart.
DOT_STEP = 0.09


def load_series() -> pd.DataFrame:
    """Return who worked each World Series game, and at which base."""
    games = pd.read_parquet(
        TABLES_DIR / "postseason_games" / "all_seasons.parquet",
        columns=["game_pk", "season", "game_date", "game_type"],
    )
    games = games[games["game_type"] == WORLD_SERIES]
    games = games.sort_values(["season", "game_date", "game_pk"])
    games["series_game"] = games.groupby("season").cumcount() + 1
    work = pd.read_parquet(
        TABLES_DIR / "postseason_umpire_assignments" / "all_seasons.parquet",
        columns=["game_pk", "official_id", "official_name", "official_type"],
    )
    work = work.merge(
        games[["game_pk", "season", "game_date", "series_game"]],
        on="game_pk",
        how="inner",
    )
    return work.astype({"season": "int64", "official_id": "int64"})


def crew_table(
    series: pd.DataFrame, tiers: pd.DataFrame, labels: pd.DataFrame
) -> pd.DataFrame:
    """Return one row per umpire per World Series with his season."""
    behind_plate = series[series["official_type"] == PLATE]
    plate_games = (
        behind_plate.groupby(UMPIRE_SEASON)["series_game"]
        .agg(lambda games: ", ".join(str(game) for game in sorted(games)))
        .rename("plate_in_series_game")
    )
    crew = (
        series.groupby(UMPIRE_SEASON)
        .agg(
            official_name=("official_name", "last"),
            series_games=("game_pk", "nunique"),
        )
        .join(plate_games)
        .reset_index()
    )
    crew["plate_in_series_game"] = crew["plate_in_series_game"].fillna("")
    crew = crew.merge(
        labels[LABEL_COLUMNS],
        on=UMPIRE_SEASON,
        how="left",
        validate="one_to_one",
    )
    crew = crew.merge(
        tiers[[*UMPIRE_SEASON, "umpires_in_season"]],
        on=UMPIRE_SEASON,
        how="left",
    )
    return crew.sort_values(["season", "rank_in_season"]).reset_index(
        drop=True
    )


def plate_table(series: pd.DataFrame, crew: pd.DataFrame) -> pd.DataFrame:
    """Return the plate umpire of every World Series game."""
    keep = [
        "season",
        "official_id",
        "plate_games",
        "accuracy",
        "aal_pp",
        "rank_in_season",
        "umpires_in_season",
        "tier",
        "tier_name",
        "misses_per_game",
        "age_at_season_start",
        "years_in_mlb",
    ]
    games = series.loc[
        series["official_type"] == PLATE,
        ["season", "series_game", "game_date", "official_id", "official_name"],
    ]
    games = games.merge(crew[keep], on=UMPIRE_SEASON, how="left")
    return games.sort_values(["season", "series_game"]).reset_index(drop=True)


def describe(rows: pd.DataFrame) -> dict:
    """Return the main numbers of one group of umpire-seasons."""
    return {
        "umpires": len(rows),
        "accuracy": rows["correct"].sum() / rows["called_pitches"].sum(),
        "mean_aal_pp": rows["aal_pp"].mean(),
        "misses_per_game": rows["missed"].sum() / rows["plate_games"].sum(),
        "mean_rank": rows["rank_in_season"].mean(),
        **{
            f"tier_{tier}": int(rows["tier"].eq(tier).sum())
            for tier in TIER_NAMES
        },
        "share_top_tiers": rows["tier"].isin(TOP_TIERS).mean(),
        "share_bottom_tiers": rows["tier"].isin(BOTTOM_TIERS).mean(),
        "mean_age": rows["age_at_season_start"].mean(),
        "ages_known": int(rows["age_at_season_start"].notna().sum()),
        "mean_years_in_mlb": rows["years_in_mlb"].mean(),
    }


def summary_table(crew: pd.DataFrame, labels: pd.DataFrame) -> pd.DataFrame:
    """Set each crew beside all umpires of its season.

    The last two rows add every World Series together. Only umpires
    with 10 or more plate games are counted.
    """
    seasons = sorted(crew["season"].unique())
    groups = {
        CREW: crew[crew["qualifies"].eq(True)],
        EVERYONE: labels[labels["qualifies"] & labels["season"].isin(seasons)],
    }
    out = []
    for season in [*seasons, ALL_SEASONS]:
        for name, rows in groups.items():
            chosen = rows
            if season != ALL_SEASONS:
                chosen = rows[rows["season"] == season]
            out.append({"season": season, "group": name, **describe(chosen)})
    return pd.DataFrame(out)


def crew_picture(crew: pd.DataFrame, season: int) -> Figure:
    """Draw one World Series crew as a table, best rank first."""
    rows = crew[crew["season"] == season].sort_values("rank_in_season")
    cells = [
        [
            row.official_name,
            row.plate_in_series_game or "-",
            "-"
            if pd.isna(row.age_at_season_start)
            else f"{int(row.age_at_season_start)}",
            f"{int(row.years_in_mlb)}",
            f"Tier {int(row.tier)}   {row.tier_name}",
            f"{row.accuracy:.1%}",
            f"{row.misses_per_game:.1f}",
        ]
        for row in rows.itertuples()
    ]
    chips = [plot_style.TIER_COLORS[int(tier)] for tier in rows["tier"]]
    fig, (ax,) = slide_tables.new_table(11.0, len(cells), heading=True)
    slide_tables.draw_table(ax, CREW_COLUMNS, cells, chips)
    slide_tables.panel_heading(
        ax, f"The umpires of the {season} World Series", plot_style.SERIES[0]
    )
    umpires = int(rows["umpires_in_season"].iloc[0])
    slide_tables.add_note(
        fig,
        f"Tier, calls right and missed calls a game are from the {season} "
        f"regular season ({umpires} umpires). Age is on 1 January.\n"
        "Plate in game = the World Series game he called behind the plate.",
    )
    return fig


def by_season_picture(summary: pd.DataFrame) -> Figure:
    """Draw every crew on one line: its tiers, accuracy, age and years."""
    rows = summary[summary["group"] == CREW]
    cells = [
        [
            f"{row.season}",
            *(f"{getattr(row, f'tier_{tier}')}" for tier in TIER_NAMES),
            umpire_experience.signed(row.mean_aal_pp),
            f"{row.mean_age:.0f}",
            f"{row.mean_years_in_mlb:.0f}",
        ]
        for row in rows.itertuples()
    ]
    fig, (ax,) = slide_tables.new_table(11.0, len(cells))
    slide_tables.draw_table(ax, SEASON_COLUMNS, cells)
    slide_tables.add_note(
        fig,
        "Number of the seven umpires in each tier of that regular season. "
        "Tier 1 is the top 10%, Tier 5 the bottom 10%.\nAgainst the league "
        "= the crew's average accuracy above or below the league, in points.",
    )
    return fig


def plot_accuracy(crew: pd.DataFrame, summary: pd.DataFrame) -> Figure:
    """Draw every World Series umpire against the league of his season."""
    seasons = sorted(crew["season"].unique())
    fig, ax = plot_style.new_figure(height=4.9, top=0.7)
    fig.subplots_adjust(left=0.09, bottom=0.12)
    ax.spines["bottom"].set_visible(False)
    ax.axhline(0, color=plot_style.BASELINE, linewidth=1.2, zorder=1)
    for place, season in enumerate(seasons):
        rows = crew[crew["season"] == season].sort_values("rank_in_season")
        shifts = (np.arange(len(rows)) - (len(rows) - 1) / 2) * DOT_STEP
        ax.scatter(
            place + shifts,
            rows["aal_pp"],
            s=90,
            color=[plot_style.TIER_COLORS[int(tier)] for tier in rows["tier"]],
            edgecolor=plot_style.SURFACE,
            linewidth=2,
            zorder=3,
        )
    ax.set_xlim(-0.6, len(seasons) - 0.4)
    ax.margins(y=0.1)
    ax.set_xticks(range(len(seasons)), [str(season) for season in seasons])
    ax.yaxis.set_major_formatter(
        lambda value, _: "League" if value == 0 else f"{value:+.1f}"
    )
    handles = [
        Line2D(
            [],
            [],
            marker="o",
            linestyle="",
            markersize=8,
            color=plot_style.TIER_COLORS[tier],
            label=f"Tier {tier}",
        )
        for tier in TIER_NAMES
    ]
    ax.legend(
        handles=handles,
        loc="lower left",
        bbox_to_anchor=(0.008, 0.71),
        bbox_transform=fig.transFigure,
        ncol=len(handles),
        frameon=False,
        fontsize=10,
        labelcolor=plot_style.INK_SECONDARY,
        handletextpad=0.1,
        columnspacing=1.4,
    )
    total = summary[
        (summary["season"] == ALL_SEASONS) & (summary["group"] == CREW)
    ].iloc[0]
    top = int(total["tier_1"] + total["tier_2"])
    bottom = int(total["tier_4"] + total["tier_5"])
    plot_style.add_title(
        fig,
        "World Series umpires are close to the league average",
        "Each dot is one World Series umpire: his regular-season accuracy "
        "above or below the league, in points.\n"
        f"Of the {int(total['umpires'])} umpires, {top} were in Tier 1 or 2 "
        f"and {bottom} in Tier 4 or 5.",
    )
    return fig


def build(tiers: pd.DataFrame | None = None) -> dict[str, pd.DataFrame]:
    """Build every table, keyed by the name of the CSV it is saved as."""
    if tiers is None:
        tiers = umpire_tiers.build()["umpire_tiers"]
    labels = umpire_experience.experience_table(
        tiers,
        umpire_experience.load_career(),
        umpire_experience.load_umpire_dates(),
    )
    series = load_series()
    crew = crew_table(series, tiers, labels)
    return {
        "world_series_umpires": crew,
        "world_series_plate_umpires": plate_table(series, crew),
        "world_series_summary": summary_table(crew, labels),
    }


def make_figures(tables: dict[str, pd.DataFrame]) -> dict[str, Figure]:
    """Draw the pictures and save them to reports/figures."""
    crew = tables["world_series_umpires"]
    summary = tables["world_series_summary"]
    figures = {
        "slide_world_series": crew_picture(crew, int(crew["season"].max())),
        "slide_world_series_by_season": by_season_picture(summary),
        "world_series_accuracy": plot_accuracy(crew, summary),
    }
    for name, fig in figures.items():
        path = plot_style.save_figure(fig, name)
        print(f"saved {path.relative_to(PROJECT_DIR)}")
    return figures


def main() -> None:
    """Build the tables and pictures, save them and print a summary."""
    tables = build()
    umpire_tiers.save(tables)
    for fig in make_figures(tables).values():
        plt.close(fig)
    crew = tables["world_series_umpires"]
    show = [
        "season",
        "official_name",
        "series_games",
        "plate_in_series_game",
        "accuracy",
        "aal_pp",
        "rank_in_season",
        "tier",
        "misses_per_game",
        "age_at_season_start",
        "years_in_mlb",
    ]
    print()
    print(crew[show].round(3).to_string(index=False))
    print()
    print(tables["world_series_summary"].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
