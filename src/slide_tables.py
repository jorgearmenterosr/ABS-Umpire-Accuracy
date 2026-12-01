"""Table pictures for the slides.

A notebook table is hard to read on a slide: too many columns and small
text. This script draws only the columns a slide needs, as a picture in
the same look as the study's charts. The numbers come straight from
umpire_tiers.py and umpire_experience.py; nothing is worked out here.

Figures (reports/figures)
- slide_tiers.png: what each tier looks like in the newest season.
- slide_best_and_worst.png: the Tier 1 and Tier 5 umpires of that season.
- slide_accuracy_by_tier.png: share of calls right, every tier and season.
- slide_misses_by_tier.png: missed calls a game, every tier and season.
- slide_experience_tiers.png: accuracy by years in MLB.
- slide_plate_years_tiers.png: accuracy by years behind the plate.
- slide_age_tiers.png: accuracy by age (only with birth dates).

Run from the project folder:  python src/slide_tables.py
"""

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure

import plot_style
import umpire_experience
import umpire_tiers
from umpire_tiers import QUARTER_SHARE, TIER_NAMES, TOP_SHARE

PROJECT_DIR = plot_style.PROJECT_DIR
ROW_INCHES = 0.46
EDGE_INCHES = 0.3
NOTE_INCHES = 0.55
HEADING_INCHES = 0.5
HEADER_SIZE = 11
BODY_SIZE = 13
NOTE_SIZE = 9.5
CHIP_AREA = 150
CHIP_SPACE = 0.045
# Where the header text stands in its row and how far apart two lines
# of a header are. A row is 1 high.
HEADER_BASE = 0.72
HEADER_LINE = 0.38
BEST_TIER = 1
WORST_TIER = 5
# Where each column sits across the table (0 = left edge, 1 = right edge)
# and the side its text is lined up on.
TIER_COLUMNS = [
    ("Tier", 0.0, "left"),
    ("Who is in it", 0.34, "left"),
    ("Umpires", 0.62, "right"),
    ("Calls right", 0.79, "right"),
    ("Missed a game", 1.0, "right"),
]
UMPIRE_COLUMNS = [
    ("Rank", 0.09, "right"),
    ("Umpire", 0.15, "left"),
    ("Games", 0.66, "right"),
    ("Calls\nright", 0.83, "right"),
    ("Missed\na game", 1.0, "right"),
]
# The columns after the name of the group. The header of the first
# column says what the groups are.
GROUP_COLUMNS = [
    ("Umpires", 0.5, "right"),
    ("Calls\nright", 0.645, "right"),
    ("Missed\na game", 0.81, "right"),
    ("Against\nthe league", 1.0, "right"),
]
GROUP_WIDTH = 12.5
GROUP_HEADERS = {
    "experience_group": "Years in MLB",
    "plate_group": "Years behind the plate",
    "age_group": "Age",
}


def tier_shares() -> dict[int, str]:
    """Say in words which share of the umpires each tier holds."""
    top = round(TOP_SHARE * 100)
    next_to_top = round((QUARTER_SHARE - TOP_SHARE) * 100)
    middle = round((1 - 2 * QUARTER_SHARE) * 100)
    return {
        1: f"Top {top}%",
        2: f"Next {next_to_top}%",
        3: f"Middle {middle}%",
        4: f"Next {next_to_top}%",
        5: f"Bottom {top}%",
    }


def new_table(
    width: float, rows: int, panels: int = 1, heading: bool = False
) -> tuple[Figure, list[Axes]]:
    """Return a figure sized for a table, with one axes for each panel."""
    plot_style.use_study_font()
    top = EDGE_INCHES + (HEADING_INCHES if heading else 0)
    bottom = EDGE_INCHES + NOTE_INCHES
    height = (rows + 1) * ROW_INCHES + top + bottom
    fig, axes = plt.subplots(
        1, panels, figsize=(width, height), facecolor=plot_style.SURFACE
    )
    fig.subplots_adjust(
        left=EDGE_INCHES / width,
        right=1 - EDGE_INCHES / width,
        top=1 - top / height,
        bottom=bottom / height,
        wspace=0.12,
    )
    axes = [axes] if panels == 1 else list(axes)
    for ax in axes:
        ax.set_xlim(0, 1)
        ax.set_ylim(rows + 1, 0)
        ax.axis("off")
    return fig, axes


def draw_table(
    ax: Axes, columns: list, rows: list, chips: list | None = None
) -> None:
    """Write a table: a header, a line under it, then one line a row.

    A chip is a small square of colour in front of a row's first cell.
    """
    for title, x, side in columns:
        for step, line in enumerate(reversed(title.split("\n"))):
            ax.text(
                x,
                HEADER_BASE - step * HEADER_LINE,
                line,
                ha=side,
                va="baseline",
                fontsize=HEADER_SIZE,
                fontweight="bold",
                color=plot_style.INK_SECONDARY,
            )
    ax.hlines(1, 0, 1, color=plot_style.BASELINE, linewidth=1.2)
    for number, cells in enumerate(rows):
        middle = number + 1.5
        indent = 0.0
        if chips is not None:
            ax.scatter(
                [CHIP_SPACE / 3],
                [middle],
                marker="s",
                s=CHIP_AREA,
                color=chips[number],
                clip_on=False,
            )
            indent = CHIP_SPACE
        for place, ((_, x, side), cell) in enumerate(
            zip(columns, cells, strict=True)
        ):
            ax.text(
                x + (indent if place == 0 else 0),
                middle,
                cell,
                ha=side,
                va="center",
                fontsize=BODY_SIZE,
                color=plot_style.INK,
            )
        if number < len(rows) - 1:
            ax.hlines(number + 2, 0, 1, color=plot_style.GRID, linewidth=1)


def add_note(fig: Figure, note: str) -> None:
    """Write a small note of one or two lines under the table."""
    width, height = fig.get_size_inches()
    fig.text(
        EDGE_INCHES / width,
        EDGE_INCHES / height,
        note,
        fontsize=NOTE_SIZE,
        color=plot_style.INK_MUTED,
        ha="left",
        va="bottom",
    )


def season_note(tiers: pd.DataFrame, season: int) -> str:
    """Say which umpires a table of one season covers."""
    pool = tiers[tiers["qualifies"] & (tiers["season"] == season)]
    least = umpire_tiers.MIN_PLATE_GAMES
    return (
        f"{season} regular season. {len(pool)} plate umpires with {least} "
        "or more games behind the plate.\n"
    )


def tier_picture(tables: dict[str, pd.DataFrame], season: int) -> Figure:
    """Draw what each tier looks like in one season."""
    summary = tables["tier_summary"]
    summary = summary[summary["season"] == season].sort_values("tier")
    shares = tier_shares()
    rows = [
        [
            f"Tier {int(row.tier)}   {row.tier_name}",
            shares[int(row.tier)],
            f"{int(row.umpires)}",
            f"{row.accuracy:.1%}",
            f"{row.misses_per_game:.1f}",
        ]
        for row in summary.itertuples()
    ]
    chips = [plot_style.TIER_COLORS[int(tier)] for tier in summary["tier"]]
    fig, (ax,) = new_table(8.0, len(rows))
    draw_table(ax, TIER_COLUMNS, rows, chips)
    note = season_note(tables["umpire_tiers"], season)
    add_note(fig, note + "Missed a game = wrong ball and strike calls a game.")
    return fig


def panel_heading(ax: Axes, text: str, color: str) -> None:
    """Write a bold heading with a square of colour above a table."""
    ax.scatter(
        [0.012], [-0.6], marker="s", s=CHIP_AREA, color=color, clip_on=False
    )
    ax.text(
        0.045,
        -0.6,
        text,
        ha="left",
        va="center",
        fontsize=BODY_SIZE + 1,
        fontweight="bold",
        color=plot_style.INK,
    )


def umpire_rows(pool: pd.DataFrame, tier: int) -> list:
    """Return the table rows of one tier's umpires, best rank first."""
    chosen = pool[pool["tier"] == tier].sort_values("rank_in_season")
    return [
        [
            f"{int(row.rank_in_season)}",
            row.official_name,
            f"{int(row.plate_games)}",
            f"{row.accuracy:.1%}",
            f"{row.misses_per_game:.1f}",
        ]
        for row in chosen.itertuples()
    ]


def best_and_worst_picture(
    tables: dict[str, pd.DataFrame], season: int
) -> Figure:
    """Draw the Tier 1 umpires beside the Tier 5 umpires of one season."""
    tiers = tables["umpire_tiers"]
    pool = tiers[tiers["qualifies"] & (tiers["season"] == season)]
    shares = tier_shares()
    panels = {
        tier: umpire_rows(pool, tier) for tier in (BEST_TIER, WORST_TIER)
    }
    longest = max(len(rows) for rows in panels.values())
    fig, axes = new_table(11.0, longest, panels=2, heading=True)
    for ax, (tier, rows) in zip(axes, panels.items(), strict=True):
        draw_table(ax, UMPIRE_COLUMNS, rows)
        panel_heading(
            ax,
            f"Tier {tier}: {TIER_NAMES[tier]} ({shares[tier].lower()})",
            plot_style.TIER_COLORS[tier],
        )
    note = season_note(tiers, season)
    add_note(fig, f"{note}Rank 1 is the most accurate umpire.")
    return fig


def by_season_picture(
    tables: dict[str, pd.DataFrame], column: str, pattern: str, note: str
) -> Figure:
    """Draw one number for every tier (across) and season (down)."""
    summary = tables["tier_summary"]
    wide = summary.pivot(index="season", columns="tier", values=column)
    tiers = [int(tier) for tier in wide.columns]
    step = 0.82 / len(tiers)
    columns = [("Season", 0.0, "left")] + [
        (f"Tier {tier}", 0.18 + step * (place + 1), "right")
        for place, tier in enumerate(tiers)
    ]
    rows = [
        [f"{int(season)}", *(pattern.format(value) for value in values)]
        for season, values in zip(wide.index, wide.to_numpy(), strict=True)
    ]
    fig, (ax,) = new_table(8.0, len(rows))
    draw_table(ax, columns, rows)
    add_note(fig, note)
    return fig


def group_picture(by_group: pd.DataFrame, column: str, note: str) -> Figure:
    """Draw the groups of one split: old-zone seasons beside the newest.

    The table comes from umpire_experience.accuracy_by_group. The two
    periods are the same two the chart of that split shows.
    """
    by_group = by_group.astype({"period": str, column: str})
    periods = umpire_experience.periods_to_draw(by_group)
    present = set(by_group[column])
    groups = [
        group
        for group in umpire_experience.GROUP_ORDER[column]
        if group in present
    ]
    columns = [(GROUP_HEADERS[column], 0.0, "left"), *GROUP_COLUMNS]
    fig, axes = new_table(
        GROUP_WIDTH, len(groups), panels=len(periods), heading=True
    )
    for place, (ax, period) in enumerate(zip(axes, periods, strict=True)):
        rows = by_group[by_group["period"] == period].set_index(column)
        cells = [
            [
                group,
                f"{int(rows.at[group, 'umpires'])}",
                f"{rows.at[group, 'accuracy']:.1%}",
                f"{rows.at[group, 'misses_per_game']:.1f}",
                umpire_experience.signed(rows.at[group, "mean_aal_pp"]),
            ]
            for group in groups
            if group in rows.index
        ]
        draw_table(ax, columns, cells)
        panel_heading(
            ax,
            umpire_experience.period_name(period),
            plot_style.SERIES[place],
        )
    add_note(fig, note)
    return fig


def make_group_figures(tables: dict[str, pd.DataFrame]) -> dict[str, Figure]:
    """Draw the experience and age tables and save them.

    The tables come from umpire_experience.build().
    """
    right = (
        "Calls right = share of ball and strike calls that were right. "
        "Missed a game = wrong calls a game."
    )
    league = (
        "Against the league = points above or below the league of the "
        "same season."
    )
    figures = {
        "slide_experience_tiers": group_picture(
            tables["accuracy_by_experience"],
            "experience_group",
            f"{right}\n{league}",
        ),
        "slide_plate_years_tiers": group_picture(
            tables["accuracy_by_plate_years"],
            "plate_group",
            f"{right}\n{league}",
        ),
    }
    if "accuracy_by_age" in tables:
        missing = umpire_experience.missing_age_note(
            tables["umpire_experience"]
        )
        figures["slide_age_tiers"] = group_picture(
            tables["accuracy_by_age"],
            "age_group",
            f"{right}\n{league} {missing}",
        )
    for name, fig in figures.items():
        path = plot_style.save_figure(fig, name)
        print(f"saved {path.relative_to(PROJECT_DIR)}")
    return figures


def make_figures(
    tables: dict[str, pd.DataFrame] | None = None,
) -> dict[str, Figure]:
    """Draw the table pictures and save them to reports/figures."""
    if tables is None:
        tables = umpire_tiers.build()
    season = int(tables["umpire_tiers"]["season"].max())
    own_zone = (
        "Each season is graded on its own strike zone.\nTier 1 is the top "
        "10% of umpires, Tier 5 the bottom 10%."
    )
    figures = {
        "slide_tiers": tier_picture(tables, season),
        "slide_best_and_worst": best_and_worst_picture(tables, season),
        "slide_accuracy_by_tier": by_season_picture(
            tables,
            "accuracy",
            "{:.1%}",
            f"Share of ball and strike calls that were right. {own_zone}",
        ),
        "slide_misses_by_tier": by_season_picture(
            tables,
            "misses_per_game",
            "{:.1f}",
            f"Missed ball and strike calls a game. {own_zone}",
        ),
    }
    for name, fig in figures.items():
        path = plot_style.save_figure(fig, name)
        print(f"saved {path.relative_to(PROJECT_DIR)}")
    return figures


def main() -> None:
    """Draw and save the table pictures."""
    tier_tables = umpire_tiers.build()
    figures = make_figures(tier_tables)
    if umpire_experience.CAREER_PATH.exists():
        groups = umpire_experience.build(tier_tables["umpire_tiers"])
        figures.update(make_group_figures(groups))
    for fig in figures.values():
        plt.close(fig)


if __name__ == "__main__":
    main()
