"""Charts in the style of Prof. Williams' 2019 study, for our seasons.

The 2019 study (BU Today, 8 April 2019) used the bad call ratio: wrong
ball and strike calls divided by all called pitches. It showed three
things with it:
1. the bad call ratio against years of MLB service, with a line
   through the umpires and a few of them named;
2. the bad call ratio against age and experience together (3-D);
3. the ten best and the ten worst umpires, with age and experience.

This script makes the same three for the newest season in our data, so
the 2019 pictures and the first season with the challenge system can
be set side by side. The bad call ratio here is the umpire's own calls,
before any challenge.

The levels cannot be compared with 2019: that study and ours grade
pitches by different rules. What can be compared is who does better.

Only umpires with 10 or more games behind the plate are shown. Ranges
are 95% and come from drawing the umpires again 2,000 times (seed
2026).

The ten best and ten worst are listed twice. Once ranked by bad call
ratio alone, as the 2019 study did. Once by the study's own rank, which
allows for the number of games an umpire worked; that is the list in
our notes of 18 December and the one for the slides.

Tables (reports/tables)
- bad_calls_by_umpire.csv: one row an umpire a season, with both ranks.
- bad_calls_top_and_bottom.csv: the ten best and ten worst of the
  newest season by bad call ratio, each with an average row.
- top_and_bottom_by_our_rank.csv: the same by the study's own rank.
- bad_calls_trend.csv: the line through the umpires, every season: how
  much the bad call ratio rises for ten more years of age or of MLB.

Figures (reports/figures)
- bad_calls_by_years_in_mlb.png, bad_calls_by_age.png
- bad_calls_age_and_years_3d.png
- slide_top_and_bottom_10.png (the study's own rank)
- slide_top_and_bottom_10_by_bad_calls.png (ranked as in 2019)

Run from the project folder:  python src/bad_call_charts.py
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure

import age_experience_summary
import plot_style
import slide_tables
import umpire_experience
import umpire_tiers

PROJECT_DIR = plot_style.PROJECT_DIR
TOP_COUNT = umpire_experience.TOP_COUNT
NAMED = 3
# A name this close to the left or right edge is written inwards.
EDGE_SHARE = 0.15
TEN_YEARS = 10
PERCENT = 100
DASH = "\u2013"
TOP = f"Top {TOP_COUNT}"
BOTTOM = f"Bottom {TOP_COUNT}"
AVERAGE = "Average"
# The two ways to rank: the column the umpires are put in order by.
BY_BAD_CALLS = "rank"
BY_OUR_RANK = "our_rank"
# What umpires are lined up by: the column, and the words for it.
DRIVERS = {
    "years_in_mlb": ("years_in_mlb", "Years in MLB"),
    "age": ("age_at_season_start", "Age"),
}
SLIDE_WIDTH = 12.5
RANK_COLUMNS = [
    ("Rank", 0.0, "left"),
    ("Umpire", 0.13, "left"),
    ("Age", 0.62, "right"),
    ("Years\nin MLB", 0.79, "right"),
    ("Bad call\nratio", 1.0, "right"),
]
KEEP = [
    "season",
    "official_id",
    "official_name",
    "age_at_season_start",
    "years_in_mlb",
    "plate_games",
    "called_pitches",
    "missed",
    "rank_in_season",
]
Y_LABEL = "Bad call ratio (wrong calls per 100 called pitches)"
SAME_FORM = {
    "years_in_mlb": "Same form as the experience chart in the 2019 study.",
    "age": "The same chart as for years in MLB, by age.",
}


def umpire_table(table: pd.DataFrame) -> pd.DataFrame:
    """Return the ranked umpires of every season with their ratio."""
    ranked = table.loc[table["qualifies"] & table["tier"].notna(), KEEP]
    names = {"missed": "bad_calls", "rank_in_season": "our_rank"}
    ranked = ranked.rename(columns=names)
    ranked["our_rank"] = ranked["our_rank"].astype(int)
    ratio = ranked["bad_calls"] / ranked["called_pitches"] * PERCENT
    ranked = ranked.assign(bad_call_ratio=ratio)
    ranked = ranked.sort_values(["season", "bad_call_ratio", "official_id"])
    ranked["rank"] = ranked.groupby("season").cumcount() + 1
    ranked["ranked_umpires"] = ranked.groupby("season")["rank"].transform(
        "size"
    )
    return ranked.reset_index(drop=True)


def average_row(part: pd.DataFrame, group: str) -> dict:
    """Return the average of a group of umpires as one more row."""
    ratio = part["bad_calls"].sum() / part["called_pitches"].sum() * PERCENT
    return {
        "season": part["season"].iloc[0],
        "group": group,
        "official_name": AVERAGE,
        "umpires": len(part),
        "age_at_season_start": part["age_at_season_start"].mean(),
        "ages_known": int(part["age_at_season_start"].notna().sum()),
        "years_in_mlb": part["years_in_mlb"].mean(),
        "called_pitches": part["called_pitches"].sum(),
        "bad_calls": part["bad_calls"].sum(),
        "bad_call_ratio": ratio,
    }


def top_and_bottom_table(
    umpires: pd.DataFrame, season: int, order: str = BY_BAD_CALLS
) -> pd.DataFrame:
    """Return the ten best and the ten worst, each with an average row.

    The average bad call ratio is all the bad calls of the ten divided
    by all their called pitches. Age and years are plain averages.
    """
    rows = umpires[umpires["season"] == season].sort_values(order)
    parts = []
    for group, part in (
        (TOP, rows.head(TOP_COUNT)),
        (BOTTOM, rows.tail(TOP_COUNT)),
    ):
        parts.append(part.assign(group=group))
        parts.append(pd.DataFrame([average_row(part, group)]))
    everyone = pd.DataFrame([average_row(rows, "All ranked umpires")])
    table = pd.concat([*parts, everyone], ignore_index=True)
    return table.assign(ranked_by=order)


def slope_range(
    x: np.ndarray, y: np.ndarray, rng: np.random.Generator
) -> tuple[float, float]:
    """Return a 95% range for the slope of the line through the umpires."""
    picks = rng.integers(
        0, len(x), size=(umpire_experience.BOOTSTRAP_REPS, len(x))
    )
    xs, ys = x[picks], y[picks]
    x_gap = xs - xs.mean(axis=1, keepdims=True)
    y_gap = ys - ys.mean(axis=1, keepdims=True)
    slopes = (x_gap * y_gap).sum(axis=1) / (x_gap**2).sum(axis=1)
    low, high = np.percentile(slopes, [2.5, 97.5])
    return float(low), float(high)


def trend_table(umpires: pd.DataFrame) -> pd.DataFrame:
    """Fit the line through the umpires, for every season and driver."""
    rng = np.random.default_rng(umpire_experience.BOOTSTRAP_SEED)
    out = []
    for season, rows in umpires.groupby("season"):
        for driver, (column, _) in DRIVERS.items():
            known = rows[rows[column].notna()]
            x = known[column].to_numpy(dtype=float)
            y = known["bad_call_ratio"].to_numpy(dtype=float)
            slope, start = np.polyfit(x, y, 1)
            low, high = slope_range(x, y, rng)
            out.append(
                {
                    "season": season,
                    "driver": driver,
                    "umpires": len(known),
                    "ratio_at_zero": start,
                    "rise_for_ten_years": slope * TEN_YEARS,
                    "low": low * TEN_YEARS,
                    "high": high * TEN_YEARS,
                    "correlation": float(np.corrcoef(x, y)[0, 1]),
                }
            )
    return pd.DataFrame(out)


def build(
    tier_tables: dict[str, pd.DataFrame] | None = None,
) -> dict[str, pd.DataFrame]:
    """Build every table, keyed by the name of the CSV it is saved as."""
    if tier_tables is None:
        tier_tables = umpire_tiers.build()
    table = age_experience_summary.measures_table(tier_tables)
    umpires = umpire_table(table)
    newest = int(umpires["season"].max())
    return {
        "bad_calls_by_umpire": umpires,
        "bad_calls_top_and_bottom": top_and_bottom_table(umpires, newest),
        "top_and_bottom_by_our_rank": top_and_bottom_table(
            umpires, newest, BY_OUR_RANK
        ),
        "bad_calls_trend": trend_table(umpires),
    }


def name_points(ax: plt.Axes, rows: pd.DataFrame, column: str) -> None:
    """Name the umpires with the fewest and the most bad calls.

    The fewest are named under their dot and the most above it. Each
    name runs away from the nearest other name, and away from the edge.
    """
    low, high = rows[column].min(), rows[column].max()
    for part, side in ((rows.head(NAMED), -1), (rows.tail(NAMED), 1)):
        ax.scatter(
            part[column],
            part["bad_call_ratio"],
            s=70,
            color=plot_style.SERIES[1],
            edgecolor=plot_style.SURFACE,
            linewidth=1.5,
            zorder=4,
        )
        places = part[column].to_numpy(dtype=float)
        for row in part.itertuples():
            here = float(getattr(row, column))
            others = places[places != here]
            to_left = bool(others.size) and (
                others[np.abs(others - here).argmin()] > here
            )
            share = (here - low) / (high - low)
            if share < EDGE_SHARE:
                to_left = False
            if share > 1 - EDGE_SHARE:
                to_left = True
            ax.annotate(
                row.official_name,
                (here, row.bad_call_ratio),
                xytext=(4 if to_left else -4, 8 * side),
                textcoords="offset points",
                ha="right" if to_left else "left",
                va="bottom" if side > 0 else "top",
                fontsize=9.5,
                color=plot_style.INK,
                zorder=5,
            )


def trend_title(trend: pd.Series, driver: str, season: int) -> str:
    """Return the finding only while the numbers back it."""
    words = "years in MLB" if driver == "years_in_mlb" else "years of age"
    if trend["low"] > 0:
        return (
            f"In {season}, ten more {words} went with "
            f"{trend['rise_for_ten_years']:.2f} more bad calls per 100 "
            "pitches"
        )
    return f"Bad call ratio by {DRIVERS[driver][1].lower()}, {season}"


def plot_trend(
    umpires: pd.DataFrame, trends: pd.DataFrame, driver: str
) -> Figure:
    """Draw every umpire's bad call ratio along one driver, with a line."""
    column, label = DRIVERS[driver]
    season = int(umpires["season"].max())
    rows = umpires[(umpires["season"] == season) & umpires[column].notna()]
    trend = trends[
        (trends["season"] == season) & (trends["driver"] == driver)
    ].iloc[0]
    fig, ax = plot_style.new_figure(width=9.4, height=5.6, top=0.8)
    fig.subplots_adjust(bottom=0.22, left=0.09)
    blue = plot_style.SERIES[0]
    ax.scatter(
        rows[column],
        rows["bad_call_ratio"],
        s=46,
        color=blue,
        alpha=0.75,
        edgecolor=plot_style.SURFACE,
        linewidth=1,
        zorder=3,
    )
    ends = np.array([rows[column].min(), rows[column].max()], dtype=float)
    slope = trend["rise_for_ten_years"] / TEN_YEARS
    ax.plot(
        ends,
        trend["ratio_at_zero"] + slope * ends,
        color=plot_style.INK,
        linewidth=1.6,
        zorder=2,
    )
    name_points(ax, rows, column)
    ax.margins(y=0.12)
    ax.set_xlabel(label, fontsize=10, color=plot_style.INK_SECONDARY)
    ax.set_ylabel(Y_LABEL, fontsize=10, color=plot_style.INK_SECONDARY)
    ax.yaxis.set_major_formatter(lambda value, _: f"{value:.1f}%")
    least = umpire_tiers.MIN_PLATE_GAMES
    missing = int((umpires["season"] == season).sum()) - len(rows)
    left_out = ""
    if missing:
        left_out = f" {missing} umpires with no birth date are left out."
    fig.text(
        0.02,
        0.03,
        f"Each dot is one plate umpire with {least} or more games behind "
        f"the plate in {season}, before any challenge.{left_out}\nBlack "
        "line: the straight line that fits the dots best. Named: the "
        f"{NAMED} with the fewest and the {NAMED} with the most bad calls.",
        fontsize=9,
        color=plot_style.INK_MUTED,
        ha="left",
        va="bottom",
    )
    plot_style.add_title(
        fig,
        trend_title(trend, driver, season),
        f"{len(rows)} umpires. Range of the rise: "
        f"{trend['low']:.2f} to {trend['high']:.2f}. {SAME_FORM[driver]}",
    )
    return fig


def plot_three_d(umpires: pd.DataFrame) -> Figure:
    """Draw the ratio against age and years in MLB together, in 3-D."""
    season = int(umpires["season"].max())
    rows = umpires[
        (umpires["season"] == season) & umpires["age_at_season_start"].notna()
    ]
    age = rows["age_at_season_start"].to_numpy(dtype=float)
    years = rows["years_in_mlb"].to_numpy(dtype=float)
    ratio = rows["bad_call_ratio"].to_numpy(dtype=float)
    plot_style.use_study_font()
    fig = plt.figure(figsize=(9.4, 6.6), facecolor=plot_style.SURFACE)
    with plt.rc_context({"grid.color": plot_style.GRID}):
        ax = fig.add_axes((0.0, 0.05, 1.0, 0.86), projection="3d")
    ax.set_facecolor(plot_style.SURFACE)
    floor = np.floor(ratio.min())
    for x, y, z in zip(age, years, ratio, strict=True):
        ax.plot([x, x], [y, y], [floor, z], color=plot_style.BASELINE, lw=0.8)
    ax.scatter(
        age,
        years,
        ratio,
        s=44,
        color=plot_style.SERIES[0],
        edgecolor=plot_style.SURFACE,
        linewidth=0.8,
        depthshade=False,
    )
    ax.set_zlim(floor, np.ceil(ratio.max()))
    ax.set_xlabel("Age", fontsize=10, color=plot_style.INK_SECONDARY)
    ax.set_ylabel("Years in MLB", fontsize=10, color=plot_style.INK_SECONDARY)
    ax.set_zlabel(
        "Bad call ratio (%)", fontsize=10, color=plot_style.INK_SECONDARY
    )
    ax.tick_params(colors=plot_style.INK_MUTED, labelsize=9)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.set_pane_color(plot_style.SURFACE)
        axis.line.set_color(plot_style.BASELINE)
    ax.view_init(elev=16, azim=-52)
    together = float(np.corrcoef(age, years)[0, 1])
    fig.text(
        0.02,
        0.02,
        f"Each dot is one plate umpire in {season}; the thin line under "
        "it shows where he stands on the floor (age and years in MLB).\n"
        f"Age and years in MLB move together (correlation {together:.2f}), "
        "so the dots run along one diagonal.",
        fontsize=9,
        color=plot_style.INK_MUTED,
        ha="left",
        va="bottom",
    )
    plot_style.add_title(
        fig,
        f"{season}: older and longer-serving umpires sit higher",
        f"Bad call ratio against age and years in MLB, {len(rows)} umpires. "
        "Same form as the 3-D chart in the 2019 study.",
    )
    return fig


def blank(value: float, pattern: str) -> str:
    """Write a number, or a dash when there is none."""
    return DASH if pd.isna(value) else pattern.format(value)


def rank_rows(part: pd.DataFrame, order: str) -> list:
    """Return the table rows of one group, its average row last.

    An average age is written only when every umpire's age is known:
    the ones without a birth date are mostly the newest, so an average
    of the rest would look too old. By our own rank the last column is
    the share of calls right, by bad calls it is the bad call ratio.
    """
    rows = []
    for row in part.itertuples():
        average = row.official_name == AVERAGE
        age = blank(row.age_at_season_start, "{:.1f}" if average else "{:.0f}")
        if average and row.ages_known < row.umpires:
            age = DASH
        years = (
            f"{row.years_in_mlb:.1f}" if average else f"{row.years_in_mlb:.0f}"
        )
        measure = f"{row.bad_call_ratio:.2f}%"
        if order == BY_OUR_RANK:
            measure = f"{PERCENT - row.bad_call_ratio:.1f}%"
        rows.append(
            [
                "" if average else f"{int(getattr(row, order))}",
                row.official_name,
                age,
                years,
                measure,
            ]
        )
    return rows


def picture_words(order: str, season: int) -> tuple[list, list, str]:
    """Return the columns, the two headings and the note of the picture."""
    if order == BY_OUR_RANK:
        columns = [*RANK_COLUMNS[:-1], ("Calls\nright", 1.0, "right")]
        headings = [
            f"The top {TOP_COUNT} umpires of {season}",
            f"The bottom {TOP_COUNT} umpires of {season}",
        ]
        note = (
            "Calls right = share of called pitches called right.\nOur rank "
            "allows for the number of games an umpire worked. Age on 1 "
            "January. A dash: no birth date on file; an average age needs "
            "all ten."
        )
        return columns, headings, note
    headings = [
        f"The {TOP_COUNT} with the fewest bad calls",
        f"The {TOP_COUNT} with the most bad calls",
    ]
    note = (
        "Bad call ratio = wrong calls per 100 called pitches.\nRank is by "
        "bad call ratio alone, as in the 2019 study. Age on 1 January. A "
        "dash: no birth date on file; an average age needs all ten."
    )
    return RANK_COLUMNS, headings, note


def top_and_bottom_picture(table: pd.DataFrame) -> Figure:
    """Draw the ten best and the ten worst side by side, for a slide."""
    season = int(table["season"].iloc[0])
    order = table["ranked_by"].iloc[0]
    columns, headings, note = picture_words(order, season)
    fig, axes = slide_tables.new_table(
        SLIDE_WIDTH, TOP_COUNT + 1, panels=2, heading=True
    )
    groups = zip((TOP, BOTTOM), headings, plot_style.SERIES[:2], strict=True)
    for ax, (group, heading, color) in zip(axes, groups, strict=True):
        part = table[table["group"] == group]
        slide_tables.draw_table(ax, columns, rank_rows(part, order))
        slide_tables.panel_heading(ax, heading, color)
    least = umpire_tiers.MIN_PLATE_GAMES
    ranked = int(table["ranked_umpires"].max())
    slide_tables.add_note(
        fig,
        f"{season} regular season, before any challenge. {ranked} plate "
        f"umpires with {least} or more games. {note}",
    )
    return fig


def make_figures(tables: dict[str, pd.DataFrame]) -> dict[str, Figure]:
    """Draw and save every chart, and return them by name."""
    umpires = tables["bad_calls_by_umpire"]
    trends = tables["bad_calls_trend"]
    figures = {
        "bad_calls_by_years_in_mlb": plot_trend(
            umpires, trends, "years_in_mlb"
        ),
        "bad_calls_by_age": plot_trend(umpires, trends, "age"),
        "bad_calls_age_and_years_3d": plot_three_d(umpires),
        "slide_top_and_bottom_10": top_and_bottom_picture(
            tables["top_and_bottom_by_our_rank"]
        ),
        "slide_top_and_bottom_10_by_bad_calls": top_and_bottom_picture(
            tables["bad_calls_top_and_bottom"]
        ),
    }
    for name, fig in figures.items():
        path = plot_style.save_figure(fig, name)
        print(f"saved {path.relative_to(PROJECT_DIR)}")
    return figures


def main() -> None:
    """Build the tables and charts, save them and print a summary."""
    tables = build()
    umpire_tiers.save(tables)
    for fig in make_figures(tables).values():
        plt.close(fig)
    for name in (
        "bad_calls_top_and_bottom",
        "top_and_bottom_by_our_rank",
        "bad_calls_trend",
    ):
        print()
        print(
            tables[name].to_string(index=False, float_format="{:.3f}".format)
        )


if __name__ == "__main__":
    main()
