"""When do umpires peak? Accuracy by age and by years in MLB.

Prof. Williams asked: with six seasons and 2.2 million pitches, at what
age and after how many years in MLB are umpires at their best?

Three looks at the umpire-seasons with 10 or more games behind the plate:

1. Umpires beside each other. Every umpire-season goes into windows five
   years wide (ages 30 to 34, then 31 to 35, and so on) and each window
   gets its average accuracy. The best window is the peak. The same is
   done for years in MLB.
2. The same umpire one season later: did he gain or lose?
3. The same umpires in every season: the umpires ranked in all the
   seasons, grouped by their age in the first one.

Looks 2 and 3 tell us whether umpires change as they get older, or
whether younger umpires are simply a more accurate group.

Accuracy is measured against the league: points above or below the
pooled accuracy of the ranked umpires of the same season. Each season
keeps its own strike zone; nothing is graded again to pool the seasons.

Ranges are 95%. They come from drawing the umpires again 2,000 times,
each with all his seasons (seed 2026), as in the other notebooks.

Tables (reports/tables)
- peak_windows.csv: one row a window, for age and for years in MLB.
- peak_summary.csv: the best window, and the windows clearly above and
  clearly below the league.
- peak_next_season.csv: the same umpire one season later, by stage.
- peak_same_umpires.csv: the umpires ranked in every season, by season.

Figures (reports/figures)
- peak_by_age.png, peak_by_years_in_mlb.png, slide_peak.png
- peak_next_season.png, peak_same_umpires.png

Run from the project folder:  python src/umpire_peak.py
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

import age_experience_summary
import plot_style
import umpire_experience
import umpire_tiers
from umpire_experience import label_groups, signed

PROJECT_DIR = plot_style.PROJECT_DIR
WINDOW_YEARS = 5
HALF_WINDOW = WINDOW_YEARS // 2
MIN_UMPIRES_IN_WINDOW = 8
ABOVE = "clearly above the league"
BELOW = "clearly below the league"
# What umpires are lined up by: the column, and the words for it.
DRIVERS = {
    "age": ("age_at_season_start", "Age"),
    "years_in_mlb": ("years_in_mlb", "Years in MLB"),
}
# An umpire's stage in the first of two seasons: each group and its
# last year. The final group has no last year.
STAGES = {
    "years_in_mlb": {
        "0 or 1": 1,
        "2 to 5": 5,
        "6 to 10": 10,
        "11 to 20": 20,
        "More than 20": None,
    },
    "age": umpire_experience.AGE_GROUPS,
}
PANEL_WORDS = {"age": "By age", "years_in_mlb": "By years in MLB"}
EVERYONE = "All umpires who stayed"
# Age in the first season, for the umpires ranked in every season.
PANEL_GROUPS = {"Under 40": 39, "40 to 49": 49, "50 and over": None}
NOTE_SIZE = 9
WINDOW_NOTE = (
    "Each point is the average of all umpire-seasons within two years "
    "of it, {first} to {last} together. Shaded: 95% range.\nZero is the "
    "league average of the same season. Plate umpires with 10 or more "
    "games behind the plate."
)


def ranked_rows(table: pd.DataFrame) -> pd.DataFrame:
    """Return the umpire-seasons that are ranked (10 or more games)."""
    return table[table["qualifies"] & table["tier"].notna()].copy()


def window_row(part: pd.DataFrame, rng: np.random.Generator) -> dict:
    """Return the size and the average accuracy of one window."""
    low, high = umpire_experience.mean_interval(part, rng)
    return {
        "umpire_seasons": len(part),
        "umpires": part["official_id"].nunique(),
        "called_pitches": int(part["called_pitches"].sum()),
        "mean_aal_pp": part["aal_pp"].mean(),
        "low": low,
        "high": high,
    }


def window_table(rows: pd.DataFrame, driver: str) -> pd.DataFrame:
    """Average the accuracy in every five-year window of one driver."""
    column = DRIVERS[driver][0]
    known = rows[rows[column].notna()]
    rng = np.random.default_rng(umpire_experience.BOOTSTRAP_SEED)
    first = int(known[column].min()) + HALF_WINDOW
    last = int(known[column].max()) - HALF_WINDOW
    out = []
    for centre in range(first, last + 1):
        start, end = centre - HALF_WINDOW, centre + HALF_WINDOW
        part = known[known[column].between(start, end)]
        if part.empty:
            continue
        window = {"driver": driver, "centre": centre, "from": start, "to": end}
        out.append({**window, **window_row(part, rng)})
    windows = pd.DataFrame(out)
    windows["enough_umpires"] = windows["umpires"] >= MIN_UMPIRES_IN_WINDOW
    windows["against_league"] = np.select(
        [windows["low"] > 0, windows["high"] < 0], [ABOVE, BELOW], default=""
    )
    return windows


def longest_run(windows: pd.DataFrame, label: str) -> tuple[float, float]:
    """Return the first and last centre of the longest unbroken run."""
    best = (float("nan"), float("nan"))
    longest = count = 0
    start = None
    for row in windows.itertuples():
        if row.against_league != label:
            count = 0
            continue
        if count == 0:
            start = row.centre
        count += 1
        if count > longest:
            longest = count
            best = (start, row.centre)
    return best


def shown_windows(windows: pd.DataFrame, driver: str) -> pd.DataFrame:
    """Return one driver's windows that have enough umpires."""
    return windows[(windows["driver"] == driver) & windows["enough_umpires"]]


def summary_table(windows: pd.DataFrame) -> pd.DataFrame:
    """Say where the peak is, and where umpires are above and below."""
    out = []
    for driver in DRIVERS:
        shown = shown_windows(windows, driver)
        best = shown.loc[shown["mean_aal_pp"].idxmax()]
        above = longest_run(shown, ABOVE)
        below = longest_run(shown, BELOW)
        out.append(
            {
                "driver": driver,
                "windows": len(shown),
                "best_from": best["from"],
                "best_to": best["to"],
                "best_mean_aal_pp": best["mean_aal_pp"],
                "best_low": best["low"],
                "best_high": best["high"],
                "best_umpires": best["umpires"],
                "best_umpire_seasons": best["umpire_seasons"],
                "above_from_centre": above[0],
                "above_to_centre": above[1],
                "below_from_centre": below[0],
                "below_to_centre": below[1],
            }
        )
    return pd.DataFrame(out)


def next_season_rows(rows: pd.DataFrame) -> pd.DataFrame:
    """Return every season that follows a ranked season of the same umpire.

    Each row is one pair of seasons. The change is set beside the
    average change of all the pairs of the same two seasons, so an
    umpire is also compared with the other umpires who stayed.
    """
    pairs = rows[rows["aal_change_pp"].notna()].copy()
    pairs["years_in_mlb_before"] = pairs["years_in_mlb"] - 1
    pairs["age_before"] = pairs["age_at_season_start"] - 1
    usual = pairs.groupby("season")["aal_change_pp"].transform("mean")
    pairs["change_against_stayers_pp"] = pairs["aal_change_pp"] - usual
    return pairs


def change_row(part: pd.DataFrame, rng: np.random.Generator) -> dict:
    """Return the average change of a group of season pairs."""
    out = {
        "pairs_of_seasons": len(part),
        "umpires": part["official_id"].nunique(),
        "mean_before_pp": part["aal_before_pp"].mean(),
    }
    for column, name in (
        ("aal_change_pp", "change"),
        ("change_against_stayers_pp", "change_against_stayers"),
    ):
        low, high = umpire_experience.mean_interval(
            part.assign(aal_pp=part[column]), rng
        )
        out[f"mean_{name}_pp"] = part[column].mean()
        out[f"{name}_low"] = low
        out[f"{name}_high"] = high
    return out


def next_season_table(rows: pd.DataFrame) -> pd.DataFrame:
    """Average the change one season later, by stage in the first."""
    pairs = next_season_rows(rows)
    rng = np.random.default_rng(umpire_experience.BOOTSTRAP_SEED)
    out = [{"by": "everyone", "stage": EVERYONE, **change_row(pairs, rng)}]
    for driver, groups in STAGES.items():
        stage = label_groups(pairs[f"{driver}_before"], groups)
        for name in groups:
            part = pairs[stage == name]
            out.append({"by": driver, "stage": name, **change_row(part, rng)})
    return pd.DataFrame(out)


def same_umpires_table(rows: pd.DataFrame) -> pd.DataFrame:
    """Follow the umpires ranked in every season, by age in the first."""
    seasons = sorted(rows["season"].unique())
    counts = rows.groupby("official_id")["season"].nunique()
    always = rows[
        rows["official_id"].isin(counts[counts == len(seasons)].index)
    ]
    first = always[always["season"] == seasons[0]].set_index("official_id")
    age = always["official_id"].map(first["age_at_season_start"])
    always = always.assign(age_group_at_start=label_groups(age, PANEL_GROUPS))
    always = always[always["age_group_at_start"].notna()]
    rng = np.random.default_rng(umpire_experience.BOOTSTRAP_SEED)
    out = []
    for group in PANEL_GROUPS:
        for season in seasons:
            part = always[
                (always["age_group_at_start"] == group)
                & (always["season"] == season)
            ]
            low, high = umpire_experience.mean_interval(part, rng)
            out.append(
                {
                    "age_group_at_start": group,
                    "season": season,
                    "umpires": part["official_id"].nunique(),
                    "mean_aal_pp": part["aal_pp"].mean(),
                    "low": low,
                    "high": high,
                }
            )
    return pd.DataFrame(out)


def build(
    tier_tables: dict[str, pd.DataFrame] | None = None,
) -> dict[str, pd.DataFrame]:
    """Build every table, keyed by the name of the CSV it is saved as."""
    if tier_tables is None:
        tier_tables = umpire_tiers.build()
    rows = ranked_rows(age_experience_summary.measures_table(tier_tables))
    windows = pd.concat(
        [window_table(rows, driver) for driver in DRIVERS], ignore_index=True
    )
    return {
        "peak_windows": windows,
        "peak_summary": summary_table(windows),
        "peak_next_season": next_season_table(rows),
        "peak_same_umpires": same_umpires_table(rows),
    }


def quiet(ax: Axes) -> None:
    """Give an axes the study's quiet look."""
    ax.set_facecolor(plot_style.SURFACE)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(plot_style.BASELINE)
    ax.grid(axis="y", color=plot_style.GRID, linewidth=1)
    ax.set_axisbelow(True)
    ax.tick_params(
        axis="both", length=0, colors=plot_style.INK_MUTED, labelsize=10
    )


def signed_ticks(ax: Axes) -> None:
    """Write the y ticks as gaps to the league, with their sign."""
    ax.yaxis.set_major_formatter(lambda value, _: signed(value))


def best_words(best: pd.Series, driver: str) -> str:
    """Say the best window in words."""
    if driver == "age":
        return f"ages {int(best['from'])} to {int(best['to'])}"
    if best["from"] == 0:
        return f"the first {int(best['to']) + 1} seasons in MLB"
    return f"years {int(best['from'])} to {int(best['to'])} in MLB"


def draw_windows(ax: Axes, windows: pd.DataFrame, driver: str) -> None:
    """Draw one driver's windows: the average, its range and the best."""
    shown = shown_windows(windows, driver)
    blue, orange = plot_style.SERIES[:2]
    centre = shown["centre"]
    ax.fill_between(
        centre, shown["low"], shown["high"], color=blue, alpha=0.16, lw=0
    )
    ax.axhline(0, color=plot_style.INK_SECONDARY, linewidth=1, zorder=2)
    ax.plot(centre, shown["mean_aal_pp"], color=blue, linewidth=2, zorder=3)
    best = shown.loc[shown["mean_aal_pp"].idxmax()]
    ax.scatter(
        [best["centre"]],
        [best["mean_aal_pp"]],
        s=80,
        color=orange,
        edgecolor=plot_style.SURFACE,
        linewidth=2,
        zorder=4,
    )
    words = best_words(best, driver)
    ax.annotate(
        f"Best: {words}\n{signed(best['mean_aal_pp'])} points",
        (best["centre"], best["mean_aal_pp"]),
        xytext=(14, 16),
        textcoords="offset points",
        ha="left",
        va="bottom",
        fontsize=10,
        color=plot_style.INK,
    )
    ax.annotate(
        "League average",
        (centre.max(), 0),
        xytext=(0, 5),
        textcoords="offset points",
        ha="right",
        va="bottom",
        fontsize=9,
        color=plot_style.INK_SECONDARY,
    )
    ax.set_xlim(centre.min() - 0.5, centre.max() + 0.5)
    ax.set_xlabel(
        f"{DRIVERS[driver][1]} (middle of a five-year window)",
        fontsize=10,
        color=plot_style.INK_SECONDARY,
    )
    signed_ticks(ax)


def peak_title(windows: pd.DataFrame, driver: str, short: bool = False) -> str:
    """Return the finding as a title, from the numbers themselves."""
    shown = shown_windows(windows, driver)
    best = shown.loc[shown["mean_aal_pp"].idxmax()]
    words = best_words(best, driver)
    link = "at" if driver == "age" else "in"
    if short:
        words = words.removesuffix(" in MLB")
        return f"{PANEL_WORDS[driver]}: best {link} {words}"
    return f"Umpires are most accurate {link} {words}"


def window_note(seasons: tuple[int, int]) -> str:
    """Return the note under a chart of windows."""
    first, last = seasons
    return WINDOW_NOTE.format(first=first, last=last)


def plot_peak(
    windows: pd.DataFrame, driver: str, seasons: tuple[int, int]
) -> Figure:
    """Draw the accuracy against the league along one driver."""
    fig, ax = plot_style.new_figure(width=9.4, height=5.3, top=0.8)
    fig.subplots_adjust(bottom=0.24, left=0.09)
    draw_windows(ax, windows, driver)
    ax.set_ylabel(
        "Points above or below the league",
        fontsize=10,
        color=plot_style.INK_SECONDARY,
    )
    fig.text(
        0.02,
        0.03,
        window_note(seasons),
        fontsize=NOTE_SIZE,
        color=plot_style.INK_MUTED,
        ha="left",
        va="bottom",
    )
    shown = shown_windows(windows, driver)
    below = longest_run(shown, BELOW)[0]
    second = "Accuracy against the league, in points."
    if not np.isnan(below):
        what = "age" if driver == "age" else "year"
        second = (
            "Accuracy against the league, in points. Clearly below the "
            f"league from about {what} {int(below)}."
        )
    plot_style.add_title(fig, peak_title(windows, driver), second)
    return fig


def slide_picture(windows: pd.DataFrame, seasons: tuple[int, int]) -> Figure:
    """Draw age and years in MLB side by side, for one slide."""
    plot_style.use_study_font()
    fig, axes = plt.subplots(
        1, 2, figsize=(12.5, 5.3), facecolor=plot_style.SURFACE, sharey=True
    )
    fig.subplots_adjust(
        left=0.06, right=0.98, top=0.88, bottom=0.25, wspace=0.07
    )
    for ax, driver in zip(axes, DRIVERS, strict=True):
        quiet(ax)
        draw_windows(ax, windows, driver)
        ax.set_title(
            peak_title(windows, driver, short=True),
            loc="left",
            fontsize=12.5,
            fontweight="bold",
            color=plot_style.INK,
            pad=14,
        )
    axes[0].set_ylabel(
        "Points above or below the league",
        fontsize=10,
        color=plot_style.INK_SECONDARY,
    )
    fig.text(
        0.02,
        0.03,
        window_note(seasons),
        fontsize=NOTE_SIZE,
        color=plot_style.INK_MUTED,
        ha="left",
        va="bottom",
    )
    return fig


def next_season_title(by_stage: pd.DataFrame) -> str:
    """Return the finding only while the numbers back it."""
    first, later = by_stage.iloc[0], by_stage.iloc[1:]
    gains = first["change_against_stayers_low"] > 0
    if gains and (later["mean_change_pp"] <= 0).all():
        return (
            "Only new umpires gain on the league from one season to the next"
        )
    return "The same umpire one season later, by years in MLB"


def plot_next_season(change: pd.DataFrame) -> Figure:
    """Draw the change one season later, by years in MLB."""
    by_stage = change[change["by"] == "years_in_mlb"].reset_index(drop=True)
    everyone = change.loc[change["by"] == "everyone"].iloc[0]
    fig, ax = plot_style.new_figure(width=9.4, height=5.3, top=0.78)
    fig.subplots_adjust(bottom=0.25, left=0.09)
    blue = plot_style.SERIES[0]
    places = np.arange(len(by_stage))
    mean = by_stage["mean_change_pp"].to_numpy()
    ax.vlines(
        places,
        by_stage["change_low"],
        by_stage["change_high"],
        color=blue,
        linewidth=2,
        alpha=0.45,
        zorder=2,
    )
    ax.scatter(
        places,
        mean,
        s=90,
        color=blue,
        edgecolor=plot_style.SURFACE,
        linewidth=2,
        zorder=3,
    )
    for place, value in zip(places, mean, strict=True):
        ax.annotate(
            signed(value),
            (place, value),
            xytext=(12, 0),
            textcoords="offset points",
            ha="left",
            va="center",
            fontsize=10.5,
            color=plot_style.INK,
            bbox={"facecolor": plot_style.SURFACE, "edgecolor": "none"},
            zorder=4,
        )
    ax.axhline(0, color=plot_style.INK_SECONDARY, linewidth=1, zorder=1)
    usual = everyone["mean_change_pp"]
    ax.axhline(
        usual, color=plot_style.INK_MUTED, linewidth=1, linestyle=(0, (4, 3))
    )
    ax.annotate(
        f"{EVERYONE}: {signed(usual)}",
        (-0.5, usual),
        xytext=(4, -5),
        textcoords="offset points",
        ha="left",
        va="top",
        fontsize=9,
        color=plot_style.INK_SECONDARY,
    )
    ax.set_xlim(-0.5, len(by_stage) - 0.5)
    labels = [
        f"{row.stage}\n{row.umpires} umpires" for row in by_stage.itertuples()
    ]
    ax.set_xticks(places, labels)
    ax.tick_params(axis="x", labelsize=10, colors=plot_style.INK)
    ax.set_xlabel(
        "Years in MLB in the first of the two seasons",
        fontsize=10,
        color=plot_style.INK_SECONDARY,
    )
    ax.set_ylabel(
        "Change against the league, in points",
        fontsize=10,
        color=plot_style.INK_SECONDARY,
    )
    signed_ticks(ax)
    fig.text(
        0.02,
        0.03,
        "Each dot: the average change in accuracy against the league from "
        "one season to the next, for the same umpire. Line: 95% range.\n"
        "Dashed: all umpires who stayed. They lose a little every season "
        "because the league average keeps rising.",
        fontsize=NOTE_SIZE,
        color=plot_style.INK_MUTED,
        ha="left",
        va="bottom",
    )
    pairs = int(everyone["pairs_of_seasons"])
    plot_style.add_title(
        fig,
        next_season_title(by_stage),
        f"{pairs} pairs of seasons in a row by the same umpire, with 10 or "
        "more plate games in both.",
    )
    return fig


def same_umpires_title(panel: pd.DataFrame) -> str:
    """Return the finding only while the numbers back it."""
    wide = panel.pivot(
        index="age_group_at_start", columns="season", values="mean_aal_pp"
    )
    names = list(PANEL_GROUPS)
    gap = wide.loc[names[0]] - wide.loc[names[-1]]
    if gap.iloc[-1] <= gap.iloc[0]:
        return (
            "Followed season by season, older umpires do not fall "
            "further behind"
        )
    return "The same umpires, season by season"


def plot_same_umpires(panel: pd.DataFrame) -> Figure:
    """Draw the umpires ranked in every season, by age in the first."""
    seasons = sorted(panel["season"].unique())
    fig, ax = plot_style.new_figure(width=9.4, height=5.3, top=0.72)
    fig.subplots_adjust(bottom=0.2, left=0.09, right=0.93)
    handles = []
    for color, group in zip(plot_style.SERIES, PANEL_GROUPS, strict=True):
        part = panel[panel["age_group_at_start"] == group]
        ax.plot(
            part["season"],
            part["mean_aal_pp"],
            color=color,
            linewidth=2,
            marker="o",
            markersize=8,
            markeredgecolor=plot_style.SURFACE,
            markeredgewidth=2,
            zorder=3,
        )
        for place in (0, -1):
            ax.annotate(
                signed(part["mean_aal_pp"].iloc[place]),
                (part["season"].iloc[place], part["mean_aal_pp"].iloc[place]),
                xytext=(-10 if place == 0 else 10, 0),
                textcoords="offset points",
                ha="right" if place == 0 else "left",
                va="center",
                fontsize=10,
                color=plot_style.INK,
            )
        umpires = int(part["umpires"].iloc[0])
        label = f"{group} in {seasons[0]} ({umpires} umpires)"
        handles.append(Line2D([], [], color=color, linewidth=2, label=label))
    ax.axhline(0, color=plot_style.INK_SECONDARY, linewidth=1, zorder=2)
    ax.set_xlim(seasons[0] - 0.6, seasons[-1] + 0.6)
    ax.set_xticks(seasons, [f"{season}" for season in seasons])
    ax.tick_params(axis="x", labelsize=11, colors=plot_style.INK)
    ax.set_ylabel(
        "Points above or below the league",
        fontsize=10,
        color=plot_style.INK_SECONDARY,
    )
    signed_ticks(ax)
    ax.legend(
        handles=handles,
        loc="lower left",
        bbox_to_anchor=(0.012, 0.74),
        bbox_transform=fig.transFigure,
        ncols=3,
        frameon=False,
        fontsize=9.5,
        labelcolor=plot_style.INK_SECONDARY,
    )
    total = int(panel.groupby("age_group_at_start")["umpires"].first().sum())
    fig.text(
        0.02,
        0.03,
        "Average accuracy against the league. Zero is the league average "
        "of that season.\nAll three lines drift down because the league "
        "average rises: the umpires who left were below it, the new ones "
        "are above it.",
        fontsize=NOTE_SIZE,
        color=plot_style.INK_MUTED,
        ha="left",
        va="bottom",
    )
    plot_style.add_title(
        fig,
        same_umpires_title(panel),
        f"The same {total} umpires in every season, {seasons[0]} to "
        f"{seasons[-1]}, grouped by their age in {seasons[0]}.",
    )
    return fig


def make_figures(tables: dict[str, pd.DataFrame]) -> dict[str, Figure]:
    """Draw and save every chart, and return them by name."""
    windows = tables["peak_windows"]
    panel = tables["peak_same_umpires"]
    seasons = (int(panel["season"].min()), int(panel["season"].max()))
    figures = {
        "peak_by_age": plot_peak(windows, "age", seasons),
        "peak_by_years_in_mlb": plot_peak(windows, "years_in_mlb", seasons),
        "slide_peak": slide_picture(windows, seasons),
        "peak_next_season": plot_next_season(tables["peak_next_season"]),
        "peak_same_umpires": plot_same_umpires(panel),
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
    for name in ("peak_summary", "peak_next_season", "peak_same_umpires"):
        print()
        print(
            tables[name].to_string(index=False, float_format="{:.3f}".format)
        )


if __name__ == "__main__":
    main()
