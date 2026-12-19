"""Every measure of the study, set beside age and experience.

One question: do older and more experienced umpires do worse on every
measure we have, or only on accuracy? This script puts all the measures
in one table and cuts it by age, by years in MLB and by years behind the
plate.

Each season is graded on its own strike zone. An umpire is always
compared with the umpires of the same season. Only umpires with 10 or
more plate games in a season are used. Age comes from birth dates, so
umpires with no birth date are left out of the age tables.

Tables (reports/tables)
- umpire_all_measures.csv: one row per umpire per season: age, years in
  MLB, years behind the plate, and every measure.
- all_measures_by_age.csv, all_measures_by_experience.csv,
  all_measures_by_plate_years.csv: every measure for each group, for
  each season and for the old-zone seasons together.
- all_measures_by_age_detail.csv: the same for five-year age bands.
- all_measures_correlations.csv: how each measure moves with age, years
  in MLB and years behind the plate, with a 95% range.
- age_or_experience.csv: age and experience against each other: how
  closely they move together, and each one's link with accuracy when
  the other is held fixed.
- age_by_experience_cells.csv: accuracy for younger and older umpires,
  split again by newer and veteran.
- first_challenge_season_by_group.csv: the same umpires the season
  before challenges and the first season with them, by group.

Figures (reports/figures)
- all_measures_by_age.png, all_measures_by_experience.png
- all_measures_correlations.png
- slide_all_measures_by_age.png, slide_all_measures_by_experience.png

Run from the project folder:  python src/age_experience_summary.py
"""

import math

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

import abs_challenges
import miss_distance
import plot_style
import slide_tables
import umpire_experience
import umpire_tiers
from umpire_experience import BOOTSTRAP_REPS, BOOTSTRAP_SEED, GROUP_ORDER
from umpire_tiers import NEW_ZONE_FIRST_SEASON, UMPIRE_SEASON

PROJECT_DIR = plot_style.PROJECT_DIR
TOP_QUARTER = (1, 2)
BOTTOM_QUARTER = (4, 5)
MIN_UMPIRES = umpire_experience.MIN_UMPIRES_FOR_RANGE
MIN_ROWS_FOR_CORRELATION = 20
# The three ways to say how senior an umpire is, and the groups of each.
DRIVERS = {
    "age_at_season_start": "age",
    "years_in_mlb": "years in MLB",
    "years_behind_plate": "years behind the plate",
}
SPLITS = {
    "age_group": "all_measures_by_age",
    "age_band": "all_measures_by_age_detail",
    "experience_group": "all_measures_by_experience",
    "plate_group": "all_measures_by_plate_years",
}
SPLIT_NAMES = {
    "age_group": "Age",
    "age_band": "Age, five-year bands",
    "experience_group": "Years in MLB",
    "plate_group": "Years behind the plate",
}
SPLIT_WORDS = {
    "age_group": "age",
    "age_band": "age",
    "experience_group": "years in MLB",
    "plate_group": "years behind the plate",
}
# The detailed age groups: each band and its last year of age.
AGE_BANDS = {
    "Under 35": 34,
    "35 to 39": 39,
    "40 to 44": 44,
    "45 to 49": 49,
    "50 to 54": 54,
    "55 to 59": 59,
    "60 and over": None,
}
ORDER = {**GROUP_ORDER, "age_band": list(AGE_BANDS)}
MISS_COLUMNS = [
    "big_misses_per_game",
    "median_miss_in",
    "share_under_1_in",
    "false_strikes_per_game",
    "false_balls_per_game",
]
CHALLENGE_COLUMNS = [
    "challenges",
    "overturned",
    "overturn_rate",
    "challenges_per_game",
    "overturns_per_game",
]
# Every measure, with the plain name used in tables and charts.
MEASURES = {
    "aal_pp": "Calls right, against the league (points)",
    "misses_per_game": "Missed calls a game",
    "big_misses_per_game": "Big misses a game (2+ inches)",
    "median_miss_in": "Typical miss (inches)",
    "false_strikes_per_game": "Balls called strikes a game",
    "false_balls_per_game": "Strikes called balls a game",
    "game_sd_pp": "Swing from game to game (points)",
    "tier": "Tier number (1 = top, 5 = lowest)",
    "challenges_per_game": "Calls challenged a game",
    "overturns_per_game": "Calls overturned a game",
    "overturn_rate": "Share of challenges overturned",
    "accuracy_change_pp": "Change from the season before (points)",
}
# Per-game counts that are added up over a group before dividing.
POOLED = [
    "big_misses_per_game",
    "false_strikes_per_game",
    "false_balls_per_game",
]
YOUNGER = "Under 45"
OLDER = "45 and over"
NEWER = "10 years or fewer in MLB"
VETERAN = "More than 10 years in MLB"
AGE_CUT = 45
YEARS_CUT = 10
# The small charts: the measure, its heading, what the number is and how
# it is written.
PANELS = {
    "mean_aal_pp": (
        "Calls right, against the league",
        "Points above or below the league. Higher is better.",
        "{:+.2f}",
    ),
    "misses_per_game": (
        "Missed calls a game",
        "All wrong calls. Lower is better.",
        "{:.1f}",
    ),
    "big_misses_per_game": (
        "Big misses a game",
        "Wrong by 2 inches or more. Lower is better.",
        "{:.2f}",
    ),
    "false_strikes_per_game": (
        "Balls called strikes a game",
        "Off the zone, called a strike. Lower is better.",
        "{:.1f}",
    ),
    "overturns_per_game": (
        "Calls overturned a game",
        "Reversed by a challenge. Lower is better.",
        "{:.2f}",
    ),
    "share_bottom_quarter": (
        "Umpires in the bottom quarter",
        "Share in Tiers 4 and 5. Lower is better.",
        "{:.0%}",
    ),
}
# The one small chart where a higher number is the better one.
HIGHER_IS_BETTER = ("mean_aal_pp",)
PANEL_COLUMNS = 3
# The measures the title of the correlation chart speaks about.
HEADLINE_LINKS = ("misses_per_game", "overturns_per_game")
FOREST = [
    "aal_pp",
    "misses_per_game",
    "big_misses_per_game",
    "false_strikes_per_game",
    "false_balls_per_game",
    "game_sd_pp",
    "challenges_per_game",
    "overturns_per_game",
    "overturn_rate",
]
SLIDE_WIDTH = 12.5


def measures_table(tier_tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return one row per umpire per season with every measure."""
    tiers = tier_tables["umpire_tiers"]
    rows = umpire_experience.build(tiers)["umpire_experience"]
    spread = tiers[[*UMPIRE_SEASON, "game_sd_pp", "worst_game"]]
    misses = miss_distance.build(tiers)["miss_distance_by_umpire"]
    challenges = abs_challenges.umpire_table(tiers)
    table = (
        rows.merge(spread, on=UMPIRE_SEASON, how="left")
        .merge(misses[[*UMPIRE_SEASON, *MISS_COLUMNS]], how="left")
        .merge(challenges[[*UMPIRE_SEASON, *CHALLENGE_COLUMNS]], how="left")
    )
    table["age_band"] = umpire_experience.label_groups(
        table["age_at_season_start"], AGE_BANDS
    )
    ranked = table["qualifies"] & table["tier"].notna()
    in_top = table["tier"].isin(TOP_QUARTER).astype(float)
    in_bottom = table["tier"].isin(BOTTOM_QUARTER).astype(float)
    table["top_quarter"] = in_top.where(ranked)
    table["bottom_quarter"] = in_bottom.where(ranked)
    before = table.loc[ranked, [*UMPIRE_SEASON, "accuracy", "aal_pp"]]
    before = before.assign(season=before["season"] + 1).rename(
        columns={"accuracy": "accuracy_before", "aal_pp": "aal_before_pp"}
    )
    table = table.merge(before, on=UMPIRE_SEASON, how="left")
    # A change needs a ranked season on both sides: an umpire with only a
    # few games this season has no change to speak of.
    ranked = table["qualifies"] & table["tier"].notna()
    gain = (table["accuracy"] - table["accuracy_before"]) * 100
    table["accuracy_change_pp"] = gain.where(ranked)
    table["aal_change_pp"] = (table["aal_pp"] - table["aal_before_pp"]).where(
        ranked
    )
    return table


def group_row(group: pd.DataFrame, rng: np.random.Generator) -> dict:
    """Return every measure for one group of umpire-seasons.

    Counts are added up over the group before dividing, so an umpire
    with more games counts for more. The tier shares, the swing and the
    typical miss are plain averages over umpires.
    """
    games = group["plate_games"]
    low, high = umpire_experience.mean_interval(group, rng)
    row = {
        "umpire_seasons": len(group),
        "umpires": group["official_id"].nunique(),
        "plate_games": int(games.sum()),
        "accuracy": group["correct"].sum() / group["called_pitches"].sum(),
        "mean_aal_pp": group["aal_pp"].mean(),
        "mean_aal_low_pp": low,
        "mean_aal_high_pp": high,
        "misses_per_game": group["missed"].sum() / games.sum(),
    }
    for column in POOLED:
        row[column] = (group[column] * games).sum() / games.sum()
    row["median_miss_in"] = group["median_miss_in"].mean()
    row["game_sd_pp"] = group["game_sd_pp"].mean()
    row["share_top_quarter"] = group["top_quarter"].mean()
    row["share_bottom_quarter"] = group["bottom_quarter"].mean()
    challenged = group[group["challenges"].notna()]
    if len(challenged):
        played = challenged["plate_games"].sum()
        asked = challenged["challenges"].sum()
        lost = challenged["overturned"].sum()
        row["challenges"] = int(asked)
        row["overturned"] = int(lost)
        row["challenges_per_game"] = asked / played
        row["overturns_per_game"] = lost / played
        row["overturn_rate"] = lost / asked
        # What is left once the overturned calls are put right.
        row["misses_after_challenges_per_game"] = (
            challenged["missed"].sum() - lost
        ) / played
    row["change_from_season_before_pp"] = group["accuracy_change_pp"].mean()
    row["change_beyond_league_pp"] = group["aal_change_pp"].mean()
    return row


def group_table(table: pd.DataFrame, column: str) -> pd.DataFrame:
    """Return every measure for each group of one split.

    One row per group for every season, and for the old-zone seasons
    added together.
    """
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    stacked = umpire_experience.with_periods(table, column)
    rows = [
        {"period": period, column: label, **group_row(group, rng)}
        for (period, label), group in stacked.groupby(
            ["period", column], sort=True, observed=True
        )
    ]
    return pd.DataFrame(rows)


def within_season(rows: pd.DataFrame, column: str) -> pd.Series:
    """Return a column as the gap to the average of the same season."""
    values = rows[column].astype(float)
    return values - values.groupby(rows["season"]).transform("mean")


def correlation_table(table: pd.DataFrame) -> pd.DataFrame:
    """Return how each measure moves with age and with experience.

    Both numbers are taken against the average of the same season, so
    seasons can be added together. The 95% range resamples whole
    umpires. A correlation of +1 means the measure always rises with
    age; 0 means no link.
    """
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    out = []
    for driver, driver_name in DRIVERS.items():
        stacked = umpire_experience.with_periods(table, driver)
        for period, part in stacked.groupby("period", observed=True):
            for measure, name in MEASURES.items():
                rows = part[part[measure].notna()]
                if len(rows) < MIN_ROWS_FOR_CORRELATION:
                    continue
                pair = rows.assign(
                    aal_pp=within_season(rows, measure),
                    **{driver: within_season(rows, driver)},
                )
                low, high = umpire_experience.correlation_interval(
                    pair, driver, rng
                )
                out.append(
                    {
                        "period": period,
                        "with": driver_name,
                        "measure": measure,
                        "meaning": name,
                        "umpire_seasons": len(rows),
                        "umpires": rows["official_id"].nunique(),
                        "correlation": pair[driver].corr(pair["aal_pp"]),
                        "low": low,
                        "high": high,
                    }
                )
    return pd.DataFrame(out)


def held_fixed(both: float, first: float, second: float) -> float:
    """Return a correlation with a third number held fixed.

    both is the correlation of the two numbers of interest; first and
    second are each one's correlation with the number held fixed.
    """
    return (both - first * second) / math.sqrt(
        (1 - first**2) * (1 - second**2)
    )


def three_links(values: np.ndarray) -> list[float]:
    """Return the links between age, years in MLB and accuracy."""
    links = np.corrcoef(values, rowvar=False)
    age_years, age_skill, years_skill = links[0, 1], links[0, 2], links[1, 2]
    return [
        age_years,
        age_skill,
        years_skill,
        held_fixed(age_skill, age_years, years_skill),
        held_fixed(years_skill, age_years, age_skill),
    ]


def age_or_experience(table: pd.DataFrame) -> pd.DataFrame:
    """Compare age and years in MLB as the thing that goes with accuracy.

    Age and years in MLB rise together, so each one's link with accuracy
    is also worked out with the other held fixed. Ranges resample whole
    umpires.
    """
    names = [
        "age with years in MLB",
        "accuracy with age",
        "accuracy with years in MLB",
        "accuracy with age, years in MLB held fixed",
        "accuracy with years in MLB, age held fixed",
    ]
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    columns = ["age_at_season_start", "years_in_mlb", "aal_pp"]
    known = table.dropna(subset=columns)
    stacked = umpire_experience.with_periods(known, "age_at_season_start")
    out = []
    for period, part in stacked.groupby("period", observed=True):
        values = np.column_stack(
            [within_season(part, column) for column in columns]
        )
        umpires = part["official_id"].to_numpy()
        places = [np.flatnonzero(umpires == one) for one in np.unique(umpires)]
        draws = []
        for _ in range(BOOTSTRAP_REPS):
            picks = rng.integers(0, len(places), size=len(places))
            chosen = np.concatenate([places[pick] for pick in picks])
            draws.append(three_links(values[chosen]))
        lows, highs = np.percentile(np.array(draws), [2.5, 97.5], axis=0)
        for name, value, low, high in zip(
            names, three_links(values), lows, highs, strict=True
        ):
            out.append(
                {
                    "period": period,
                    "link": name,
                    "umpire_seasons": len(part),
                    "umpires": len(places),
                    "correlation": value,
                    "low": low,
                    "high": high,
                }
            )
    return pd.DataFrame(out)


def cell_table(table: pd.DataFrame) -> pd.DataFrame:
    """Return accuracy for younger and older, newer and veteran umpires.

    The two mixed cells (older but new, younger but veteran) are the
    ones that could tell age from experience. They hold few umpires.
    """
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    stacked = umpire_experience.with_periods(table, "age_at_season_start")
    older = stacked["age_at_season_start"] >= AGE_CUT
    veteran = stacked["years_in_mlb"] > YEARS_CUT
    stacked = stacked.assign(
        age_side=np.where(older, OLDER, YOUNGER),
        years_side=np.where(veteran, VETERAN, NEWER),
    )
    out = []
    for keys, group in stacked.groupby(
        ["period", "age_side", "years_side"], observed=True
    ):
        low, high = umpire_experience.mean_interval(group, rng)
        games = group["plate_games"].sum()
        out.append(
            {
                "period": keys[0],
                "age": keys[1],
                "experience": keys[2],
                "umpire_seasons": len(group),
                "umpires": group["official_id"].nunique(),
                "mean_aal_pp": group["aal_pp"].mean(),
                "mean_aal_low_pp": low,
                "mean_aal_high_pp": high,
                "misses_per_game": group["missed"].sum() / games,
            }
        )
    return pd.DataFrame(out)


def first_challenge_season(table: pd.DataFrame) -> pd.DataFrame:
    """Follow the same umpires into the first season with challenges.

    Only umpires with 10 or more plate games in both seasons. The range
    of the change resamples the umpires of the group.
    """
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    pool = table[
        (table["season"] == NEW_ZONE_FIRST_SEASON)
        & table["accuracy_change_pp"].notna()
    ]
    out = []
    for column, split_name in SPLIT_NAMES.items():
        for label in ORDER[column]:
            group = pool[pool[column] == label]
            if group.empty:
                continue
            change = group["accuracy_change_pp"].to_numpy()
            low = high = float("nan")
            if len(change) >= MIN_UMPIRES:
                picks = rng.integers(
                    0, len(change), size=(BOOTSTRAP_REPS, len(change))
                )
                low, high = np.percentile(
                    change[picks].mean(axis=1), [2.5, 97.5]
                )
            out.append(
                {
                    "split": split_name,
                    "group": label,
                    "umpires": len(group),
                    "accuracy_before": group["accuracy_before"].mean(),
                    "accuracy_after": group["accuracy"].mean(),
                    "change_pp": change.mean(),
                    "change_low_pp": low,
                    "change_high_pp": high,
                    "aal_before_pp": group["aal_before_pp"].mean(),
                    "aal_after_pp": group["aal_pp"].mean(),
                    "change_beyond_league_pp": group["aal_change_pp"].mean(),
                }
            )
    return pd.DataFrame(out)


def newest(by_group: pd.DataFrame, column: str) -> pd.DataFrame:
    """Return the groups of the newest season that hold enough umpires."""
    by_group = by_group.astype({"period": str, column: str})
    season = umpire_experience.periods_to_draw(by_group)[-1]
    rows = by_group[
        (by_group["period"] == season) & (by_group["umpires"] >= MIN_UMPIRES)
    ].set_index(column)
    order = [label for label in ORDER[column] if label in rows.index]
    return rows.loc[order]


def left_out_note(by_group: pd.DataFrame, column: str) -> str:
    """Say which groups of the newest season are too small to show."""
    by_group = by_group.astype({"period": str, column: str})
    season = umpire_experience.periods_to_draw(by_group)[-1]
    small = by_group[
        (by_group["period"] == season) & (by_group["umpires"] < MIN_UMPIRES)
    ]
    if small.empty:
        return ""
    names = ", ".join(
        f"{label} ({int(count)} umpires)"
        for label, count in zip(small[column], small["umpires"], strict=True)
    )
    return f" Not shown: {names}."


def two_lines(label: str) -> str:
    """Break the name of a group over two lines so the names fit."""
    for words in (" than ", " and "):
        if words in label:
            return label.replace(words, f"{words.rstrip()}\n")
    return label.replace(" years", "\nyears")


def last_is_worst(rows: pd.DataFrame) -> bool:
    """Say whether the last group is the worst on all six small charts."""
    for measure in PANELS:
        values = rows[measure].astype(float)
        if measure in HIGHER_IS_BETTER:
            worst = values.idxmin()
        else:
            worst = values.idxmax()
        if worst != rows.index[-1]:
            return False
    return True


def plot_gradient(by_group: pd.DataFrame, column: str, finding: str) -> Figure:
    """Draw six measures across the groups of one split, newest season.

    The finding is used as the title only while the numbers back it:
    the last group has to be the worst on all six measures.
    """
    rows = newest(by_group, column)
    season = int(rows["period"].iloc[0])
    title = f"Six measures by {SPLIT_WORDS[column]}"
    if last_is_worst(rows):
        title = finding
    labels = [two_lines(label) for label in rows.index]
    plot_style.use_study_font()
    fig, axes = plt.subplots(
        2, PANEL_COLUMNS, figsize=(10.5, 6.8), facecolor=plot_style.SURFACE
    )
    fig.subplots_adjust(
        left=0.04, right=0.97, top=0.73, bottom=0.09, hspace=0.95, wspace=0.22
    )
    places = list(range(len(rows)))
    for ax, (measure, (heading, hint, pattern)) in zip(
        axes.flat, PANELS.items(), strict=True
    ):
        values = rows[measure].astype(float).to_numpy()
        ax.set_facecolor(plot_style.SURFACE)
        ax.plot(
            places,
            values,
            color=plot_style.SERIES[0],
            linewidth=2,
            marker="o",
            markersize=8,
            markeredgecolor=plot_style.SURFACE,
            markeredgewidth=2,
            zorder=3,
        )
        for place, value in zip(places, values, strict=True):
            ax.annotate(
                pattern.format(value),
                (place, value),
                xytext=(0, 9),
                textcoords="offset points",
                ha="center",
                fontsize=10,
                color=plot_style.INK,
            )
        ax.set_title(
            heading,
            loc="left",
            fontsize=10.5,
            fontweight="bold",
            color=plot_style.INK,
            pad=28,
        )
        ax.text(
            0,
            1.07,
            hint,
            transform=ax.transAxes,
            fontsize=8.5,
            color=plot_style.INK_MUTED,
            ha="left",
            va="bottom",
        )
        ax.set_xlim(-0.5, len(rows) - 0.5)
        ax.margins(y=0.3)
        ax.set_xticks(places, labels)
        ax.set_yticks([])
        ax.tick_params(
            axis="x", length=0, colors=plot_style.INK_MUTED, labelsize=9
        )
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(plot_style.BASELINE)
    sizes = ", ".join(f"{int(count)}" for count in rows["umpires"])
    second = (
        f"Umpires in the groups, left to right: {sizes}. Each chart has "
        f"its own scale.{left_out_note(by_group, column)}"
    )
    plot_style.add_title(
        fig,
        title,
        f"Six measures by {SPLIT_WORDS[column]}, {season}. Each dot "
        "is one group of plate umpires with 10 or more games behind the "
        f"plate.\n{second}",
    )
    return fig


def plot_correlations(correlations: pd.DataFrame, finding: str) -> Figure:
    """Draw how each measure moves with age and with years in MLB.

    A measure whose range crosses zero for both age and years in MLB is
    marked as no clear link. The finding is used as the title only while
    missed calls and overturned calls clearly rise with both.
    """
    correlations = correlations.astype({"period": str})
    season = max(p for p in correlations["period"].unique() if p.isdigit())
    rows = correlations[correlations["period"] == season]
    drawn = {
        "age": "Age ({} umpires with a birth date)",
        "years in MLB": "Years in MLB ({} umpires)",
    }
    fig, ax = plot_style.new_figure(width=9.0, height=5.6, top=0.74)
    fig.subplots_adjust(left=0.36, right=0.96, bottom=0.11)
    handles = []
    unclear = set(FOREST)
    rising = True
    for index, (driver, pattern) in enumerate(drawn.items()):
        part = rows[rows["with"] == driver].set_index("measure").loc[FOREST]
        name = pattern.format(int(part.loc["aal_pp", "umpires"]))
        crosses_zero = (part["low"] <= 0) & (part["high"] >= 0)
        unclear &= set(part.index[crosses_zero])
        rising = rising and bool(
            (part.loc[list(HEADLINE_LINKS), "low"] > 0).all()
        )
        color = plot_style.SERIES[index]
        heights = [
            len(FOREST) - 1 - place + (0.16 - 0.32 * index)
            for place in range(len(FOREST))
        ]
        ax.hlines(heights, part["low"], part["high"], color=color, linewidth=2)
        ax.scatter(
            part["correlation"],
            heights,
            s=64,
            color=color,
            edgecolor=plot_style.SURFACE,
            linewidth=1.5,
            zorder=3,
        )
        handles.append(
            Line2D([], [], color=color, marker="o", linewidth=2, label=name)
        )
    for place, measure in enumerate(FOREST):
        if measure in unclear:
            ax.text(
                0.78,
                len(FOREST) - 1 - place,
                "no clear link",
                fontsize=9,
                fontstyle="italic",
                color=plot_style.INK_MUTED,
                ha="right",
                va="center",
            )
    ax.axvline(0, color=plot_style.BASELINE, linewidth=1.2, zorder=2)
    ax.set_yticks(
        range(len(FOREST)),
        [MEASURES[measure] for measure in reversed(FOREST)],
    )
    ax.tick_params(axis="y", labelsize=10, colors=plot_style.INK)
    ax.set_xlim(-0.8, 0.8)
    ax.set_ylim(-0.6, len(FOREST) - 0.4)
    ax.xaxis.set_major_formatter(
        lambda value, _: "0" if value == 0 else f"{value:+.1f}"
    )
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color=plot_style.GRID, linewidth=1)
    ax.spines["bottom"].set_visible(False)
    ax.set_xlabel(
        "Correlation (to the right: the measure rises with age or experience)",
        fontsize=9.5,
        color=plot_style.INK_SECONDARY,
        labelpad=8,
    )
    ax.legend(
        handles=handles,
        loc="lower left",
        bbox_to_anchor=(0.008, 0.76),
        bbox_transform=fig.transFigure,
        ncol=2,
        frameon=False,
        fontsize=10,
        labelcolor=plot_style.INK_SECONDARY,
        columnspacing=1.6,
    )
    title = "How each measure moves with age and with years in MLB"
    if rising:
        title = finding
    plot_style.add_title(
        fig,
        title,
        f"How each measure moves with age and with years in MLB, {season} "
        "plate umpires.\nThe line is the 95% range. A range that does not "
        "cross zero is a clear link.",
    )
    return fig


def measures_picture(by_group: pd.DataFrame, column: str) -> Figure:
    """Draw every measure of each group as a table for a slide."""
    rows = newest(by_group, column)
    season = int(rows["period"].iloc[0])
    columns = [
        (SPLIT_NAMES[column], 0.0, "left"),
        ("Umpires", 0.25, "right"),
        ("Calls\nright", 0.34, "right"),
        ("Against\nthe league", 0.46, "right"),
        ("Missed\na game", 0.56, "right"),
        ("Big misses\na game", 0.68, "right"),
        ("Overturned\na game", 0.8, "right"),
        ("Top\nquarter", 0.9, "right"),
        ("Bottom\nquarter", 1.0, "right"),
    ]
    cells = [
        [
            label,
            f"{int(row.umpires)}",
            f"{row.accuracy:.1%}",
            umpire_experience.signed(row.mean_aal_pp),
            f"{row.misses_per_game:.1f}",
            f"{row.big_misses_per_game:.2f}",
            f"{row.overturns_per_game:.2f}",
            f"{row.share_top_quarter:.0%}",
            f"{row.share_bottom_quarter:.0%}",
        ]
        for label, row in zip(rows.index, rows.itertuples(), strict=True)
    ]
    fig, (ax,) = slide_tables.new_table(SLIDE_WIDTH, len(cells))
    slide_tables.draw_table(ax, columns, cells)
    least = umpire_tiers.MIN_PLATE_GAMES
    slide_tables.add_note(
        fig,
        f"{season} regular season, plate umpires with {least} or more "
        "games behind the plate. Against the league = points above or "
        "below the league's share of calls right.\nBig miss = a wrong "
        "call 2 inches or more from the line. Top quarter = share of the "
        "group in Tiers 1 and 2. Bottom quarter = Tiers 4 and 5."
        f"{left_out_note(by_group, column)}",
    )
    return fig


def build(
    tier_tables: dict[str, pd.DataFrame] | None = None,
) -> dict[str, pd.DataFrame]:
    """Build every table, keyed by the name of the CSV it is saved as."""
    if tier_tables is None:
        tier_tables = umpire_tiers.build()
    table = measures_table(tier_tables)
    tables = {"umpire_all_measures": table}
    for column, name in SPLITS.items():
        tables[name] = group_table(table, column)
    tables["all_measures_correlations"] = correlation_table(table)
    tables["age_or_experience"] = age_or_experience(table)
    tables["age_by_experience_cells"] = cell_table(table)
    tables["first_challenge_season_by_group"] = first_challenge_season(table)
    return tables


def make_figures(tables: dict[str, pd.DataFrame]) -> dict[str, Figure]:
    """Draw the charts and save them to reports/figures."""
    by_age = tables["all_measures_by_age"]
    by_years = tables["all_measures_by_experience"]
    figures = {
        "all_measures_by_age": plot_gradient(
            by_age,
            "age_group",
            "The oldest umpires do worst on all six measures",
        ),
        "all_measures_by_experience": plot_gradient(
            by_years,
            "experience_group",
            "The longest-serving umpires do worst on all six measures",
        ),
        "all_measures_correlations": plot_correlations(
            tables["all_measures_correlations"],
            "Older and longer-serving umpires miss more and lose more "
            "challenges",
        ),
        "slide_all_measures_by_age": measures_picture(by_age, "age_group"),
        "slide_all_measures_by_experience": measures_picture(
            by_years, "experience_group"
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
    for name in ("age_or_experience", "age_by_experience_cells"):
        print()
        print(tables[name].round(3).to_string(index=False))
    print()
    print(tables["first_challenge_season_by_group"].round(3).to_string())


if __name__ == "__main__":
    main()
