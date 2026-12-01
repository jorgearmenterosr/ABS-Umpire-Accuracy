"""Umpire accuracy by years in MLB, years behind the plate and age.

Three questions:
- Do umpires who have been in MLB longer make better calls?
- Is it the same for the years they have worked behind the plate?
- Do older umpires make better or worse calls?

Every umpire-season gets an experience group (years since his first MLB
game), a plate group (years since his first game behind the plate) and,
when birth dates are there, an age group. The groups are set beside
accuracy and beside the performance tiers. Each umpire is compared with
the league of his own season, so every season stays on its own strike
zone and nothing is standardised.

The tables compare groups of umpires in the same seasons. They do not
follow one umpire as he gets older, so they cannot say that age or
experience is the cause of a difference.

Where the numbers come from
- umpire_tiers.py: accuracy, accuracy above the league and tier.
- data/tables/career_plate_games.csv (build_career_plate_games.py): the
  games each umpire worked in every regular season since 2000, from the
  MLB Stats API.
- data/tables/umpires/part.csv (build_umpires.py): birth date and MLB
  debut date from Retrosheet. Optional: without it the age tables are
  left out and everything else still runs.

Definitions
- First MLB season: the first season with a game in the career file, or
  the year of the Retrosheet debut when that is earlier.
- Years in MLB: the season minus the first MLB season, so 0 in the first
  season. The career file starts in 2000. For an umpire who was already
  working then, and has no Retrosheet debut, the number is a minimum.
  He gets a group only when the minimum already reaches the last group.
- Years behind the plate: the season minus the first season with an MLB
  game behind the plate. When the Retrosheet debut is earlier than the
  first game in the career file, the debut year is used: an umpire works
  the plate from his first weeks in MLB.
- Age: completed years on 1 January of the season, the same rule as
  j5_correlations.py.

Tables (reports/tables)
- umpire_experience.csv: one row per umpire per season with the labels.
- accuracy_by_experience.csv, accuracy_by_plate_years.csv,
  accuracy_by_age.csv: each group's accuracy.
- experience_by_tier.csv, plate_years_by_tier.csv, age_by_tier.csv: each
  group across the tiers.
- experience_by_year.csv: accuracy above league for each year in MLB.
- experience_age_correlations.csv: how years, games and age move with
  accuracy above league.
- experience_of_top_and_bottom.csv: years in MLB and age of the ten most
  and the ten least accurate umpires of each season.

Figures (reports/figures)
- accuracy_by_experience.png
- accuracy_by_plate_years.png
- accuracy_by_age.png (only with birth dates)

Run from the project folder:  python src/umpire_experience.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.ticker import MultipleLocator

import plot_style
import umpire_tiers
from stats_helpers import wilson_interval
from umpire_tiers import NEW_ZONE_FIRST_SEASON, UMPIRE_SEASON

PROJECT_DIR = plot_style.PROJECT_DIR
TABLES_DIR = PROJECT_DIR / "data" / "tables"
CAREER_PATH = TABLES_DIR / "career_plate_games.csv"
UMPIRES_PATH = TABLES_DIR / "umpires" / "part.csv"

BOOTSTRAP_REPS = 2000
BOOTSTRAP_SEED = 2026
# A range worked out from fewer umpires would look surer than it is.
MIN_UMPIRES_FOR_RANGE = 5
TOP_TIERS = (1, 2)
BOTTOM_TIERS = (4, 5)
# The ten best and the ten worst, as in Williams' 2019 study.
TOP_COUNT = 10
# Each group and its last year. The final group has no last year.
EXPERIENCE_GROUPS = {
    "0 to 3 years": 3,
    "4 to 10 years": 10,
    "11 to 20 years": 20,
    "More than 20 years": None,
}
AGE_GROUPS = {
    "Under 35": 34,
    "35 to 44": 44,
    "45 to 54": 54,
    "55 and over": None,
}
GROUP_ORDER = {
    "experience_group": list(EXPERIENCE_GROUPS),
    "plate_group": list(EXPERIENCE_GROUPS),
    "age_group": list(AGE_GROUPS),
}
CAREER_COLUMNS = [
    "official_id",
    "season",
    "plate_games",
    "career_games_worked_before_season",
    "career_plate_games_before_season",
]
BEFORE_COLUMNS = [
    "career_games_worked_before_season",
    "career_plate_games_before_season",
    "mlb_seasons_before_season",
]
DATE_COLUMNS = ["birth_date", "mlb_debut_date"]
TIER_COLUMNS = [
    "season",
    "zone",
    "official_id",
    "official_name",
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
]
MEASURES = {
    "years_in_mlb": "seasons since his first MLB game",
    "years_behind_plate": "seasons since his first MLB game behind the plate",
    "career_plate_games_before_season": "plate games before the season, "
    "counted from the first season of the career file",
    "age_at_season_start": "age on 1 January of the season",
}
TITLES = {
    "experience_group": "Umpires with more than 20 years in MLB are the "
    "least accurate",
    "plate_group": "More than 20 years behind the plate: the least "
    "accurate group",
    "age_group": "The older the umpire, the lower the accuracy",
}
CHART_NOTE = (
    "Average accuracy above or below the league, in percentage points. "
    "Lines show the 95% range.\nEach umpire is compared with the league "
    "of his own season."
)
# How far the two periods sit from the middle of a group on the chart.
DODGE = 0.13
LABEL_GAP = 0.07
# Distance between two lines of the chart's scale, in points of accuracy.
TICK_STEP = 0.2


def label_groups(values: pd.Series, groups: dict) -> pd.Series:
    """Put each value in its group. A missing value stays missing."""
    ends = [end for end in groups.values() if end is not None]
    return pd.cut(values, bins=[-np.inf, *ends, np.inf], labels=list(groups))


def last_group_start(groups: dict) -> int:
    """Return the first value that falls in the final group."""
    return max(end for end in groups.values() if end is not None) + 1


def load_career(path: Path = CAREER_PATH) -> pd.DataFrame:
    """Read the table of games each umpire worked in every season."""
    career = pd.read_csv(path)
    missing = set(CAREER_COLUMNS) - set(career.columns)
    if missing:
        raise ValueError(f"{path.name} has no column {sorted(missing)}")
    if career.duplicated(UMPIRE_SEASON).any():
        raise ValueError(f"{path.name} repeats an umpire in one season")
    seasons = set(career["season"])
    gaps = sorted(set(range(min(seasons), max(seasons) + 1)) - seasons)
    if gaps:
        raise ValueError(
            f"{path.name} has no games for {gaps}: fetch those seasons "
            "and build the file again"
        )
    career = career.sort_values(["official_id", "season"])
    # Earlier seasons with at least one MLB game, as far as the file goes.
    career["mlb_seasons_before_season"] = career.groupby(
        "official_id"
    ).cumcount()
    return career.reset_index(drop=True)


def load_umpire_dates(path: Path = UMPIRES_PATH) -> pd.DataFrame | None:
    """Read birth and debut dates, or return None without the file.

    The parquet copy of the table is used when the CSV is not there.
    """
    if not path.exists():
        path = path.with_suffix(".parquet")
    if not path.exists():
        return None
    reader = pd.read_parquet if path.suffix == ".parquet" else pd.read_csv
    dates = reader(path)
    missing = {"official_id", *DATE_COLUMNS} - set(dates.columns)
    if missing:
        raise ValueError(f"{path.name} has no column {sorted(missing)}")
    if dates["official_id"].duplicated().any():
        raise ValueError(f"{path.name} repeats an umpire")
    dates = dates[["official_id", *DATE_COLUMNS]].copy()
    dates["official_id"] = dates["official_id"].astype("int64")
    for column in DATE_COLUMNS:
        dates[column] = pd.to_datetime(dates[column], errors="coerce")
    return dates


def first_seasons(
    career: pd.DataFrame, dates: pd.DataFrame | None
) -> pd.DataFrame:
    """Return each umpire's first MLB season and first season at the plate.

    Both come from the career file. A Retrosheet debut date that is
    earlier than the file's first game replaces them.
    """
    file_start = int(career["season"].min())
    behind_plate = career[career["plate_games"] > 0]
    first = pd.DataFrame(
        {
            "first_season_in_file": career.groupby("official_id")[
                "season"
            ].min(),
            "first_plate_season_in_file": behind_plate.groupby("official_id")[
                "season"
            ].min(),
        }
    ).reset_index()
    if dates is None:
        for column in DATE_COLUMNS:
            first[column] = pd.Series(
                pd.NaT, index=first.index, dtype="datetime64[ns]"
            )
    else:
        first = first.merge(dates, on="official_id", how="left")
    debut_year = first["mlb_debut_date"].dt.year
    in_file = first["first_season_in_file"]
    earlier_debut = debut_year < in_file
    first["first_mlb_season"] = np.fmin(in_file, debut_year).astype(int)
    first["first_season_source"] = np.where(
        earlier_debut, "Retrosheet debut", "career file"
    )
    # Already working when the file starts, and no debut date: the true
    # first season may be earlier.
    first["first_season_is_minimum"] = in_file.eq(file_start) & (
        debut_year.isna()
    )
    first["first_plate_season"] = debut_year.where(
        earlier_debut, first["first_plate_season_in_file"]
    )
    return first


def group_years(rows: pd.DataFrame, column: str) -> pd.Series:
    """Put a count of years in its experience group.

    A count that is only a minimum gets a group when the minimum already
    reaches the last group. Otherwise it is left without one.
    """
    unsure = rows["first_season_is_minimum"] & (
        rows[column] < last_group_start(EXPERIENCE_GROUPS)
    )
    return label_groups(rows[column].where(~unsure), EXPERIENCE_GROUPS)


def experience_table(
    tiers: pd.DataFrame,
    career: pd.DataFrame,
    dates: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Label every umpire-season with its years, its age and the groups."""
    if career["season"].min() >= tiers["season"].min():
        raise ValueError(
            "the career file has no season before the study: fetch the "
            "earlier seasons, then run build_career_plate_games.py"
        )
    before = career[[*UMPIRE_SEASON, *BEFORE_COLUMNS]]
    rows = tiers[TIER_COLUMNS].merge(
        before, on=UMPIRE_SEASON, how="left", validate="one_to_one"
    )
    lost = int(rows["mlb_seasons_before_season"].isna().sum())
    if lost:
        raise ValueError(f"{lost} umpire-seasons are not in the career file")
    rows = rows.merge(
        first_seasons(career, dates),
        on="official_id",
        how="left",
        validate="many_to_one",
    )

    if rows["first_plate_season"].isna().any():
        raise ValueError("an umpire has no plate game in the career file")
    rows["years_in_mlb"] = rows["season"] - rows["first_mlb_season"]
    rows["years_behind_plate"] = (
        rows["season"] - rows["first_plate_season"]
    ).astype(int)
    rows["experience_group"] = group_years(rows, "years_in_mlb")
    rows["plate_group"] = group_years(rows, "years_behind_plate")

    birth = rows["birth_date"]
    born_on_1_january = (birth.dt.month == 1) & (birth.dt.day == 1)
    birthday_still_to_come = (~born_on_1_january).astype(int)
    rows["age_at_season_start"] = (
        rows["season"] - birth.dt.year - birthday_still_to_come
    )
    rows["age_group"] = label_groups(rows["age_at_season_start"], AGE_GROUPS)
    return rows


def with_periods(rows: pd.DataFrame, column: str) -> pd.DataFrame:
    """Stack the qualifying rows by season, plus the old zone as a whole.

    Rows with no value in the column are left out. The old-zone seasons
    are also added together as one more period; the new zone is never
    mixed in with them.
    """
    pool = rows[rows["qualifies"] & rows[column].notna()]
    seasons = sorted(pool["season"].unique())
    old = [season for season in seasons if season < NEW_ZONE_FIRST_SEASON]
    pieces = [pool.assign(period=pool["season"].astype(str))]
    order = [str(season) for season in seasons]
    if len(old) > 1:
        label = f"{old[0]}-{old[-1]} (old zone)"
        pieces.append(pool[pool["season"].isin(old)].assign(period=label))
        order.append(label)
    stacked = pd.concat(pieces, ignore_index=True)
    stacked["period"] = pd.Categorical(
        stacked["period"], categories=order, ordered=True
    )
    return stacked


def mean_interval(
    rows: pd.DataFrame, rng: np.random.Generator
) -> tuple[float, float]:
    """Return a 95% range for the mean accuracy above league.

    Umpires are resampled whole, so the seasons of one umpire stay
    together and are not counted as separate evidence.
    """
    by_umpire = rows.groupby("official_id")["aal_pp"].agg(["sum", "count"])
    if len(by_umpire) < MIN_UMPIRES_FOR_RANGE:
        return float("nan"), float("nan")
    total = by_umpire["sum"].to_numpy()
    count = by_umpire["count"].to_numpy()
    picks = rng.integers(
        0, len(by_umpire), size=(BOOTSTRAP_REPS, len(by_umpire))
    )
    means = total[picks].sum(axis=1) / count[picks].sum(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    return float(low), float(high)


def accuracy_by_group(rows: pd.DataFrame, column: str) -> pd.DataFrame:
    """Return accuracy and accuracy above league for each group.

    One row per group for every season, and for the old-zone seasons
    added together. Accuracy above league is each umpire against the
    league of his own season, so adding seasons together does not mix
    the two zones.
    """
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    stacked = with_periods(rows, column)
    in_period = stacked.groupby("period", observed=True).size()
    out = []
    for (period, label), group in stacked.groupby(
        ["period", column], sort=True, observed=True
    ):
        called = int(group["called_pitches"].sum())
        correct = int(group["correct"].sum())
        low, high = wilson_interval(correct, called)
        aal_low, aal_high = mean_interval(group, rng)
        calls_per_game = group["called_pitches"] / group["plate_games"]
        out.append(
            {
                "period": period,
                column: label,
                "umpire_seasons": len(group),
                "umpires": group["official_id"].nunique(),
                "share_of_period": len(group) / in_period[period],
                "plate_games": int(group["plate_games"].sum()),
                "called_pitches": called,
                "accuracy": correct / called,
                "ci_low": low,
                "ci_high": high,
                "mean_aal_pp": group["aal_pp"].mean(),
                "mean_aal_low_pp": aal_low,
                "mean_aal_high_pp": aal_high,
                "extra_correct_per_game": (
                    group["aal_pp"] / 100 * calls_per_game
                ).mean(),
                "misses_per_game": (called - correct)
                / group["plate_games"].sum(),
                "share_top_tiers": group["tier"].isin(TOP_TIERS).mean(),
                "share_bottom_tiers": group["tier"].isin(BOTTOM_TIERS).mean(),
            }
        )
    return pd.DataFrame(out)


def group_by_tier(rows: pd.DataFrame, column: str) -> pd.DataFrame:
    """Count the umpires of each group in each performance tier."""
    counts = (
        with_periods(rows, column)
        .astype({"tier": int})
        .groupby(["period", column, "tier", "tier_name"], observed=True)
        .size()
        .reset_index(name="umpire_seasons")
    )
    in_group = counts.groupby(["period", column], observed=True)
    counts["share_of_group"] = counts["umpire_seasons"] / in_group[
        "umpire_seasons"
    ].transform("sum")
    return counts


def by_year_table(rows: pd.DataFrame) -> pd.DataFrame:
    """Return accuracy above league for each year in MLB, all seasons.

    Every umpire is set against the league of his own season first, so
    the seasons can be added together. The last row holds everyone in
    the final experience group.
    """
    last = last_group_start(EXPERIENCE_GROUPS)
    pool = rows[rows["qualifies"] & rows["experience_group"].notna()]
    years = pool["years_in_mlb"].clip(upper=last)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    out = []
    for year, group in pool.groupby(years):
        low, high = mean_interval(group, rng)
        out.append(
            {
                "years_in_mlb": int(year),
                "years_label": f"{last} or more" if year == last else year,
                "experience_group": group["experience_group"].iloc[0],
                "umpire_seasons": len(group),
                "umpires": group["official_id"].nunique(),
                "mean_aal_pp": group["aal_pp"].mean(),
                "mean_aal_low_pp": low,
                "mean_aal_high_pp": high,
                "share_top_tiers": group["tier"].isin(TOP_TIERS).mean(),
                "share_bottom_tiers": group["tier"].isin(BOTTOM_TIERS).mean(),
            }
        )
    return pd.DataFrame(out)


def correlation_interval(
    rows: pd.DataFrame, column: str, rng: np.random.Generator
) -> tuple[float, float]:
    """Return a 95% range for a correlation with accuracy above league.

    Umpires are resampled whole, as in mean_interval.
    """
    x = rows[column].astype(float)
    y = rows["aal_pp"]
    sums = pd.DataFrame(
        {"n": 1.0, "x": x, "y": y, "xx": x * x, "yy": y * y, "xy": x * y}
    )
    sums = sums.groupby(rows["official_id"]).sum().to_numpy()
    if len(sums) < MIN_UMPIRES_FOR_RANGE:
        return float("nan"), float("nan")
    picks = rng.integers(0, len(sums), size=(BOOTSTRAP_REPS, len(sums)))
    n, sx, sy, sxx, syy, sxy = sums[picks].sum(axis=1).T
    spread = (sxx - sx**2 / n) * (syy - sy**2 / n)
    with np.errstate(invalid="ignore", divide="ignore"):
        correlations = (sxy - sx * sy / n) / np.sqrt(spread)
    low, high = np.nanpercentile(correlations, [2.5, 97.5])
    return float(low), float(high)


def correlation_table(rows: pd.DataFrame) -> pd.DataFrame:
    """Return how years, games and age move with accuracy above league.

    A correlation of +1 would mean the longest-serving (or oldest)
    umpire is always the most accurate, -1 the opposite, 0 no link.
    The rank correlation uses the order of the umpires only, so one
    extreme umpire cannot drive it.
    """
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    out = []
    for column, meaning in MEASURES.items():
        stacked = with_periods(rows, column)
        for period, group in stacked.groupby("period", observed=True):
            low, high = correlation_interval(group, column, rng)
            out.append(
                {
                    "period": period,
                    "measure": column,
                    "meaning": meaning,
                    "umpire_seasons": len(group),
                    "umpires": group["official_id"].nunique(),
                    "correlation_with_aal": group[column].corr(
                        group["aal_pp"]
                    ),
                    "low": low,
                    "high": high,
                    "rank_correlation": group[column]
                    .rank()
                    .corr(group["aal_pp"].rank()),
                }
            )
    return pd.DataFrame(out)


def top_and_bottom(rows: pd.DataFrame) -> pd.DataFrame:
    """Describe the ten most and the ten least accurate umpires a season.

    The same cut as Williams' 2019 study, which set the experience and
    age of the top ten beside the bottom ten.
    """
    out = []
    pool = rows[rows["qualifies"]]
    for season, group in pool.groupby("season"):
        ranked = group.sort_values("accuracy", ascending=False)
        picks = {
            f"Top {TOP_COUNT}": ranked.head(TOP_COUNT),
            f"Bottom {TOP_COUNT}": ranked.tail(TOP_COUNT),
            "All umpires": ranked,
        }
        for label, chosen in picks.items():
            called = chosen["called_pitches"].sum()
            out.append(
                {
                    "season": season,
                    "group": label,
                    "umpires": len(chosen),
                    "accuracy": chosen["correct"].sum() / called,
                    "mean_years_in_mlb": chosen["years_in_mlb"].mean(),
                    "median_years_in_mlb": chosen["years_in_mlb"].median(),
                    "years_are_a_minimum_for": int(
                        chosen["first_season_is_minimum"].sum()
                    ),
                    "mean_years_behind_plate": chosen[
                        "years_behind_plate"
                    ].mean(),
                    "mean_age": chosen["age_at_season_start"].mean(),
                    "median_age": chosen["age_at_season_start"].median(),
                    "ages_known": int(
                        chosen["age_at_season_start"].notna().sum()
                    ),
                }
            )
    return pd.DataFrame(out)


def period_name(period: str) -> str:
    """Write a period the way the chart's legend shows it."""
    if period.isdigit() and int(period) >= NEW_ZONE_FIRST_SEASON:
        return f"{period} (new zone)"
    return period.replace("-", " to ")


def periods_to_draw(by_group: pd.DataFrame) -> list[str]:
    """Pick the old-zone seasons as a whole and the newest season."""
    periods = [str(period) for period in by_group["period"].unique()]
    seasons = sorted(period for period in periods if period.isdigit())
    pooled = [period for period in periods if not period.isdigit()]
    return [*pooled, seasons[-1]]


def signed(value: float) -> str:
    """Write a gap to the league with its sign, and zero without one."""
    text = f"{value:+.2f}"
    return text.lstrip("+-") if float(text) == 0 else text


def draw_period(
    ax: Axes, rows: pd.DataFrame, shift: float, color: str, name: str
) -> None:
    """Draw one period: a dot for each group and a line for its range.

    The period is moved sideways by the shift, so two periods can stand
    next to each other. The number is written on the outer side.
    """
    positions = np.arange(len(rows)) + shift
    means = rows["mean_aal_pp"]
    ax.vlines(
        positions,
        rows["mean_aal_low_pp"],
        rows["mean_aal_high_pp"],
        color=color,
        linewidth=2,
        zorder=2,
    )
    ax.scatter(
        positions,
        means,
        s=90,
        color=color,
        edgecolor=plot_style.SURFACE,
        linewidth=2,
        zorder=3,
        label=name,
    )
    to_the_left = shift < 0
    for position, value in zip(positions, means, strict=True):
        if pd.notna(value):
            ax.text(
                position + (-LABEL_GAP if to_the_left else LABEL_GAP),
                value,
                signed(value),
                ha="right" if to_the_left else "left",
                va="center",
                fontsize=10,
                color=plot_style.INK,
            )


def plot_group_accuracy(
    by_group: pd.DataFrame, column: str, title: str, footnote: str = ""
) -> Figure:
    """Draw each group's average accuracy above league with its range.

    Two periods stand side by side: the old-zone seasons added together
    and the newest season. The footnote is written under the chart.
    """
    by_group = by_group.astype({"period": str, column: str})
    present = set(by_group[column])
    groups = [group for group in GROUP_ORDER[column] if group in present]
    periods = periods_to_draw(by_group)
    drawn = by_group[by_group["period"].isin(periods)]
    newest = drawn[drawn["period"] == periods[-1]].set_index(column)
    counts = newest["umpire_seasons"].reindex(groups).fillna(0).astype(int)

    fig, ax = plot_style.new_figure(height=4.9, top=0.7)
    fig.subplots_adjust(left=0.09, bottom=0.16)
    ax.spines["bottom"].set_visible(False)
    ax.axhline(0, color=plot_style.BASELINE, linewidth=1.2, zorder=1)
    middle = (len(periods) - 1) / 2
    for index, period in enumerate(periods):
        rows = drawn[drawn["period"] == period].set_index(column)
        draw_period(
            ax,
            rows.reindex(groups),
            (index - middle) * 2 * DODGE,
            plot_style.SERIES[index],
            period_name(period),
        )
    ax.margins(y=0.1)
    ax.set_xlim(-0.6, len(groups) - 0.4)
    ax.set_xticks(
        range(len(groups)),
        [
            f"{group}\n{count} umpires in {periods[-1]}"
            for group, count in zip(groups, counts, strict=True)
        ],
    )
    ax.yaxis.set_major_locator(MultipleLocator(TICK_STEP))
    ax.yaxis.set_major_formatter(
        lambda value, _: (
            "League" if abs(value) < TICK_STEP / 2 else f"{value:+.1f}"
        )
    )
    ax.legend(
        loc="lower left",
        bbox_to_anchor=(0.008, 0.71),
        bbox_transform=fig.transFigure,
        ncol=len(periods),
        frameon=False,
        fontsize=10,
        labelcolor=plot_style.INK_SECONDARY,
        handletextpad=0.2,
        columnspacing=1.6,
    )
    notes = [footnote] if footnote else []
    if drawn["mean_aal_low_pp"].isna().any():
        notes.append(
            f"No line: fewer than {MIN_UMPIRES_FOR_RANGE} umpires, so no "
            "range is given."
        )
    fig.text(
        0.02,
        0.02,
        " ".join(notes),
        fontsize=9,
        color=plot_style.INK_MUTED,
        ha="left",
        va="bottom",
    )
    plot_style.add_title(fig, title, CHART_NOTE)
    return fig


def build(
    tiers: pd.DataFrame | None = None,
    career_path: Path = CAREER_PATH,
    umpires_path: Path = UMPIRES_PATH,
) -> dict[str, pd.DataFrame]:
    """Build every table, keyed by the name of the CSV it is saved as."""
    if tiers is None:
        tiers = umpire_tiers.build()["umpire_tiers"]
    dates = load_umpire_dates(umpires_path)
    rows = experience_table(tiers, load_career(career_path), dates)
    tables = {
        "umpire_experience": rows,
        "accuracy_by_experience": accuracy_by_group(rows, "experience_group"),
        "experience_by_tier": group_by_tier(rows, "experience_group"),
        "experience_by_year": by_year_table(rows),
        "accuracy_by_plate_years": accuracy_by_group(rows, "plate_group"),
        "plate_years_by_tier": group_by_tier(rows, "plate_group"),
        "experience_age_correlations": correlation_table(rows),
        "experience_of_top_and_bottom": top_and_bottom(rows),
    }
    if rows["age_group"].notna().any():
        tables["accuracy_by_age"] = accuracy_by_group(rows, "age_group")
        tables["age_by_tier"] = group_by_tier(rows, "age_group")
    return tables


def plot_experience(tables: dict[str, pd.DataFrame]) -> Figure:
    """Draw accuracy above league for each experience group."""
    return plot_group_accuracy(
        tables["accuracy_by_experience"],
        "experience_group",
        TITLES["experience_group"],
    )


def plot_plate_years(tables: dict[str, pd.DataFrame]) -> Figure:
    """Draw accuracy above league for each group of years at the plate."""
    return plot_group_accuracy(
        tables["accuracy_by_plate_years"], "plate_group", TITLES["plate_group"]
    )


def missing_age_note(rows: pd.DataFrame) -> str:
    """Say how many umpires of the newest season have no birth date.

    They are missing from every age table and chart. The note is empty
    when every umpire has a birth date.
    """
    newest = rows[rows["qualifies"] & (rows["season"] == rows["season"].max())]
    unknown = int(newest["age_at_season_start"].isna().sum())
    if not unknown:
        return ""
    season = int(newest["season"].iloc[0])
    return (
        f"{unknown} of the {len(newest)} umpires of {season} have no birth "
        "date yet and are left out."
    )


def plot_age(tables: dict[str, pd.DataFrame]) -> Figure:
    """Draw accuracy above league for each age group."""
    return plot_group_accuracy(
        tables["accuracy_by_age"],
        "age_group",
        TITLES["age_group"],
        missing_age_note(tables["umpire_experience"]),
    )


def make_figures(tables: dict[str, pd.DataFrame]) -> dict[str, Figure]:
    """Draw the charts and save them to reports/figures."""
    figures = {
        "accuracy_by_experience": plot_experience(tables),
        "accuracy_by_plate_years": plot_plate_years(tables),
    }
    if "accuracy_by_age" in tables:
        figures["accuracy_by_age"] = plot_age(tables)
    for name, fig in figures.items():
        path = plot_style.save_figure(fig, name)
        print(f"saved {path.relative_to(PROJECT_DIR)}")
    return figures


def print_summary(tables: dict[str, pd.DataFrame]) -> None:
    """Print the main numbers of every table."""
    rows = tables["umpire_experience"]
    pool = rows[rows["qualifies"]]
    no_group = int(pool["experience_group"].isna().sum())
    no_age = int(pool["age_at_season_start"].isna().sum())
    print(f"\nqualifying umpire-seasons: {len(pool)}")
    same = int((pool["experience_group"] == pool["plate_group"]).sum())
    print(f"  without an experience group: {no_group}")
    print(f"  plate group the same as the experience group: {same}")
    print(f"  without an age: {no_age}")
    show = [
        "period",
        "umpire_seasons",
        "umpires",
        "accuracy",
        "mean_aal_pp",
        "mean_aal_low_pp",
        "mean_aal_high_pp",
        "extra_correct_per_game",
        "share_top_tiers",
        "share_bottom_tiers",
    ]
    for name, column in (
        ("accuracy_by_experience", "experience_group"),
        ("accuracy_by_plate_years", "plate_group"),
        ("accuracy_by_age", "age_group"),
    ):
        if name in tables:
            table = tables[name]
            keep = table["period"].isin(periods_to_draw(table))
            print()
            print(
                table.loc[keep, [column, *show]]
                .round(3)
                .to_string(index=False)
            )
    print()
    correlations = tables["experience_age_correlations"]
    print(correlations.drop(columns="meaning").round(3).to_string(index=False))
    print()
    print(
        tables["experience_of_top_and_bottom"].round(2).to_string(index=False)
    )


def main() -> None:
    """Build the tables and charts, save them and print a short summary."""
    if not CAREER_PATH.exists():
        name = CAREER_PATH.relative_to(PROJECT_DIR)
        print(f"no career file yet ({name})")
        print("fetch seasons 2000 to 2020 with fetch_season_schedule.py,")
        print("then run build_career_plate_games.py")
        return
    tables = build()
    umpire_tiers.save(tables)
    for fig in make_figures(tables).values():
        plt.close(fig)
    print_summary(tables)


if __name__ == "__main__":
    main()
