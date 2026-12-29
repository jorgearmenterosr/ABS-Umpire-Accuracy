"""Call-up umpires against the full-time staff, 2021 to 2026.

Prof. Williams asked about younger umpires with less MLB service. MLB
has 76 full-time umpires (the staff) and 16 to 18 Triple-A umpires who
are called up to fill in (call-ups). Four of the ten umpires with the
fewest bad calls in 2026 were in their first or second MLB season. So:
do call-ups call the zone as well as the staff?

Who was on the staff at the start of each season comes from three
typed-in lists, each with its source:
- staff_changes.py: who joined and who left in 2021 to 2026;
- staff_changes_before.py: who joined and who left in 2011 to 2020;
- MLB's page of umpire biographies, for the season each of the other
  umpires on today's staff joined it (all before 2011).
An umpire is on the staff in a season if he joined before it and had
not left before it. An umpire promoted in the middle of a season is a
call-up for that season. Every other umpire who worked the plate is a
call-up.

Words used here:
- ranked: 10 or more games behind the plate in the season. Only ranked
  umpires are compared;
- bad call ratio: wrong ball and strike calls in 100 called pitches;
- against the league: accuracy minus the accuracy of all ranked
  umpires that season, in points (aal_pp). Each season is graded on
  its own strike zone; nothing is graded again;
- big misses a game: calls wrong by 2 inches or more, a game;
- ranges are 95%. For accuracy against the league they come from
  drawing the umpires again 2,000 times (seed 2026), as elsewhere; for
  the share of challenges overturned it is a Wilson range.

Tables (reports/tables)
- staff_status_by_season.csv: one row an umpire a season, staff or
  call-up, and why.
- staff_size_by_season.csv: how many were on the staff at the start of
  each season (at most 76), and how many of them worked the plate.
- call_ups_against_staff.csv: every measure for the two groups, each
  season and the six together, with the gap and its range.
- call_ups_promoted.csv: the umpires promoted in 2021 to 2026, in their
  last season as a call-up and their first on the staff.
- call_ups_full_season.csv: call-up seasons with a full-time workload
  (100 or more games). Call-ups often work that much; none of these
  umpires is on a staff list for that season.

Checks: the staff has exactly 76 umpires at the start of every season,
and the 2026 staff is the same 76 as MLB's biography page.

Figures (reports/figures)
- call_ups_against_staff.png, slide_call_ups_against_staff.png

Run from the project folder:  python src/call_ups.py
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

import age_experience_summary
import plot_style
import slide_tables
import staff_changes
import staff_changes_before
import umpire_experience
import umpire_tiers
from stats_helpers import wilson_interval
from umpire_experience import signed

PROJECT_DIR = plot_style.PROJECT_DIR
FIRST_SEASON = staff_changes.FIRST_SEASON
LAST_SEASON = staff_changes.LAST_SEASON
STAFF_SIZE = 76
STAFF = "staff"
CALL_UP = "call-up"
GROUPS = (STAFF, CALL_UP)
ALL_SEASONS = f"{FIRST_SEASON} to {LAST_SEASON}"
PERCENT = 100
FULL_SEASON_GAMES = staff_changes_before.FULL_SEASON_GAMES
BIOS = staff_changes.SOURCES["mlb_bios"]
# Today's staff umpires who joined before 2011, from MLB's biography
# page: name, MLB's id, the season he joined and the page's words.
JOINED_EARLIER = [
    (
        "Lance Barksdale",
        427013,
        2006,
        "named to the Major League staff in July 2006",
    ),
    (
        "CB Bucknor",
        427044,
        1999,
        "Became a member of the Major League staff in 1999",
    ),
    ("Laz Diaz", 427113, 1999, "Joined the Major League staff in 1999"),
    ("Rob Drake", 427128, 2010, "Joined the Major League staff in 2010"),
    (
        "Bruce Dreckman",
        427129,
        1997,
        "Became a member of the Major League staff in 1997",
    ),
    ("Doug Eddings", 427139, 1999, "Joined the Major League staff in 1999"),
    ("Chad Fairchild", 431232, 2010, "Joined the Major League staff in 2010"),
    (
        "Andy Fletcher",
        427164,
        1999,
        "Became a member of the Major League staff in 1999",
    ),
    ("Chris Guccione", 427197, 2009, "Joined the Major League staff in 2009"),
    ("James Hoye", 428442, 2010, "Joined the Major League staff in 2010"),
    (
        "Marvin Hudson",
        427243,
        1999,
        "Became a member of the Major League staff in 1999",
    ),
    (
        "Dan Iassogna",
        427248,
        2004,
        "a full-time member of the Major League staff since 2004",
    ),
    (
        "Adrian Johnson",
        482641,
        2010,
        (
            "Named to the full-time Major League "
            "staff prior to the start of the 2010 season"
        ),
    ),
    ("Ron Kulpa", 427292, 1999, "Joined the Major League staff in 1999"),
    ("Alfonso Márquez", 427315, 1999, "Joined the Major League staff in 1999"),
    ("Bill Miller", 427344, 1999, "Joined the Major League staff in 1999"),
    ("Brian O'Nora", 427366, 1999, "Joined the Major League staff in 1999"),
    ("Tony Randazzo", 427413, 1999, "Joined the Major League staff in 1999"),
    ("Mark Wegner", 427533, 1999, "Joined the Major League staff in 1999"),
    (
        "Hunter Wendelstedt",
        427537,
        1999,
        "Became a member of the Major League staff in 1999",
    ),
    ("Jim Wolf", 427554, 2004, "Joined the Major League staff in 2004"),
]
SLIDE_WIDTH = 12.5
SLIDE_COLUMNS = [
    ("Season", 0.0, "left"),
    ("Call-ups\nranked", 0.13, "right"),
    ("Plate games\nby call-ups", 0.26, "right"),
    ("Bad call ratio\nstaff", 0.39, "right"),
    ("Bad call ratio\ncall-ups", 0.52, "right"),
    ("Against the\nleague: staff", 0.64, "right"),
    ("Against the\nleague: call-ups", 0.77, "right"),
    ("Gap\n(95% range)", 1.0, "right"),
]


def joins_table(study: pd.DataFrame, before: pd.DataFrame) -> pd.DataFrame:
    """Return when every staff umpire joined, with the source."""
    columns = ["official_id", "name", "season", "timing", "source_name"]
    typed = pd.concat(
        [
            before.loc[before["change"] == "joined", columns],
            study.loc[study["change"] == "joined", columns],
        ],
        ignore_index=True,
    )
    earlier = pd.DataFrame(
        [
            {
                "official_id": official_id,
                "name": name,
                "season": season,
                "timing": staff_changes.BEFORE,
                "source_name": BIOS[0],
                "bio_words": words,
            }
            for name, official_id, season, words in JOINED_EARLIER
        ]
    )
    joins = pd.concat([typed, earlier], ignore_index=True)
    joins = joins.rename(
        columns={
            "season": "joined_season",
            "timing": "joined_timing",
            "source_name": "joined_source",
        }
    )
    return joins


def leaves_table(study: pd.DataFrame, before: pd.DataFrame) -> pd.DataFrame:
    """Return the last staff season of everyone who left, any kind."""
    columns = ["official_id", "name", "season", "kind", "source_name"]
    leaves = pd.concat(
        [
            before.loc[before["change"] == "left", columns],
            study.loc[study["change"] == "left", columns],
        ],
        ignore_index=True,
    )
    return leaves.rename(
        columns={
            "season": "left_season",
            "kind": "left_kind",
            "source_name": "left_source",
        }
    )


def spells_table(study: pd.DataFrame, before: pd.DataFrame) -> pd.DataFrame:
    """Return one row a staff umpire: when he joined and when he left.

    An umpire who left in 2011 to 2026 but has no join on the lists was
    on the staff before 2011. An umpire is keyed by MLB's id, or by
    name when the list has no id (Paul Nauert).
    """
    joins = joins_table(study, before)
    leaves = leaves_table(study, before)
    for part in (joins, leaves):
        part["key"] = part["official_id"].astype("string")
        part["key"] = part["key"].fillna(part["name"])
    if joins["key"].duplicated().any():
        raise ValueError("an umpire joins the staff twice")
    spells = joins.merge(
        leaves.drop(columns=["official_id", "name"]), on="key", how="outer"
    )
    names = leaves.set_index("key")["name"]
    ids = leaves.set_index("key")["official_id"]
    spells["name"] = spells["name"].fillna(spells["key"].map(names))
    spells["official_id"] = spells["official_id"].fillna(
        spells["key"].map(ids)
    )
    spells["official_id"] = spells["official_id"].astype("Int64")
    return spells


def on_staff(spells: pd.DataFrame, season: int) -> pd.Series:
    """Say which spells were on the staff at the start of a season."""
    joined = spells["joined_season"]
    started = (joined < season) | (
        (joined == season) & (spells["joined_timing"] == staff_changes.BEFORE)
    )
    started = started | joined.isna()
    still = spells["left_season"].isna() | (spells["left_season"] >= season)
    return started & still


def size_table(spells: pd.DataFrame, table: pd.DataFrame) -> pd.DataFrame:
    """Count the staff at the start of each season."""
    out = []
    for season in range(FIRST_SEASON, LAST_SEASON + 1):
        staff = spells[on_staff(spells, season)]
        worked = table.loc[table["season"] == season, "official_id"]
        out.append(
            {
                "season": season,
                "on_staff_at_start": len(staff),
                "worked_the_plate": int(
                    staff["official_id"].isin(worked).sum()
                ),
                "at_most_76": len(staff) <= STAFF_SIZE,
            }
        )
    return pd.DataFrame(out)


def status_table(spells: pd.DataFrame, table: pd.DataFrame) -> pd.DataFrame:
    """Return every umpire-season with its group: staff or call-up."""
    rows = []
    for season in range(FIRST_SEASON, LAST_SEASON + 1):
        here = table[table["season"] == season].copy()
        staff = spells[on_staff(spells, season)].set_index("official_id")
        staff = staff[staff.index.notna()]
        later = spells[spells["joined_season"] == season].set_index(
            "official_id"
        )
        here["group"] = np.where(
            here["official_id"].isin(staff.index), STAFF, CALL_UP
        )
        here["joined_season"] = here["official_id"].map(
            spells.set_index("official_id")["joined_season"]
        )
        here["why"] = np.select(
            [
                here["official_id"].isin(staff.index),
                here["official_id"].isin(later.index),
            ],
            [
                "on the staff at the start of the season",
                "promoted during the season",
            ],
            default="not on the staff",
        )
        rows.append(here)
    return pd.concat(rows, ignore_index=True)


def full_season_table(
    status: pd.DataFrame, career: pd.DataFrame
) -> pd.DataFrame:
    """Return the call-up seasons with a full-time workload."""
    games = career[["official_id", "season", "games_worked"]]
    calls = status[status["group"] == CALL_UP].merge(
        games, on=["official_id", "season"], how="left"
    )
    heavy = calls[calls["games_worked"] >= FULL_SEASON_GAMES]
    keep = ["season", "official_id", "official_name", "games_worked", "why"]
    return heavy[keep].reset_index(drop=True)


def gap_interval(
    staff: pd.DataFrame, calls: pd.DataFrame, rng: np.random.Generator
) -> tuple[float, float]:
    """Return a 95% range for call-ups minus staff, against the league.

    Each group's umpires are drawn again whole, as in mean_interval, and
    the gap between the two means is taken each time.
    """
    means = []
    for part in (staff, calls):
        by_umpire = part.groupby("official_id")["aal_pp"].agg(["sum", "count"])
        total = by_umpire["sum"].to_numpy()
        count = by_umpire["count"].to_numpy()
        picks = rng.integers(
            0,
            len(by_umpire),
            size=(umpire_experience.BOOTSTRAP_REPS, len(by_umpire)),
        )
        means.append(total[picks].sum(axis=1) / count[picks].sum(axis=1))
    low, high = np.percentile(means[1] - means[0], [2.5, 97.5])
    return float(low), float(high)


def compare_rows(
    ranked: pd.DataFrame,
    everyone: pd.DataFrame,
    label: str,
    rng: np.random.Generator,
) -> list[dict]:
    """Return the two groups' measures for one season or several."""
    out = []
    all_games = everyone["plate_games"].sum()
    for group in GROUPS:
        part = ranked[ranked["group"] == group]
        row = {"seasons": label, "group": group}
        row.update(age_experience_summary.group_row(part, rng))
        worked = everyone.loc[everyone["group"] == group, "plate_games"]
        row["share_of_all_plate_games"] = worked.sum() / all_games
        row["bad_call_ratio"] = (
            part["missed"].sum() / part["called_pitches"].sum() * PERCENT
        )
        row["mean_age"] = part["age_at_season_start"].mean()
        row["ages_known"] = int(part["age_at_season_start"].notna().sum())
        row["mean_years_in_mlb"] = part["years_in_mlb"].mean()
        if "challenges" in row:
            low, high = wilson_interval(row["overturned"], row["challenges"])
            row["overturn_rate_low"] = low
            row["overturn_rate_high"] = high
        out.append(row)
    staff = ranked[ranked["group"] == STAFF]
    calls = ranked[ranked["group"] == CALL_UP]
    low, high = gap_interval(staff, calls, rng)
    gap = out[1]["mean_aal_pp"] - out[0]["mean_aal_pp"]
    for row in out:
        row["gap_call_ups_minus_staff_pp"] = gap
        row["gap_low"] = low
        row["gap_high"] = high
    return out


def compare_table(status: pd.DataFrame) -> pd.DataFrame:
    """Compare the two groups each season and all seasons together."""
    ranked = status[status["qualifies"] & status["tier"].notna()]
    rng = np.random.default_rng(umpire_experience.BOOTSTRAP_SEED)
    out = []
    for season in range(FIRST_SEASON, LAST_SEASON + 1):
        out += compare_rows(
            ranked[ranked["season"] == season],
            status[status["season"] == season],
            f"{season}",
            rng,
        )
    out += compare_rows(ranked, status, ALL_SEASONS, rng)
    compare = pd.DataFrame(out)
    compare["gap_is_clear"] = (compare["gap_low"] > 0) | (
        compare["gap_high"] < 0
    )
    return compare


def promoted_table(study: pd.DataFrame, status: pd.DataFrame) -> pd.DataFrame:
    """Follow each umpire promoted in 2021 to 2026 across his promotion.

    Before: his last ranked season as a call-up. After: his first
    ranked season on the staff. A gap of more than one season, or no
    season on one side, is shown as it is.
    """
    ranked = status[status["qualifies"] & status["tier"].notna()]
    joined = study[study["change"] == "joined"]
    out = []
    for person in joined.itertuples():
        own = ranked[ranked["official_id"] == person.official_id]
        before = own[own["group"] == CALL_UP].sort_values("season").tail(1)
        after = own[own["group"] == STAFF].sort_values("season").head(1)
        row = {
            "name": person.name,
            "official_id": person.official_id,
            "joined_season": person.season,
            "joined_timing": person.timing,
        }
        for word, part in (("call_up", before), ("staff", after)):
            if part.empty:
                continue
            first = part.iloc[0]
            row[f"{word}_season"] = first["season"]
            row[f"{word}_plate_games"] = first["plate_games"]
            row[f"{word}_aal_pp"] = first["aal_pp"]
        out.append(row)
    promoted = pd.DataFrame(out)
    promoted["change_pp"] = (
        promoted["staff_aal_pp"] - promoted["call_up_aal_pp"]
    )
    return promoted


def build(
    tier_tables: dict[str, pd.DataFrame] | None = None,
) -> dict[str, pd.DataFrame]:
    """Build every table, keyed by the name of the CSV it is saved as."""
    if tier_tables is None:
        tier_tables = umpire_tiers.build()
    table = age_experience_summary.measures_table(tier_tables)
    study = staff_changes.build(tier_tables)["staff_changes"]
    before = staff_changes_before.build(tier_tables)["staff_changes_2011_2020"]
    spells = spells_table(study, before)
    status = status_table(spells, table)
    career = umpire_experience.load_career()
    keep = [
        "season",
        "official_id",
        "official_name",
        "group",
        "why",
        "joined_season",
        "plate_games",
        "qualifies",
        "aal_pp",
        "rank_in_season",
        "age_at_season_start",
        "years_in_mlb",
    ]
    return {
        "staff_status_by_season": status[keep],
        "staff_size_by_season": size_table(spells, table),
        "call_ups_against_staff": compare_table(status),
        "call_ups_promoted": promoted_table(study, status),
        "call_ups_full_season": full_season_table(status, career),
    }


def finding(compare: pd.DataFrame) -> tuple[str, str]:
    """Return the title and the two sentences the numbers back."""
    pooled = compare[compare["seasons"] == ALL_SEASONS]
    staff, calls = pooled.iloc[0], pooled.iloc[1]
    gap = calls["gap_call_ups_minus_staff_pp"]
    low, high = calls["gap_low"], calls["gap_high"]
    better = "more" if gap > 0 else "less"
    if calls["gap_is_clear"]:
        title = f"Call-ups called the zone {better} accurately than the staff"
        clear = "The gap is clear: its 95% range does not reach zero"
    else:
        title = "Call-ups and the staff call the zone about as well"
        clear = "The gap is inside the range: its 95% range takes in zero"
    sentences = (
        f"In {ALL_SEASONS}, ranked call-ups were {better} accurate than "
        f"the staff: {signed(calls['mean_aal_pp'])} points against the "
        f"league, against {signed(staff['mean_aal_pp'])} for the staff "
        f"(a gap of {signed(gap)} points). {clear} ({signed(low)} to "
        f"{signed(high)})."
    )
    return title, sentences


def plot_compare(compare: pd.DataFrame) -> Figure:
    """Draw accuracy against the league for both groups, every season."""
    fig, ax = plot_style.new_figure(width=9.4, height=5.3, top=0.72)
    fig.subplots_adjust(bottom=0.2, left=0.09)
    labels = [*map(str, range(FIRST_SEASON, LAST_SEASON + 1)), ALL_SEASONS]
    places = np.arange(len(labels), dtype=float)
    places[-1] += 0.5
    handles = []
    for shift, color, group in zip(
        (-0.12, 0.12), plot_style.SERIES[:2], GROUPS, strict=True
    ):
        part = compare[compare["group"] == group].set_index("seasons")
        part = part.loc[labels]
        at = places + shift
        ax.vlines(
            at,
            part["mean_aal_low_pp"],
            part["mean_aal_high_pp"],
            color=color,
            linewidth=2,
            alpha=0.45,
            zorder=2,
        )
        ax.scatter(
            at,
            part["mean_aal_pp"],
            s=70,
            color=color,
            edgecolor=plot_style.SURFACE,
            linewidth=1.5,
            zorder=3,
        )
        counts = part["umpires"].astype(int).to_list()
        word = "Full-time staff" if group == STAFF else "Call-ups"
        label = f"{word} ({min(counts[:-1])} to {max(counts[:-1])} a season)"
        handles.append(
            Line2D(
                [],
                [],
                color=color,
                marker="o",
                linestyle="none",
                markersize=8,
                label=label,
            )
        )
    ax.axhline(0, color=plot_style.INK_SECONDARY, linewidth=1, zorder=1)
    ax.axvline(places[-2] + 0.75, color=plot_style.GRID, linewidth=1)
    ax.set_xlim(-0.6, places[-1] + 0.6)
    ax.set_xticks(places, labels)
    ax.tick_params(axis="x", labelsize=10.5, colors=plot_style.INK)
    ax.yaxis.set_major_formatter(lambda value, _: signed(value))
    ax.set_ylabel(
        "Points above or below the league",
        fontsize=10,
        color=plot_style.INK_SECONDARY,
    )
    ax.legend(
        handles=handles,
        loc="lower left",
        bbox_to_anchor=(0.012, 0.74),
        bbox_transform=fig.transFigure,
        ncols=2,
        frameon=False,
        fontsize=9.5,
        labelcolor=plot_style.INK_SECONDARY,
    )
    fig.text(
        0.02,
        0.03,
        "Ranked umpires (10 or more plate games). Dot: average accuracy "
        "against the league of that season. Line: 95% range.\nStaff = on "
        "MLB's full-time staff at the start of the season; a mid-season "
        "promotion counts as a call-up for that season.",
        fontsize=9,
        color=plot_style.INK_MUTED,
        ha="left",
        va="bottom",
    )
    title, _ = finding(compare)
    pooled = compare[compare["seasons"] == ALL_SEASONS].iloc[1]
    plot_style.add_title(
        fig,
        title,
        f"Gap, call-ups minus staff, {ALL_SEASONS}: "
        f"{signed(pooled['gap_call_ups_minus_staff_pp'])} points "
        f"(95% range {signed(pooled['gap_low'])} to "
        f"{signed(pooled['gap_high'])}).",
    )
    return fig


def slide_picture(compare: pd.DataFrame) -> Figure:
    """Draw the comparison as a table for a slide."""
    rows = []
    for label, part in compare.groupby("seasons", sort=False):
        staff, calls = part.iloc[0], part.iloc[1]
        rows.append(
            [
                label,
                f"{int(calls['umpires'])}",
                f"{calls['share_of_all_plate_games']:.0%}",
                f"{staff['bad_call_ratio']:.2f}%",
                f"{calls['bad_call_ratio']:.2f}%",
                signed(staff["mean_aal_pp"]),
                signed(calls["mean_aal_pp"]),
                (
                    f"{signed(calls['gap_call_ups_minus_staff_pp'])} "
                    f"({signed(calls['gap_low'])} to "
                    f"{signed(calls['gap_high'])})"
                ),
            ]
        )
    fig, axes = slide_tables.new_table(SLIDE_WIDTH, len(rows))
    slide_tables.draw_table(axes[0], SLIDE_COLUMNS, rows)
    slide_tables.add_note(
        fig,
        "Ranked umpires only (10 or more plate games). Bad call ratio = "
        "wrong calls in 100 called pitches. Against the league = accuracy "
        "in points above or below the league.\nGap = call-ups minus "
        "staff, with its 95% range. Plate games by call-ups: share of all "
        "plate games that season, ranked or not.",
    )
    return fig


def make_figures(tables: dict[str, pd.DataFrame]) -> dict[str, Figure]:
    """Draw and save every chart, and return them by name."""
    compare = tables["call_ups_against_staff"]
    figures = {
        "call_ups_against_staff": plot_compare(compare),
        "slide_call_ups_against_staff": slide_picture(compare),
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
    columns = [
        "seasons",
        "group",
        "umpires",
        "plate_games",
        "share_of_all_plate_games",
        "bad_call_ratio",
        "mean_aal_pp",
        "mean_aal_low_pp",
        "mean_aal_high_pp",
        "big_misses_per_game",
        "gap_call_ups_minus_staff_pp",
        "gap_low",
        "gap_high",
    ]
    for name, keep in (
        ("staff_size_by_season", None),
        ("call_ups_against_staff", columns),
        ("call_ups_promoted", None),
        ("call_ups_full_season", None),
    ):
        table = tables[name] if keep is None else tables[name][keep]
        print()
        print(table.to_string(index=False, float_format="{:.3f}".format))
    print()
    print(finding(tables["call_ups_against_staff"])[1])


if __name__ == "__main__":
    main()
