"""Count 2026 challenges and overturned calls by umpire age and years.

Each challenge is matched to its plate umpire by plate_umpire_id. Age
group and years-in-MLB group come from
reports/tables/umpire_all_measures.csv; only umpires with 10 or more
plate games count. Calls are split by the umpire's original call:
C = called strike, B = called ball.

Usage:  python src/overturned_by_group.py
"""

from pathlib import Path

import pandas as pd

from stats_helpers import wilson_interval
from umpire_experience import AGE_GROUPS, EXPERIENCE_GROUPS

PROJECT_DIR = Path(__file__).resolve().parent.parent
CHALLENGES_PATH = (
    PROJECT_DIR / "data" / "tables" / "challenges_enriched"
    / "all_seasons.parquet"
)
REPORT_TABLES = PROJECT_DIR / "reports" / "tables"
MEASURES_PATH = REPORT_TABLES / "umpire_all_measures.csv"
SEASON = 2026
OUTPUT_PATH = REPORT_TABLES / f"overturned_by_group_and_kind_{SEASON}.csv"
KINDS = {"C": "Called strikes", "B": "Called balls"}
ALL_KINDS = "All calls"
SPLITS = {
    "age_group": ("Age", list(AGE_GROUPS)),
    "experience_group": ("Years in MLB", list(EXPERIENCE_GROUPS)),
}
# Totals the challenge file must give before any split is trusted.
EXPECTED = {
    "challenges": 10_557,
    "overturned": 5_685,
    "B": (3_357, 5_791),
    "C": (2_328, 4_766),
}


def load_challenges():
    """Load 2026 challenges and check the totals against the brief."""
    challenges = pd.read_parquet(
        CHALLENGES_PATH,
        columns=[
            "season",
            "plate_umpire_id",
            "original_call_code",
            "is_overturned",
        ],
    )
    challenges = challenges.loc[challenges["season"].eq(SEASON)].copy()
    challenges["is_overturned"] = challenges["is_overturned"].eq(True)
    overturned = int(challenges["is_overturned"].sum())
    print(f"Challenges: {len(challenges):,}; overturned: {overturned:,}")
    problems = []
    if len(challenges) != EXPECTED["challenges"]:
        problems.append("challenges")
    if overturned != EXPECTED["overturned"]:
        problems.append("overturned")
    for code, name in KINDS.items():
        kind = challenges.loc[challenges["original_call_code"].eq(code)]
        got = (int(kind["is_overturned"].sum()), len(kind))
        print(f"  {name}: {got[0]:,} of {got[1]:,} overturned")
        if got != EXPECTED[code]:
            problems.append(code)
    other = ~challenges["original_call_code"].isin(list(KINDS))
    if other.any():
        print(f"  Other call codes: {int(other.sum())}")
    if problems:
        raise ValueError(f"Totals differ from the brief: {problems}")
    return challenges


def attach_groups(challenges):
    """Add each plate umpire's age and years group; report unmatched."""
    measures = pd.read_csv(MEASURES_PATH)
    measures = measures.loc[
        measures["season"].eq(SEASON) & measures["qualifies"].astype(bool),
        ["official_id", "age_group", "experience_group"],
    ]
    challenges["plate_umpire_id"] = challenges["plate_umpire_id"].astype(
        "Int64"
    )
    measures["official_id"] = measures["official_id"].astype("Int64")
    joined = challenges.merge(
        measures,
        left_on="plate_umpire_id",
        right_on="official_id",
        how="left",
        validate="many_to_one",
    )
    unmatched = int(joined["official_id"].isna().sum())
    print(
        f"Challenges on umpires with fewer than 10 plate games "
        f"(left out): {unmatched}"
    )
    return joined.loc[joined["official_id"].notna()]


def count_rows(frame, split, label, group, kind):
    """Return one row: challenges, overturned and a Wilson 95% range."""
    total = len(frame)
    overturned = int(frame["is_overturned"].sum())
    low, high = wilson_interval(overturned, total)
    return {
        "season": SEASON,
        "split": split,
        "group": group,
        "kind": kind,
        "umpires": frame["official_id"].nunique(),
        "challenges": total,
        "overturned": overturned,
        "share_overturned": overturned / total if total else float("nan"),
        "share_low": low,
        "share_high": high,
        "label": label,
    }


def build_table(challenges):
    """Count challenges by group and kind of original call."""
    rows = []
    for column, (split, groups) in SPLITS.items():
        for group in groups:
            in_group = challenges.loc[challenges[column].eq(group)]
            if in_group.empty:
                continue
            rows.append(count_rows(in_group, split, column, group,
                                   ALL_KINDS))
            for code, kind in KINDS.items():
                rows.append(
                    count_rows(
                        in_group.loc[
                            in_group["original_call_code"].eq(code)
                        ],
                        split,
                        column,
                        group,
                        kind,
                    )
                )
        no_group = challenges.loc[challenges[column].isna()]
        if not no_group.empty:
            rows.append(count_rows(no_group, split, column,
                                   "No birth date", ALL_KINDS))
    table = pd.DataFrame(rows).drop(columns="label")
    overturned_total = table.loc[table["kind"].eq(ALL_KINDS)].groupby(
        ["split", "group"]
    )["overturned"].first()
    strikes = table.loc[table["kind"].eq(KINDS["C"])].set_index(
        ["split", "group"]
    )["overturned"]
    share = (strikes / overturned_total).rename(
        "share_of_overturned_that_were_called_strikes"
    )
    table = table.merge(
        share.reset_index(), on=["split", "group"], how="left"
    )
    return table


def main():
    """Build, print and save the overturned-by-group table."""
    challenges = attach_groups(load_challenges())
    table = build_table(challenges)
    table.to_csv(OUTPUT_PATH, index=False)
    print(f"Saved {OUTPUT_PATH} ({len(table)} rows)")
    show = table.copy()
    for column in ("share_overturned", "share_low", "share_high",
                   "share_of_overturned_that_were_called_strikes"):
        show[column] = (show[column] * 100).round(1)
    print(show.to_string(index=False))


if __name__ == "__main__":
    main()
