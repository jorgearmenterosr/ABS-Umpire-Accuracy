"""Numbers behind the December 2026 briefing for Prof. Williams.

Checks four preliminary statements against the data:
1. ABS came with higher accuracy (reads accuracy_steps_by_season.csv).
2. Younger umpires had fewer challenges overturned (2026).
3. Younger umpires call pitches more accurately (umpire_experience.csv).
4. Support for 3 challenges per team: how often teams ran out of
   challenges in 2026, and what clear misses went against them after.

Run after umpire_experience.py and accuracy_improvement.py.
Writes tables to reports/tables with the prefix briefing_.

Usage:  python src/briefing_numbers.py
"""

import math
from pathlib import Path

import numpy as np
import pandas as pd

from stats_helpers import wilson_interval

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_TABLES = PROJECT_DIR / "data" / "tables"
REPORT_TABLES = PROJECT_DIR / "reports" / "tables"
CHALLENGES_PATH = DATA_TABLES / "challenges_enriched" / "all_seasons.parquet"
PITCHES_PATH = DATA_TABLES / "pitches_graded" / "all_seasons.parquet"
GAMES_PATH = DATA_TABLES / "games" / "all_seasons.parquet"
EXPERIENCE_PATH = REPORT_TABLES / "umpire_experience.csv"
STEPS_PATH = REPORT_TABLES / "accuracy_steps_by_season.csv"

SEASON = 2026
KEYS = ["game_pk", "at_bat_index", "pitch_number"]
BALL_RADIUS_IN = 1.45
CLEAR_MISS_IN = 2.0
CHALLENGES_PER_TEAM = 2


def require(*paths):
    """Stop with a clear message when an input is missing."""
    for path in paths:
        if not path.exists():
            raise FileNotFoundError(f"Required input not found: {path}")


def correlation(x, y):
    """Return Pearson r with a 95% Fisher interval and the sample size."""
    mask = x.notna() & y.notna()
    x, y = x[mask].astype(float), y[mask].astype(float)
    n = len(x)
    r = float(np.corrcoef(x, y)[0, 1])
    half = 1.96 / math.sqrt(n - 3)
    low, high = math.tanh(math.atanh(r) - half), math.tanh(
        math.atanh(r) + half
    )
    return r, low, high, n


def add_rate(table, success, trials, prefix):
    """Add a rate and 95% Wilson interval columns to a table."""
    table[f"{prefix}_rate"] = table[success] / table[trials]
    bounds = [
        wilson_interval(int(s), int(t))
        for s, t in zip(table[success], table[trials])
    ]
    table[f"{prefix}_low"] = [b[0] for b in bounds]
    table[f"{prefix}_high"] = [b[1] for b in bounds]
    return table


def umpires_2026():
    """Return qualifying 2026 umpires with age, experience and tier."""
    umpires = pd.read_csv(EXPERIENCE_PATH)
    return umpires.loc[
        umpires["season"].eq(SEASON) & umpires["qualifies"].astype(bool)
    ].copy()


def challenges_by_umpire(umpires, challenges):
    """Count challenges and overturns against each 2026 plate umpire."""
    per_umpire = (
        challenges.groupby("plate_umpire_id")
        .agg(
            challenges=("is_overturned", "size"),
            overturned=("is_overturned", "sum"),
        )
        .reset_index()
        .rename(columns={"plate_umpire_id": "official_id"})
    )
    merged = umpires.merge(per_umpire, on="official_id", how="left")
    merged[["challenges", "overturned"]] = (
        merged[["challenges", "overturned"]].fillna(0).astype(int)
    )
    merged["overturned_per_game"] = (
        merged["overturned"] / merged["plate_games"]
    )
    merged["overturn_rate"] = merged["overturned"] / merged["challenges"]
    return merged


def statement_two(merged):
    """Overturned challenges by age and experience group, 2026."""
    rows = []
    for column in ("age_group", "experience_group"):
        grouped = (
            merged.dropna(subset=[column])
            .groupby(column)
            .agg(
                umpires=("official_id", "size"),
                plate_games=("plate_games", "sum"),
                challenges=("challenges", "sum"),
                overturned=("overturned", "sum"),
            )
            .reset_index()
            .rename(columns={column: "group"})
        )
        grouped.insert(0, "split", column)
        rows.append(grouped)
    table = pd.concat(rows, ignore_index=True)
    table = add_rate(table, "overturned", "challenges", "overturn")
    table["overturned_per_game"] = (
        table["overturned"] / table["plate_games"]
    )
    table["challenges_per_game"] = (
        table["challenges"] / table["plate_games"]
    )

    print("\nSTATEMENT 2: overturned challenges by group, 2026")
    print(table.round(3).to_string(index=False))
    for measure in ("overturned_per_game", "overturn_rate"):
        for factor in ("age_at_season_start", "years_in_mlb"):
            r, low, high, n = correlation(merged[factor], merged[measure])
            print(
                f"  r({factor}, {measure}) = {r:+.2f} "
                f"(95% CI {low:+.2f} to {high:+.2f}, n={n})"
            )
    r, low, high, n = correlation(
        merged["accuracy"], merged["overturned_per_game"]
    )
    print(
        f"  r(accuracy, overturned_per_game) = {r:+.2f} "
        f"(95% CI {low:+.2f} to {high:+.2f}, n={n})"
    )
    known = merged["age_at_season_start"].notna().sum()
    print(f"  umpires with a known age: {known} of {len(merged)}")
    return table


def statement_three(umpires):
    """Print accuracy by age group, every season, from Owen's table."""
    table = pd.read_csv(REPORT_TABLES / "accuracy_by_age.csv")
    print("\nSTATEMENT 3: accuracy by age group (Owen's table)")
    print(table.round(3).to_string(index=False))
    r, low, high, n = correlation(
        umpires["age_at_season_start"], umpires["aal_pp"]
    )
    print(
        f"  2026 r(age, accuracy above league) = {r:+.2f} "
        f"(95% CI {low:+.2f} to {high:+.2f}, n={n})"
    )


def top_and_bottom(umpires):
    """Return the ten most and ten least accurate 2026 umpires."""
    columns = [
        "rank_in_season",
        "official_name",
        "age_at_season_start",
        "years_in_mlb",
        "plate_games",
        "accuracy",
        "misses_per_game",
        "tier_name",
    ]
    ranked = umpires.sort_values("rank_in_season")
    top = ranked.head(10).assign(group="Top 10")
    bottom = ranked.tail(10).assign(group="Bottom 10")
    table = pd.concat([top, bottom])[["group", *columns]]
    print(f"\nTop 10 and bottom 10, {SEASON} ({len(umpires)} qualifying)")
    print(table.round(4).to_string(index=False))
    for group, rows in table.groupby("group", sort=False):
        ages = rows["age_at_season_start"]
        print(
            f"  {group}: mean years in MLB "
            f"{rows['years_in_mlb'].mean():.1f}, mean age "
            f"{ages.mean():.1f} ({ages.notna().sum()} of 10 known)"
        )
    return table


def load_pitches():
    """Return 2026 called pitches with keys, half-inning and grade."""
    pitches = pd.read_parquet(
        PITCHES_PATH,
        columns=[
            *KEYS,
            "season",
            "half_inning",
            "inning",
            "original_call_code",
            "is_strike_zone",
            "is_call_correct",
            "is_challenged",
            "distance_from_edge_in",
        ],
        filters=[("season", "=", SEASON)],
    )
    pitches = pitches.loc[
        pitches["original_call_code"].isin(["B", "C"])
        & pitches["is_call_correct"].notna()
    ].copy()
    wrong = ~pitches["is_call_correct"].astype(bool)
    clear = (
        pitches["distance_from_edge_in"] - BALL_RADIUS_IN
    ).abs().ge(CLEAR_MISS_IN)
    pitches["clear_miss"] = wrong & clear
    pitches["wrong"] = wrong
    # A false strike hurts the batting side; a false ball hurts the
    # fielding side.
    batting = np.where(pitches["half_inning"].eq("top"), "away", "home")
    fielding = np.where(batting == "away", "home", "away")
    pitches["hurt_side"] = np.where(
        pitches["original_call_code"].eq("C"), batting, fielding
    )
    return pitches


def statement_four(challenges):
    """How often teams ran out of challenges and what followed."""
    games = pd.read_parquet(
        GAMES_PATH, columns=["game_pk", "season", "status"]
    )
    played = games.loc[
        games["season"].eq(SEASON)
        & games["status"].isin(["Final", "Completed Early"]),
        "game_pk",
    ].nunique()
    team_games = played * 2

    failed = challenges.loc[~challenges["is_overturned"]].sort_values(KEYS)
    failed["failed_number"] = (
        failed.groupby(["game_pk", "challenger_side"]).cumcount() + 1
    )
    out = failed.loc[failed["failed_number"].eq(CHALLENGES_PER_TEAM)]
    out = out[["game_pk", "challenger_side", "at_bat_index",
               "pitch_number", "inning"]].rename(
        columns={
            "challenger_side": "side",
            "at_bat_index": "out_at_bat",
            "pitch_number": "out_pitch",
            "inning": "out_inning",
        }
    )

    pitches = load_pitches()
    after = pitches.merge(
        out,
        left_on=["game_pk", "hurt_side"],
        right_on=["game_pk", "side"],
        how="inner",
    )
    later = (after["at_bat_index"] > after["out_at_bat"]) | (
        after["at_bat_index"].eq(after["out_at_bat"])
        & (after["pitch_number"] > after["out_pitch"])
    )
    after = after.loc[later]
    per_team = (
        after.groupby(["game_pk", "side"])
        .agg(
            wrong_after=("wrong", "sum"),
            clear_after=("clear_miss", "sum"),
        )
        .reindex(
            pd.MultiIndex.from_frame(out[["game_pk", "side"]]),
            fill_value=0,
        )
    )

    ran_out = len(out)
    with_clear = int(per_team["clear_after"].gt(0).sum())
    clear_total = int(per_team["clear_after"].sum())
    wrong_total = int(per_team["wrong_after"].sum())
    clear_all = int(pitches["clear_miss"].sum())
    clear_challenged = int(
        (pitches["clear_miss"] & pitches["is_challenged"].fillna(False)
         .astype(bool)).sum()
    )
    late = int(out["out_inning"].ge(7).sum())
    summary = pd.DataFrame(
        [
            ("games played", played),
            ("team-games", team_games),
            ("team-games that ran out of challenges", ran_out),
            ("share of team-games that ran out", ran_out / team_games),
            ("ran out in the 7th inning or later", late),
            ("wrong calls against a team after it ran out", wrong_total),
            ("clear misses against a team after it ran out", clear_total),
            ("team-games with 1+ clear miss after running out",
             with_clear),
            ("share of games with such a team-game",
             per_team.loc[per_team["clear_after"].gt(0)]
             .index.get_level_values(0).nunique() / played),
            ("clear misses in 2026 (all)", clear_all),
            ("clear misses that were challenged", clear_challenged),
            ("share of clear misses never challenged",
             1 - clear_challenged / clear_all),
            ("challenges per team-game", len(challenges) / team_games),
            ("overturned per game", challenges["is_overturned"].sum()
             / played),
        ],
        columns=["measure", "value"],
    )
    print("\nSTATEMENT 4: running out of challenges, 2026")
    print(summary.to_string(index=False))
    print("  inning teams ran out:")
    print(out["out_inning"].clip(upper=10).value_counts().sort_index()
          .to_string())
    return summary


def main():
    """Print and save every number the briefing uses."""
    require(CHALLENGES_PATH, PITCHES_PATH, GAMES_PATH, EXPERIENCE_PATH,
            STEPS_PATH)
    print("STATEMENT 1: league accuracy by season (each on its own zone)")
    print(pd.read_csv(STEPS_PATH).round(4).to_string(index=False))

    challenges = pd.read_parquet(CHALLENGES_PATH)
    challenges["is_overturned"] = challenges["is_overturned"].astype(bool)
    umpires = umpires_2026()
    merged = challenges_by_umpire(umpires, challenges)

    tables = {
        "briefing_overturned_by_group.csv": statement_two(merged),
        "briefing_top_bottom_2026.csv": top_and_bottom(umpires),
        "briefing_running_out.csv": statement_four(challenges),
        "briefing_umpire_challenges_2026.csv": merged,
    }
    statement_three(umpires)
    for name, table in tables.items():
        table.to_csv(REPORT_TABLES / name, index=False)
        print(f"saved reports/tables/{name}")


if __name__ == "__main__":
    main()
