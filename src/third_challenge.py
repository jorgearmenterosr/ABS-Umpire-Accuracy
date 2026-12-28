"""What a third ABS challenge for each team would add.

Prof. Williams asked: challenges took missed calls from 10.0 to 7.6 a
game in 2026. If each team had three challenges instead of two, how
much more would accuracy improve?

The forecast replays the 2026 regular season call by call.

1. For every called pitch, find the team the call went against (the
   batting team on a called strike, the fielding team on a called ball)
   and the challenges that team had left before the pitch.
2. Work out how likely a team was to challenge a call like it. The
   model looks at: right or wrong and by how much, called ball or
   called strike, the inning, the count, and whether the team had one
   challenge left or two. It is fitted on every call made while the
   team still had a challenge.
3. Replay every game with two challenges. The replay has to give back
   the real season, and challenge_replay_check_2026.csv shows it does.
4. Replay every game with three challenges, in four cases:
   - same play: teams change nothing. The third challenge matters only
     once two are lost, and it is used like a last challenge.
   - same habits: with three or two left, teams act like the 2026 teams
     that had two left. With one left, like those that had one left.
   - freer: as above, but with three left teams are freer again, by the
     same step that separates one left from two left in 2026.
   - minor-league test: challenges rise by the share seen when MLB
     tested three challenges against two in the minor leagues (5.8
     against 3.9 a game, MLB.com).

Rules used: a challenge of a wrong call fixes it and the team keeps the
challenge; a challenge of a right call loses it; a team with none left
gets one in each extra inning.

Tables (reports/tables)
- wrong_calls_by_challenges_left_2026.csv: what happened to every wrong
  call and every clear miss, by the challenges the team had left.
- ran_out_of_challenges_2026.csv: teams that lost both challenges, and
  the wrong calls after that, counted two ways.
- challenge_rate_by_challenges_left_2026.csv: how often a call was
  challenged with two left and with one left, by inning.
- challenge_model_2026.csv: the terms of the model.
- challenge_replay_check_2026.csv: the real season beside its replay.
- third_challenge_forecast.csv: every case, with missed calls a game
  and the share of final calls right.
- third_challenge_by_age.csv: the forecast by age of the plate umpire.
- third_challenge_checks.csv: the forecast worked out other ways.

Figures (reports/figures)
- wrong_calls_by_challenges_left.png
- challenge_rate_by_challenges_left.png
- third_challenge_forecast.png
- slide_third_challenge.png, slide_third_challenge_by_age.png

Run from the project folder:  python src/third_challenge.py
"""

from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.patches import Patch

import plot_style
import slide_tables
import umpire_experience
import umpire_tiers
from miss_distance import BIG_IN
from umpire_experience import AGE_GROUPS, BOOTSTRAP_REPS, BOOTSTRAP_SEED
from umpire_profiles import LINE_IN

PROJECT_DIR = plot_style.PROJECT_DIR
TABLES_DIR = PROJECT_DIR / "data" / "tables"
SEASON = 2026
PITCH_KEYS = ["game_pk", "at_bat_index", "pitch_number"]
TEAM_GAME = ["game_pk", "team_id"]
CALLED_STRIKE = "C"
# Challenges a team starts a game with: the rule of 2026 and the rule
# asked about.
TWO = 2
THREE = 3
FIRST_EXTRA_INNING = 10
# Counts before the pitch on which the call ends the at-bat.
STRIKES_FOR_STRIKEOUT = 2
BALLS_FOR_WALK = 3
# The parts of a game: each name and its last inning.
PHASES = {"1 to 3": 3, "4 to 6": 6, "7 and 8": 8, "9 and later": None}
LATE_INNING = 7
# How far the pitch was from the line that decides the call: each name
# and the distance, in inches, where the next one starts.
DISTANCES = {
    "under 0.5 in": 0.5,
    "0.5 to 1 in": 1.0,
    "1 to 1.5 in": 1.5,
    "1.5 to 2 in": 2.0,
    "2 to 3 in": 3.0,
    "3 in or more": None,
}
CLOSE_IN = 1.0
# MLB's minor-league tests before 2025: challenges a game with three
# challenges for each team and with two. Source: MLB.com, "Everything
# you need to know about the new ABS Challenge System".
TEST_WITH_THREE = 5.8
TEST_WITH_TWO = 3.9
# Seconds one challenge took in 2025 spring training (same page).
SECONDS_A_CHALLENGE = 13.8
# In MLB's fan surveys most fans wanted this many challenges a game or
# fewer (same page). It is why MLB chose two challenges.
FAN_LIMIT = 4
# The months used to fit the model again on half a season.
FIRST_LATE_MONTH = 7
NEWTON_STEPS = 200
SMALLEST_STEP = 1e-8
FLAT = 1e-8
TINY = 1e-9
RIDGE = 1e-6
ODDS_SEARCH = (1.0, 8.0)
SEARCH_STEPS = 40
REAL = "Two challenges (2026)"
NONE = "No challenges"
SAME_PLAY = "Three: same play"
SAME_HABITS = "Three: same habits"
FREER = "Three: freer"
MINOR_TEST = "Three: as in the minor-league test"
CASES = {
    SAME_PLAY: (
        "Teams change nothing. The third challenge only matters once "
        "two are lost, and it is used like a last challenge."
    ),
    SAME_HABITS: (
        "With three or two left, teams act like 2026 teams with two "
        "left. With one left, like 2026 teams with one left."
    ),
    FREER: (
        "Same habits, and with three left teams are freer again by the "
        "step between one left and two left in 2026."
    ),
    MINOR_TEST: (
        "Challenges rise by the share seen in MLB's minor-league tests "
        "of three challenges against two."
    ),
}
SLIDE_WIDTH = 12.5
FORECAST_COLUMNS = [
    ("Case", 0.0, "left"),
    ("Challenges\na game", 0.5, "right"),
    ("Calls fixed\na game", 0.66, "right"),
    ("Missed calls\na game", 0.83, "right"),
    ("Final calls\nright", 1.0, "right"),
]
AGE_COLUMNS = [
    ("Age of the plate umpire", 0.0, "left"),
    ("Umpires", 0.3, "right"),
    ("No\nchallenges", 0.44, "right"),
    ("Two challenges\n(2026)", 0.6, "right"),
    ("Three:\nsame play", 0.73, "right"),
    ("Three:\nsame habits", 0.86, "right"),
    ("Three: minor-\nleague test", 1.0, "right"),
]


def band(values: pd.Series, groups: dict) -> pd.Series:
    """Put each value in its group. A group starts at the last one's end."""
    ends = [end for end in groups.values() if end is not None]
    return pd.cut(
        values,
        bins=[-np.inf, *ends, np.inf],
        labels=list(groups),
        right=False,
    )


def counts_before() -> pd.DataFrame:
    """Return the balls and strikes before every pitch of the season."""
    pitches = pd.read_parquet(
        TABLES_DIR / "pitches" / f"season={SEASON}" / "part.parquet",
        columns=[*PITCH_KEYS, "balls_after", "strikes_after"],
    ).sort_values(PITCH_KEYS)
    earlier = (
        pitches.groupby(PITCH_KEYS[:2])[["balls_after", "strikes_after"]]
        .shift(1)
        .fillna(0)
        .astype(int)
    )
    pitches["balls_before"] = earlier["balls_after"].clip(upper=BALLS_FOR_WALK)
    pitches["strikes_before"] = earlier["strikes_after"].clip(
        upper=STRIKES_FOR_STRIKEOUT
    )
    return pitches[[*PITCH_KEYS, "balls_before", "strikes_before"]]


def load_calls() -> pd.DataFrame:
    """Return every called pitch of the season, ready for the replay.

    team_id is the team the call went against: only that team has a
    reason to challenge it. left is the number of challenges that team
    had before the pitch. The rows are in the order the calls were made,
    one team and one game after the other.
    """
    calls = pd.read_parquet(
        TABLES_DIR / "pitches_graded" / "all_seasons.parquet",
        columns=[
            "season",
            *PITCH_KEYS,
            "game_date",
            "inning",
            "half_inning",
            "original_call_code",
            "is_call_correct",
            "distance_from_edge_in",
            "is_challenged",
            "is_overturned",
        ],
    )
    calls = calls[
        (calls["season"] == SEASON) & calls["is_call_correct"].notna()
    ]
    left = pd.read_parquet(
        TABLES_DIR
        / "challenges_remaining"
        / f"season={SEASON}"
        / "part.parquet",
        columns=[*PITCH_KEYS, "challenges_left_home", "challenges_left_away"],
    )
    games = pd.read_parquet(
        TABLES_DIR / "games" / "all_seasons.parquet",
        columns=["game_pk", "home_team_id", "away_team_id", "plate_umpire_id"],
    ).drop_duplicates("game_pk")
    calls = (
        calls.merge(left, on=PITCH_KEYS, how="left", validate="one_to_one")
        .merge(counts_before(), on=PITCH_KEYS, how="left")
        .merge(games, on="game_pk", how="left", validate="many_to_one")
    )
    strike = calls["original_call_code"].eq(CALLED_STRIKE)
    home_bats = calls["half_inning"].ne("top")
    # A called strike goes against the batting team, a called ball
    # against the fielding team.
    against_home = strike.eq(home_bats)
    calls["team_id"] = calls["home_team_id"].where(
        against_home, calls["away_team_id"]
    )
    calls["left"] = calls["challenges_left_home"].where(
        against_home, calls["challenges_left_away"]
    )
    calls["official_id"] = calls["plate_umpire_id"]
    calls["wrong"] = ~calls["is_call_correct"].astype(bool)
    calls["from_line_in"] = (calls["distance_from_edge_in"] - LINE_IN).abs()
    calls["clear_miss"] = calls["wrong"] & (calls["from_line_in"] >= BIG_IN)
    calls["challenged"] = calls["is_challenged"].eq(True)
    calls["fixed"] = calls["challenged"] & calls["is_overturned"].eq(True)
    calls["called_ball"] = ~strike
    calls["ends_at_bat"] = (
        strike & (calls["strikes_before"] == STRIKES_FOR_STRIKEOUT)
    ) | (~strike & (calls["balls_before"] == BALLS_FOR_WALK))
    # PHASES gives the last inning of each part, band() wants the first
    # value of the next group, so count the innings from 0.
    calls["phase"] = band(calls["inning"] - 1, PHASES)
    calls["distance"] = band(calls["from_line_in"], DISTANCES)
    calls["month"] = pd.to_datetime(calls["game_date"]).dt.month
    order = [*TEAM_GAME, "at_bat_index", "pitch_number"]
    return calls.sort_values(order).reset_index(drop=True)


def load_challenges() -> pd.DataFrame:
    """Return the season's challenges in the order they were made."""
    challenges = pd.read_parquet(
        TABLES_DIR / "challenges_enriched" / "all_seasons.parquet",
        columns=[
            "season",
            *PITCH_KEYS,
            "inning",
            "challenge_team_id",
            "is_overturned",
        ],
    )
    challenges = challenges[challenges["season"] == SEASON]
    challenges = challenges.rename(columns={"challenge_team_id": "team_id"})
    return challenges.sort_values(PITCH_KEYS).reset_index(drop=True)


def pool_table(calls: pd.DataFrame) -> pd.DataFrame:
    """Say what happened to every wrong call, by challenges left."""
    rows = []
    pools = {
        "all wrong calls": calls[calls["wrong"]],
        f"clear misses ({BIG_IN:g} in or more)": calls[calls["clear_miss"]],
    }
    for name, pool in pools.items():
        unchallenged = pool[~pool["challenged"]]
        row = {
            "calls": name,
            "total": len(pool),
            "challenged": int(pool["challenged"].sum()),
        }
        for left in (TWO, 1, 0):
            count = int((unchallenged["left"] == left).sum())
            row[f"not_challenged_{left}_left"] = count
            row[f"share_not_challenged_{left}_left"] = count / len(pool)
        row["share_challenged"] = row["challenged"] / len(pool)
        row["share_never_challenged"] = len(unchallenged) / len(pool)
        rows.append(row)
    return pd.DataFrame(rows)


def second_lost(challenges: pd.DataFrame) -> pd.DataFrame:
    """Return, for each team and game, when it lost its second challenge."""
    lost = challenges[~challenges["is_overturned"].eq(True)].copy()
    lost["number"] = lost.groupby(TEAM_GAME).cumcount() + 1
    second = lost[lost["number"] == TWO]
    return second[
        [*TEAM_GAME, "at_bat_index", "pitch_number", "inning"]
    ].rename(
        columns={
            "at_bat_index": "lost_at_bat",
            "pitch_number": "lost_pitch",
            "inning": "lost_inning",
        }
    )


def after_count(calls: pd.DataFrame) -> dict:
    """Count the wrong calls and clear misses in a set of calls."""
    clear = calls[calls["clear_miss"]]
    games = calls["game_pk"].nunique()
    return {
        "called_pitches": len(calls),
        "wrong_calls": int(calls["wrong"].sum()),
        "clear_misses": len(clear),
        "team_games_with_a_clear_miss": clear.groupby(TEAM_GAME).ngroups,
        "games_with_a_clear_miss": clear["game_pk"].nunique(),
        "games_with_such_calls": games,
    }


def ran_out_table(
    calls: pd.DataFrame, challenges: pd.DataFrame
) -> pd.DataFrame:
    """Count the calls a team could not challenge, in two ways.

    The first way counts every call after a team lost its second
    challenge. The second way leaves out the calls in extra innings
    where the team had been given a challenge again, so it is the true
    count of calls with no challenge left.
    """
    second = second_lost(challenges)
    marked = calls.merge(second, on=TEAM_GAME, how="left")
    later = (marked["at_bat_index"] > marked["lost_at_bat"]) | (
        (marked["at_bat_index"] == marked["lost_at_bat"])
        & (marked["pitch_number"] > marked["lost_pitch"])
    )
    team_games = calls.groupby(TEAM_GAME).ngroups
    games = calls["game_pk"].nunique()
    rows = []
    ways = {
        "after the second lost challenge": marked[later],
        "with no challenge left": calls[calls["left"] == 0],
    }
    for name, part in ways.items():
        row = {"counted": name, **after_count(part)}
        row["share_of_games_with_a_clear_miss"] = (
            row["games_with_a_clear_miss"] / games
        )
        row["not_challenged_clear_misses"] = int(
            (part["clear_miss"] & ~part["challenged"]).sum()
        )
        rows.append(row)
    table = pd.DataFrame(rows).drop(columns="games_with_such_calls")
    table["team_games_that_lost_two"] = len(second)
    table["share_of_team_games"] = len(second) / team_games
    table["lost_the_second_in_the_7th_or_later"] = int(
        (second["lost_inning"] >= LATE_INNING).sum()
    )
    return table


def rate_table(calls: pd.DataFrame) -> pd.DataFrame:
    """Return the share of calls challenged, by inning and challenges left."""
    open_calls = calls[calls["left"] >= 1]
    close = open_calls["from_line_in"] < CLOSE_IN
    kinds = {
        "wrong calls": open_calls[open_calls["wrong"]],
        f"right calls within {CLOSE_IN:g} in of the line": open_calls[
            ~open_calls["wrong"] & close
        ],
        "all right calls": open_calls[~open_calls["wrong"]],
    }
    parts = []
    for name, part in kinds.items():
        by_phase = part.groupby(["phase", "left"], observed=True)["challenged"]
        table = by_phase.agg(calls="size", challenged="sum").reset_index()
        whole = part.groupby("left")["challenged"]
        every = whole.agg(calls="size", challenged="sum").reset_index()
        every["phase"] = "all innings"
        table = pd.concat([table, every], ignore_index=True)
        table.insert(0, "kind", name)
        parts.append(table)
    rates = pd.concat(parts, ignore_index=True)
    rates["share_challenged"] = rates["challenged"] / rates["calls"]
    return rates


def model_columns(calls: pd.DataFrame, one_left: np.ndarray) -> pd.DataFrame:
    """Return the model's columns for each call.

    one_left says, call by call, whether the team is taken to have one
    challenge left (1) or two (0).
    """
    wrong = calls["wrong"].to_numpy(dtype=float)
    ball = calls["called_ball"].to_numpy(dtype=float)
    ends = calls["ends_at_bat"].to_numpy(dtype=float)
    columns = {"base": np.ones(len(calls))}
    names = list(DISTANCES)
    for is_wrong, words in (
        (0.0, "right, {} from the line"),
        (1.0, "wrong by {}"),
    ):
        for name in names:
            if is_wrong == 0 and name == names[0]:
                continue
            here = (calls["distance"] == name).to_numpy(dtype=float)
            columns[words.format(name)] = here * (wrong == is_wrong)
    columns["one challenge left"] = one_left
    columns["one left and wrong"] = one_left * wrong
    for name in list(PHASES)[1:]:
        here = (calls["phase"] == name).to_numpy(dtype=float)
        columns[f"innings {name}"] = here
        columns[f"innings {name} and one left"] = here * one_left
        columns[f"innings {name} and wrong"] = here * wrong
    columns["called ball"] = ball
    columns["called ball and wrong"] = ball * wrong
    for balls in range(1, BALLS_FOR_WALK + 1):
        columns[f"balls before the pitch: {balls}"] = (
            calls["balls_before"] == balls
        ).to_numpy(dtype=float)
    for strikes in range(1, STRIKES_FOR_STRIKEOUT + 1):
        columns[f"strikes before the pitch: {strikes}"] = (
            calls["strikes_before"] == strikes
        ).to_numpy(dtype=float)
    columns["call ends the at-bat"] = ends
    columns["ends the at-bat and wrong"] = ends * wrong
    return pd.DataFrame(columns)


def chance_from(score: np.ndarray) -> np.ndarray:
    """Turn the model's score into a chance between 0 and 1."""
    return 1 / (1 + np.exp(-np.clip(score, -30, 30)))


def fit_model(columns: np.ndarray, hits: np.ndarray) -> np.ndarray:
    """Fit the weights of a logistic model by Newton's method.

    Each step is halved until the fit no longer gets worse, so the
    search cannot run away.
    """

    def fit_of(weights: np.ndarray) -> float:
        score = np.clip(columns @ weights, -30, 30)
        return float((hits * score - np.logaddexp(0, score)).sum())

    weights = np.zeros(columns.shape[1])
    weights[0] = np.log(hits.mean() / (1 - hits.mean()))
    best = fit_of(weights)
    for _ in range(NEWTON_STEPS):
        chance = chance_from(columns @ weights)
        slope = columns.T @ (hits - chance)
        spread = chance * (1 - chance)
        curve = columns.T @ (columns * spread[:, None])
        change = np.linalg.solve(curve + RIDGE * np.eye(len(weights)), slope)
        size = 1.0
        trial, new = weights, best
        while size > SMALLEST_STEP:
            trial = weights + size * change
            new = fit_of(trial)
            if new >= best:
                break
            size /= 2
        weights = trial
        if new - best < FLAT:
            break
        best = new
    return weights


def fitted_weights(
    calls: pd.DataFrame, use: pd.Series | None = None
) -> pd.Series:
    """Fit the model on the calls a team could challenge."""
    open_calls = calls["left"] >= 1
    if use is not None:
        open_calls &= use
    part = calls[open_calls]
    one_left = (part["left"] == 1).to_numpy(dtype=float)
    columns = model_columns(part, one_left)
    hits = part["challenged"].to_numpy(dtype=float)
    weights = fit_model(columns.to_numpy(), hits)
    return pd.Series(weights, index=columns.columns)


def model_table(weights: pd.Series) -> pd.DataFrame:
    """Return the model's terms. odds_times is how a term moves the odds."""
    return pd.DataFrame(
        {
            "term": weights.index,
            "weight": weights.to_numpy(),
            "odds_times": np.exp(weights.to_numpy()),
        }
    )


def chances(
    calls: pd.DataFrame, weights: pd.Series, one_left: bool
) -> np.ndarray:
    """Return the chance that each call is challenged, by challenges left."""
    flag = np.full(len(calls), float(one_left))
    return chance_from(
        model_columns(calls, flag).to_numpy() @ weights.to_numpy()
    )


def with_odds_times(
    chance: np.ndarray, factor: np.ndarray | float
) -> np.ndarray:
    """Return a chance after its odds are multiplied by a factor."""
    return factor * chance / (1 - chance + factor * chance)


@dataclass
class Grids:
    """Every team's calls in a game, laid out side by side.

    One row is one team in one game. One column is one call that went
    against that team, in the order the calls were made. wrong, real and
    new_extra are grids of that shape: 1 where the call was wrong, where
    there is a call at all, and on the first call of an extra inning.
    """

    row: np.ndarray
    column: np.ndarray
    shape: tuple[int, int]
    wrong: np.ndarray
    real: np.ndarray
    new_extra: np.ndarray

    def spread(self, values: np.ndarray) -> np.ndarray:
        """Lay one value a call out on the grid."""
        return on_grid(self.row, self.column, self.shape, values)

    def gather(self, grid: np.ndarray) -> np.ndarray:
        """Read the grid back as one value a call."""
        return grid[self.row, self.column]


def on_grid(
    row: np.ndarray, column: np.ndarray, shape: tuple, values: np.ndarray
) -> np.ndarray:
    """Put each value at its row and column. Empty places hold 0."""
    grid = np.zeros(shape)
    grid[row, column] = values
    return grid


def lay_out(calls: pd.DataFrame) -> Grids:
    """Lay the calls out for the replay. They must be in playing order."""
    by_team_game = calls.groupby(TEAM_GAME, sort=False)
    row = by_team_game.ngroup().to_numpy()
    column = by_team_game.cumcount().to_numpy()
    shape = (int(row.max()) + 1, int(column.max()) + 1)
    earlier = by_team_game["inning"].shift(1).fillna(0)
    # A team with none left gets a challenge when an extra inning starts.
    new_extra = (calls["inning"] >= FIRST_EXTRA_INNING) & (
        calls["inning"] > earlier
    )
    return Grids(
        row=row,
        column=column,
        shape=shape,
        wrong=on_grid(
            row, column, shape, calls["wrong"].to_numpy(dtype=float)
        ),
        real=on_grid(row, column, shape, np.ones(len(calls))),
        new_extra=on_grid(row, column, shape, new_extra.to_numpy(dtype=float)),
    )


def replay(
    grids: Grids, chance_by_left: dict[int, np.ndarray], extra: bool = True
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Play every game again and return what to expect on each call.

    chance_by_left[n] is, call by call, the chance that the team
    challenges when it has n challenges left. The highest n is the
    number a team starts with. A challenge of a wrong call fixes it and
    is kept; a challenge of a right call is lost.

    Returns the chance that each call is challenged, the chance that the
    team has none left at each call, and the chance of each number left
    at the end of the game. With extra set to False no challenge is
    given back in extra innings, so the last result says how many teams
    lost every challenge they started with.
    """
    start = max(chance_by_left)
    teams, length = grids.shape
    state = np.zeros((teams, start + 1))
    state[:, start] = 1.0
    challenged = np.zeros(grids.shape)
    none_left = np.zeros(grids.shape)
    for step in range(length):
        if extra:
            given = grids.new_extra[:, step] > 0
            state[given, 1] += state[given, 0]
            state[given, 0] = 0.0
        real = grids.real[:, step]
        right = (1 - grids.wrong[:, step]) * real
        none_left[:, step] = state[:, 0] * real
        lost = np.zeros(state.shape)
        for left in range(1, start + 1):
            tries = state[:, left] * chance_by_left[left][:, step] * real
            challenged[:, step] += tries
            lost[:, left] = tries * right
        state[:, 1:] -= lost[:, 1:]
        state[:, :-1] += lost[:, 1:]
    return challenged, none_left, state


def case_chances(
    grids: Grids, calls: pd.DataFrame, weights: pd.Series
) -> dict[str, dict[int, np.ndarray]]:
    """Return the chances each case uses, by challenges left."""
    one = chances(calls, weights, one_left=True)
    two = chances(calls, weights, one_left=False)
    step = (two / (1 - two)) / (one / (1 - one))
    one_grid, two_grid = grids.spread(one), grids.spread(two)
    return {
        REAL: {1: one_grid, TWO: two_grid},
        SAME_PLAY: {1: one_grid, TWO: one_grid, THREE: two_grid},
        SAME_HABITS: {1: one_grid, TWO: two_grid, THREE: two_grid},
        FREER: {
            1: one_grid,
            TWO: two_grid,
            THREE: grids.spread(with_odds_times(two, step)),
        },
    }


def minor_test_chances(
    grids: Grids, habits: dict[int, np.ndarray], now: float
) -> tuple[dict[int, np.ndarray], float]:
    """Find the case where challenges rise as in the minor-league test.

    The odds of every challenge are multiplied by one factor, searched
    for until the season's challenges are up by the share seen in the
    test. Returns the chances and the factor.
    """
    target = now * TEST_WITH_THREE / TEST_WITH_TWO
    low, high = ODDS_SEARCH
    scaled = habits
    factor = low
    for _ in range(SEARCH_STEPS):
        factor = (low + high) / 2
        scaled = {
            left: with_odds_times(chance, factor)
            for left, chance in habits.items()
        }
        if replay(grids, scaled)[0].sum() < target:
            low = factor
        else:
            high = factor
    return scaled, factor


def replay_cases(
    grids: Grids, calls: pd.DataFrame, weights: pd.Series, test: bool = True
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Replay every case.

    Returns one table with a row a call (the chance that the call is
    challenged and the chance that the team has none left, in every
    case) and one with a row a case (teams that lost every challenge).
    """
    cases = case_chances(grids, calls, weights)
    factor = np.nan
    if test:
        now = replay(grids, cases[REAL])[0].sum()
        cases[MINOR_TEST], factor = minor_test_chances(
            grids, cases[SAME_HABITS], now
        )
    by_call = calls[["game_pk", "team_id", "official_id", "wrong"]].copy()
    rows = []
    for name, chance_by_left in cases.items():
        challenged, none_left, _ = replay(grids, chance_by_left)
        by_call[name] = grids.gather(challenged)
        by_call[f"none left, {name}"] = grids.gather(none_left)
        at_end = replay(grids, chance_by_left, extra=False)[2]
        rows.append(
            {
                "case": name,
                "team_games_that_lost_all": at_end[:, 0].sum(),
                "odds_times": factor if name == MINOR_TEST else 1.0,
            }
        )
    return by_call, pd.DataFrame(rows)


def real_season(calls: pd.DataFrame, challenges: pd.DataFrame) -> dict:
    """Return the real numbers of the season the replay has to match."""
    wrong = int(calls["wrong"].sum())
    # A reversed call that we grade as right counts as one more miss.
    spoiled = int((calls["fixed"] & ~calls["wrong"]).sum())
    fixed = int((calls["fixed"] & calls["wrong"]).sum()) - spoiled
    a_game = calls.groupby("game_pk")["challenged"].sum()
    return {
        "few_challenges": float((a_game <= FAN_LIMIT).mean()),
        "games": calls["game_pk"].nunique(),
        "team_games": calls.groupby(TEAM_GAME).ngroups,
        "called": len(calls),
        "wrong": wrong,
        "challenges": int(calls["challenged"].sum()),
        "challenged_wrong": int((calls["challenged"] & calls["wrong"]).sum()),
        "challenged_right": int((calls["challenged"] & ~calls["wrong"]).sum()),
        "fixed": fixed,
        "wrong_none_left": int((calls["wrong"] & (calls["left"] == 0)).sum()),
        "lost_two": len(second_lost(challenges)),
    }


def check_table(
    by_call: pd.DataFrame, lost: pd.DataFrame, real: dict
) -> pd.DataFrame:
    """Set the real season beside its replay with two challenges."""
    wrong = by_call["wrong"]
    tries = by_call[REAL]
    replayed = {
        "challenges": tries.sum(),
        "challenges of wrong calls (fixed)": (tries * wrong).sum(),
        "challenges of right calls (lost)": (tries * ~wrong).sum(),
        "wrong calls with no challenge left": (
            by_call[f"none left, {REAL}"] * wrong
        ).sum(),
        "team-games that lost both challenges": lost.set_index("case").loc[
            REAL, "team_games_that_lost_all"
        ],
    }
    seen = {
        "challenges": real["challenges"],
        "challenges of wrong calls (fixed)": real["challenged_wrong"],
        "challenges of right calls (lost)": real["challenged_right"],
        "wrong calls with no challenge left": real["wrong_none_left"],
        "team-games that lost both challenges": real["lost_two"],
    }
    table = pd.DataFrame(
        {"measure": list(seen), "real_2026": list(seen.values())}
    )
    table["replay_with_two"] = table["measure"].map(replayed)
    table["replay_against_real"] = (
        table["replay_with_two"] / table["real_2026"] - 1
    )
    return table


def extra_by_game(by_call: pd.DataFrame, value: str = "fixed") -> pd.DataFrame:
    """Return, game by game, what each case adds to the replay with two.

    value is "fixed" for wrong calls fixed, "lost" for challenges lost
    and "challenges" for all challenges.
    """
    weight = {
        "fixed": by_call["wrong"].astype(float),
        "lost": (~by_call["wrong"]).astype(float),
        "challenges": 1.0,
    }[value]
    extra = pd.DataFrame(
        {
            name: (by_call[name] - by_call[REAL]) * weight
            for name in CASES
            if name in by_call
        }
    )
    return extra.groupby(by_call["game_pk"]).sum()


def mean_range(by_game: pd.Series) -> tuple[float, float]:
    """Return the 95% range of a mean a game, from resampled games."""
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    values = by_game.to_numpy()
    picks = rng.integers(0, len(values), size=(BOOTSTRAP_REPS, len(values)))
    means = values[picks].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def season_row(name: str, real: dict, more: dict) -> dict:
    """Return one row of the forecast: the real season plus what is added."""
    games = real["games"]
    challenges = real["challenges"] / games + more["challenges"]
    fixed = real["fixed"] / games + more["fixed"]
    missed = real["wrong"] / games - fixed
    return {
        "case": name,
        "challenges_per_game": challenges,
        "calls_fixed_per_game": fixed,
        "challenges_lost_per_game": challenges - fixed,
        "share_of_challenges_won": fixed / challenges
        if challenges > TINY
        else np.nan,
        "missed_calls_per_game": missed,
        "final_calls_right": 1 - missed * games / real["called"],
        "extra_fixed_per_game": more["fixed"],
        "extra_challenges_per_game": more["challenges"],
        "extra_seconds_per_game": more["challenges"] * SECONDS_A_CHALLENGE,
    }


def forecast_table(
    by_call: pd.DataFrame, lost: pd.DataFrame, real: dict
) -> pd.DataFrame:
    """Return every case: missed calls a game and final calls right."""
    games, team_games = real["games"], real["team_games"]
    nothing = {"fixed": 0.0, "challenges": 0.0}
    no_challenges = {
        "fixed": -real["fixed"] / games,
        "challenges": -real["challenges"] / games,
    }
    rows = [
        season_row(NONE, real, no_challenges),
        season_row(REAL, real, nothing),
    ]
    rows[0]["what_it_assumes"] = (
        "The umpires' own calls, before any challenge."
    )
    rows[1]["what_it_assumes"] = "The real 2026 season."
    rows[1]["team_games_out_of_challenges"] = real["lost_two"] / team_games
    rows[1][f"games_with_{FAN_LIMIT}_or_fewer_challenges"] = real[
        "few_challenges"
    ]
    rows[1]["wrong_calls_none_left_per_game"] = real["wrong_none_left"] / games
    fixed = extra_by_game(by_call, "fixed")
    tries = extra_by_game(by_call, "challenges")
    lost_all = lost.set_index("case")["team_games_that_lost_all"]
    none_now = (by_call[f"none left, {REAL}"] * by_call["wrong"]).sum()
    for name in fixed.columns:
        more = {"fixed": fixed[name].mean(), "challenges": tries[name].mean()}
        row = season_row(name, real, more)
        row["what_it_assumes"] = CASES[name]
        low, high = mean_range(fixed[name])
        row["extra_fixed_low"], row["extra_fixed_high"] = low, high
        row["team_games_out_of_challenges"] = (
            real["lost_two"] + lost_all[name] - lost_all[REAL]
        ) / team_games
        none_then = (by_call[f"none left, {name}"] * by_call["wrong"]).sum()
        row["wrong_calls_none_left_per_game"] = (
            real["wrong_none_left"] + none_then - none_now
        ) / games
        rows.append(row)
    table = pd.DataFrame(rows)
    now = table.set_index("case").loc[REAL, "missed_calls_per_game"]
    table["cut_in_missed_calls"] = 1 - table["missed_calls_per_game"] / now
    return table


def umpire_ages() -> pd.DataFrame:
    """Return the age group of every umpire who qualifies this season."""
    tiers = umpire_tiers.build()["umpire_tiers"]
    rows = umpire_experience.build(tiers)["umpire_experience"]
    rows = rows[(rows["season"] == SEASON) & rows["qualifies"]]
    return rows[["official_id", "age_group"]]


def age_row(part: pd.DataFrame, lost_two: pd.DataFrame) -> dict:
    """Return the real season and the forecast for one set of games."""
    games = part["game_pk"].nunique()
    wrong = part["wrong"]
    out = lost_two["game_pk"].isin(part["game_pk"]).sum()
    row = {
        "umpires": part["official_id"].nunique(),
        "games": games,
        "missed_no_challenges": wrong.sum() / games,
        "calls_fixed_per_game": part["net_fixed"].sum() / games,
        "missed_two_challenges": (wrong.sum() - part["net_fixed"].sum())
        / games,
        "team_games_that_lost_two": out / (2 * games),
        "wrong_calls_none_left_per_game": (wrong & (part["left"] == 0)).sum()
        / games,
    }
    for name in CASES:
        more = ((part[name] - part[REAL]) * wrong).sum() / games
        row[f"extra fixed, {name}"] = more
        row[f"missed, {name}"] = row["missed_two_challenges"] - more
    return row


def age_table(
    calls: pd.DataFrame, by_call: pd.DataFrame, challenges: pd.DataFrame
) -> pd.DataFrame:
    """Return the forecast by age of the plate umpire.

    Only umpires with 10 or more plate games and a birth date are in an
    age group. The last row is every game of the season.
    """
    part = pd.concat(
        [
            calls[["game_pk", "official_id", "wrong", "left"]],
            by_call[[REAL, *CASES]],
        ],
        axis=1,
    )
    part["net_fixed"] = (calls["fixed"] & calls["wrong"]).astype(int) - (
        calls["fixed"] & ~calls["wrong"]
    ).astype(int)
    part = part.merge(umpire_ages(), on="official_id", how="left")
    lost_two = second_lost(challenges)
    rows = []
    for name in AGE_GROUPS:
        group = part[part["age_group"] == name]
        if len(group):
            rows.append({"age_group": name, **age_row(group, lost_two)})
    rows.append({"age_group": "Every game", **age_row(part, lost_two)})
    return pd.DataFrame(rows)


def checks_table(
    calls: pd.DataFrame,
    grids: Grids,
    weights: pd.Series,
    forecast: pd.DataFrame,
) -> pd.DataFrame:
    """Work the forecast out in other ways, to see that it holds.

    1. Same play on the real games: keep every real game as it was and
       add one challenge from the moment the team had none left, used
       like a last challenge until it is lost.
    2. The model fitted again on each half of the season.
    """
    games = calls["game_pk"].nunique()
    main = forecast.set_index("case")["extra_fixed_per_game"]
    rows = [
        {
            "check": "the forecast",
            "case": name,
            "extra_fixed_per_game": main[name],
        }
        for name in CASES
    ]
    one = chances(calls, weights, one_left=True)
    none_left = calls["left"] == 0
    earlier = calls.groupby(TEAM_GAME, sort=False)["left"].shift(1).fillna(TWO)
    starts = (none_left & (earlier > 0)).astype(int)
    first = none_left & (
        starts.groupby([calls[k] for k in TEAM_GAME]).cumsum() == 1
    )
    part = calls.loc[first, [*TEAM_GAME, "wrong"]].copy()
    part["chance"] = one[first.to_numpy()]
    part["keep"] = np.where(part["wrong"], 0.0, np.log1p(-part["chance"]))
    before = (
        part.groupby(TEAM_GAME, sort=False)["keep"].cumsum() - part["keep"]
    )
    gain = (np.exp(before) * part["chance"] * part["wrong"]).sum()
    rows.append(
        {
            "check": "same play, worked out on the real games",
            "case": SAME_PLAY,
            "extra_fixed_per_game": gain / games,
        }
    )
    halves = {
        "model fitted on April to June": calls["month"] < FIRST_LATE_MONTH,
        "model fitted on July to September": calls["month"]
        >= FIRST_LATE_MONTH,
    }
    for name, use in halves.items():
        again = fitted_weights(calls, use)
        by_call, _ = replay_cases(grids, calls, again, test=False)
        more = extra_by_game(by_call, "fixed").mean()
        rows += [
            {"check": name, "case": case, "extra_fixed_per_game": value}
            for case, value in more.items()
        ]
    return pd.DataFrame(rows)


def build() -> dict[str, pd.DataFrame]:
    """Build every table, keyed by the name of the CSV it is saved as."""
    calls = load_calls()
    challenges = load_challenges()
    weights = fitted_weights(calls)
    grids = lay_out(calls)
    by_call, lost = replay_cases(grids, calls, weights)
    real = real_season(calls, challenges)
    forecast = forecast_table(by_call, lost, real)
    forecast["odds_times"] = forecast["case"].map(
        lost.set_index("case")["odds_times"]
    )
    return {
        f"wrong_calls_by_challenges_left_{SEASON}": pool_table(calls),
        f"ran_out_of_challenges_{SEASON}": ran_out_table(calls, challenges),
        f"challenge_rate_by_challenges_left_{SEASON}": rate_table(calls),
        f"challenge_model_{SEASON}": model_table(weights),
        f"challenge_replay_check_{SEASON}": check_table(by_call, lost, real),
        "third_challenge_forecast": forecast,
        "third_challenge_by_age": age_table(calls, by_call, challenges),
        "third_challenge_checks": checks_table(
            calls, grids, weights, forecast
        ),
    }


def plot_pool(pool: pd.DataFrame) -> Figure:
    """Draw what happened to the season's wrong calls."""
    row = pool.iloc[0]
    names = [
        "Fixed by\na challenge",
        "Not challenged,\nteam had two left",
        "Not challenged,\nteam had one left",
        "Not challenged,\nteam had none left",
    ]
    counts = [
        row["challenged"],
        row[f"not_challenged_{TWO}_left"],
        row["not_challenged_1_left"],
        row["not_challenged_0_left"],
    ]
    colors = [plot_style.SERIES[0]] * 3 + [plot_style.SERIES[1]]
    fig, ax = plot_style.new_figure(width=8.6, height=4.9, top=0.74)
    places = list(range(len(names)))
    ax.set_xlim(-0.6, len(names) - 0.4)
    ax.set_ylim(0, max(counts) * 1.18)
    plot_style.rounded_columns(ax, places, counts, colors, width=0.5)
    labels = [f"{count:,.0f}\n{count / row['total']:.0%}" for count in counts]
    plot_style.label_columns(ax, places, counts, labels)
    ax.set_xticks(places, names)
    ax.tick_params(axis="x", labelsize=10.5, colors=plot_style.INK)
    ax.set_yticks([])
    ax.grid(False)
    none_left = counts[-1] / row["total"]
    plot_style.add_title(
        fig,
        f"Only {none_left:.0%} of wrong calls came when the team had no "
        "challenge left",
        f"What happened to the {row['total']:,.0f} wrong calls of {SEASON}. "
        "A team keeps a challenge it wins,\nso it runs out only after "
        "losing two. In orange: the calls a third challenge could reach.",
    )
    return fig


def plot_rates(rates: pd.DataFrame) -> Figure:
    """Draw how often wrong calls were challenged, by challenges left."""
    wrong = rates[(rates["kind"] == "wrong calls")]
    wrong = wrong[wrong["phase"] != "all innings"]
    lines = {TWO: "Two challenges left", 1: "One challenge left"}
    fig, ax = plot_style.new_figure(width=8.6, height=4.9, top=0.7)
    places = list(range(len(PHASES)))
    shares = {}
    for index, (left, name) in enumerate(lines.items()):
        part = wrong[wrong["left"] == left].set_index("phase")
        shares[left] = part.loc[list(PHASES), "share_challenged"].to_numpy()
        color = plot_style.SERIES[index]
        ax.plot(
            places,
            shares[left],
            color=color,
            linewidth=2,
            marker="o",
            markersize=8,
            markeredgecolor=plot_style.SURFACE,
            markeredgewidth=1.5,
            label=name,
        )
        for place, share in zip(places, shares[left], strict=True):
            ax.annotate(
                f"{share:.0%}",
                (place, share),
                xytext=(0, 9 if left == TWO else -16),
                textcoords="offset points",
                ha="center",
                fontsize=10,
                color=plot_style.INK,
            )
    lower = bool((shares[1] < shares[TWO]).all())
    ax.set_xticks(places, [f"Innings {name}" for name in PHASES])
    ax.tick_params(axis="x", labelsize=10.5, colors=plot_style.INK)
    ax.set_xlim(-0.4, len(places) - 0.6)
    ax.set_ylim(0, max(shares[TWO].max(), shares[1].max()) * 1.25)
    ax.set_yticks([])
    ax.grid(False)
    ax.legend(
        loc="lower left",
        bbox_to_anchor=(0.012, 0.74),
        bbox_transform=fig.transFigure,
        ncols=2,
        frameon=False,
        fontsize=10,
        labelcolor=plot_style.INK_SECONDARY,
    )
    title = "Wrong calls challenged, by challenges left"
    if lower:
        title = "With one challenge left, teams challenge fewer wrong calls"
    plot_style.add_title(
        fig,
        title,
        f"Share of wrong calls that the team challenged, {SEASON}, by "
        "inning and by the challenges it had left.",
    )
    return fig


def plot_forecast(forecast: pd.DataFrame) -> Figure:
    """Draw missed calls a game: the real season and every case."""
    drawn = forecast[forecast["case"].isin([NONE, REAL, *CASES])]
    names = {
        NONE: "No\nchallenges",
        REAL: "Two challenges\n(2026)",
        SAME_PLAY: "Three:\nsame play",
        SAME_HABITS: "Three:\nsame habits",
        FREER: "Three:\nfreer",
        MINOR_TEST: "Three: as in the\nminor-league test",
    }
    missed = drawn["missed_calls_per_game"].to_list()
    real = drawn["case"].isin([NONE, REAL])
    colors = [plot_style.SERIES[0 if seen else 1] for seen in real]
    fig, ax = plot_style.new_figure(width=9.4, height=5.7, top=0.73)
    fig.subplots_adjust(bottom=0.25)
    places = list(range(len(drawn)))
    ax.set_xlim(-0.6, len(drawn) - 0.4)
    ax.set_ylim(0, max(missed) * 1.14)
    plot_style.rounded_columns(ax, places, missed, colors, width=0.5)
    plot_style.label_columns(ax, places, missed, [f"{v:.1f}" for v in missed])
    ax.set_xticks(places, [names[case] for case in drawn["case"]])
    ax.tick_params(axis="x", labelsize=10, colors=plot_style.INK)
    ax.set_yticks([])
    ax.grid(False)
    ax.legend(
        handles=[
            Patch(color=plot_style.SERIES[0], label=f"The {SEASON} season"),
            Patch(
                color=plot_style.SERIES[1],
                label="Forecast with three challenges for each team",
            ),
        ],
        loc="lower left",
        bbox_to_anchor=(0.012, 0.76),
        bbox_transform=fig.transFigure,
        ncols=2,
        frameon=False,
        fontsize=10,
        labelcolor=plot_style.INK_SECONDARY,
    )
    rise = TEST_WITH_THREE / TEST_WITH_TWO - 1
    fig.text(
        0.02,
        0.03,
        "Same play: teams change nothing, so the third challenge only "
        "matters once two are lost.\nSame habits: with three or two left, "
        f"teams act as {SEASON} teams did with two left. Freer: freer again "
        f"with three left.\nMinor-league test: challenges rise by {rise:.0%}, "
        "as in MLB's tests of three challenges against two.",
        fontsize=9,
        color=plot_style.INK_MUTED,
        ha="left",
        va="bottom",
    )
    fixed = drawn.set_index("case")["calls_fixed_per_game"]
    added = fixed[list(CASES)] - fixed[REAL]
    title = "Missed calls a game with two and with three challenges"
    if 0 < added.max() < fixed[REAL]:
        title = "A third challenge would add less than the first two did"
    plot_style.add_title(
        fig,
        title,
        "Missed calls a game after challenges. The four forecasts differ "
        "in how freely teams would use a third challenge.",
    )
    return fig


def forecast_picture(forecast: pd.DataFrame) -> Figure:
    """Draw the forecast as a table picture for a slide."""
    rows = [
        [
            row["case"],
            f"{row['challenges_per_game']:.1f}",
            f"{row['calls_fixed_per_game']:.1f}",
            f"{row['missed_calls_per_game']:.1f}",
            f"{row['final_calls_right']:.1%}",
        ]
        for _, row in forecast.iterrows()
    ]
    fig, axes = slide_tables.new_table(SLIDE_WIDTH, len(rows))
    slide_tables.draw_table(axes[0], FORECAST_COLUMNS, rows)
    rise = TEST_WITH_THREE / TEST_WITH_TWO - 1
    slide_tables.add_note(
        fig,
        f"The {SEASON} regular season replayed call by call. Same play: "
        "teams change nothing. Same habits: with three or two left, teams "
        "act as with two left.\nFreer: freer again with three left. "
        f"Minor-league test: challenges rise by {rise:.0%}, as in MLB's "
        "tests of three challenges against two.",
    )
    return fig


def age_picture(by_age: pd.DataFrame) -> Figure:
    """Draw missed calls a game by age of the plate umpire, as a table."""
    least = umpire_experience.MIN_UMPIRES_FOR_RANGE
    shown = by_age[by_age["umpires"] >= least]
    left_out = by_age[by_age["umpires"] < least]
    rows = [
        [
            row["age_group"],
            f"{row['umpires']:.0f}",
            f"{row['missed_no_challenges']:.1f}",
            f"{row['missed_two_challenges']:.1f}",
            f"{row[f'missed, {SAME_PLAY}']:.1f}",
            f"{row[f'missed, {SAME_HABITS}']:.1f}",
            f"{row[f'missed, {MINOR_TEST}']:.1f}",
        ]
        for _, row in shown.iterrows()
    ]
    fig, axes = slide_tables.new_table(SLIDE_WIDTH, len(rows))
    slide_tables.draw_table(axes[0], AGE_COLUMNS, rows)
    note = (
        f"Missed calls a game, {SEASON} regular season. Age groups: plate "
        f"umpires with {umpire_tiers.MIN_PLATE_GAMES} or more games behind "
        "the plate and a birth date.\nSame play, same habits and the "
        "minor-league test are three cases of how freely teams would use "
        "a third challenge."
    )
    for _, row in left_out.iterrows():
        note += (
            f" Not shown: {row['age_group']} ({row['umpires']:.0f} umpires)."
        )
    slide_tables.add_note(fig, note)
    return fig


def make_figures(tables: dict[str, pd.DataFrame]) -> dict[str, Figure]:
    """Draw and save every chart, and return them by name."""
    forecast = tables["third_challenge_forecast"]
    figures = {
        "wrong_calls_by_challenges_left": plot_pool(
            tables[f"wrong_calls_by_challenges_left_{SEASON}"]
        ),
        "challenge_rate_by_challenges_left": plot_rates(
            tables[f"challenge_rate_by_challenges_left_{SEASON}"]
        ),
        "third_challenge_forecast": plot_forecast(forecast),
        "slide_third_challenge": forecast_picture(forecast),
        "slide_third_challenge_by_age": age_picture(
            tables["third_challenge_by_age"]
        ),
    }
    for name, fig in figures.items():
        path = plot_style.save_figure(fig, name)
        print(f"saved {path.relative_to(PROJECT_DIR)}")
    return figures


def main() -> None:
    """Build the tables and charts, save them and print the forecast."""
    tables = build()
    umpire_tiers.save(tables)
    for fig in make_figures(tables).values():
        plt.close(fig)
    shown = [
        "case",
        "challenges_per_game",
        "calls_fixed_per_game",
        "missed_calls_per_game",
        "final_calls_right",
        "cut_in_missed_calls",
    ]
    print()
    print(
        tables["third_challenge_forecast"][shown]
        .round(3)
        .to_string(index=False)
    )
    print()
    print(
        tables[f"challenge_replay_check_{SEASON}"]
        .round(3)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
