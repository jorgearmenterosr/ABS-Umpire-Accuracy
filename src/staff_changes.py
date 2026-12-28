"""Who left MLB's umpire staff and who joined it, 2021 to 2026.

Prof. Williams asked for the umpires who retired during the study and
the umpires who were promoted to the full-time staff, each with his name,
age and experience. His idea to check: the challenge system (ABS) pushes
older umpires to retire earlier than before.

The names and dates below are typed in from MLB's own press releases
and its page of umpire biographies. Two kinds of facts are not MLB
announcements and are marked as such:
- the seven umpires reported in July 2026 to be leaving after the 2026
  season (USA TODAY; MLB has not announced them yet);
- three ages that only the Associated Press gives.
Nothing here is estimated. A fact that no source gives stays empty.

A season is the last one an umpire was on the staff, or the first one.
Mike Winters retired in February 2021 without working in 2020 or 2021,
so he left before the study starts and is not counted.

Age and years in MLB:
- someone who left: full years on 1 October of his last season (for
  the two whose retirement was announced in mid-season: on that day);
- someone who joined: the age MLB or the Associated Press gave when he
  was promoted. Where they gave none, full years from his birth date on
  the day of the announcement. MLB gives only the birth year of two
  umpires, so their age is one of two numbers;
- years in MLB = that season minus the season of his first MLB game.
Birth dates are the ones already in data/tables/umpires (Retrosheet).

Tables (reports/tables)
- staff_changes.csv: one row a person, with the source, age, years in
  MLB and how he ranked in our data.
- staff_changes_by_season.csv: how many left and joined each season.
- staff_exit_rate_by_age.csv: of the umpires aged 55 and over, the
  share who left after each season.
- staff_exit_rate_test.csv: the newest season beside the earlier ones,
  and how often chance alone would give a share that high.
- staff_leaving_2026.csv: the seven reported to leave after 2026.
- staff_age_check.csv: ages a source gives beside ages from birth dates.

Figures (reports/figures)
- staff_changes_by_season.png, staff_age_when_leaving.png
- slide_staff_changes.png, slide_staff_leaving_2026.png
- slide_staff_left_names.png, slide_staff_joined_names.png

Run from the project folder:  python src/staff_changes.py
"""

from math import comb

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.patches import Patch

import age_experience_summary
import plot_style
import slide_tables
import umpire_tiers
from umpire_experience import signed

PROJECT_DIR = plot_style.PROJECT_DIR
FIRST_SEASON = 2021
LAST_SEASON = 2026
OLDER_AGE = 55
BOTTOM_QUARTER = (4, 5)
# When in the season a change took effect.
BEFORE = "before the season"
DURING = "during the season"
AFTER = "after the season"
# What happened.
RETIRED = "retired"
REPORTED = "retirement reported"
DISMISSED = "dismissed"
PROMOTED = "promoted"
LEAVING = (RETIRED, REPORTED)
# The day of the year an age is counted on.
LEAVE_DAY = "-10-01"
JOIN_DAY = "-04-01"
MID_SEASON_DAY = "-07-01"
NEW_YEAR = "-01-01"
DASH = "\u2013"

RELEASE = "https://www.mlb.com/press-release/press-release-"
# Each source: who published it and when, and where it is.
SOURCES = {
    "mlb_bios": (
        "MLB umpire biographies (mlb.com), read in December 2026",
        "https://www.mlb.com/official-information/umpires/bios",
    ),
    "mlb_2022": (
        "MLB press release, 4 February 2022",
        RELEASE + "five-umpires-promoted-to-major-league-staff",
    ),
    "mlb_2023": (
        "MLB press release, 19 January 2023",
        RELEASE + "ten-umpires-promoted-to-major-league-staff",
    ),
    "mlb_2024": (
        "MLB press release, 12 February 2024",
        RELEASE
        + "umpires-clint-vondrak-and-ryan-wills-promoted-to-"
        + "major-league-staff",
    ),
    "mlb_hernandez": (
        "MLB.com, 28 May 2024",
        "https://www.mlb.com/news/angel-hernandez-retires-from-umpiring",
    ),
    "mlb_hoberg": (
        "MLB press release, 3 February 2025",
        RELEASE + "major-league-baseball-statement-regarding-hoberg-appeal",
    ),
    "mlb_2025": (
        "MLB press release, 14 February 2025",
        RELEASE + "five-umpires-receive-promotions-to-the-major-league-staff",
    ),
    "mlb_2025_august": (
        "MLB press release, 1 August 2025",
        RELEASE + "charlie-ramos-promoted-to-major-league-staff",
    ),
    "mlb_2026": (
        "MLB press release, 20 February 2026",
        RELEASE + "umpires-hanahan-walsh-promoted-to-major-league-staff",
    ),
    "usa_today_2026": (
        "USA TODAY (Bob Nightengale), 5 July 2026, copy on AOL",
        "https://www.aol.com/articles/"
        "cb-bucknor-laz-diaz-among-192834000.html",
    ),
}
# Where the three ages come from that MLB does not give (Associated
# Press stories, copies on TSN).
TSN = "https://www.tsn.ca/"
AGE_SOURCES = {
    "ap_2025": TSN
    + "mlb-umpire-brian-knight-retires-due-to-injuries-1.2341944",
    "ap_2026": (
        TSN
        + "mlb/article/pawol-to-work-spring-training-games-doesnt-get-"
        + "permanent-ump-opening-n1-47988629/"
    ),
}
AP_AGES = {
    "Charlie Ramos": (37, "ap_2025"),
    "Tom Hanahan": (35, "ap_2026"),
    "Brian Walsh": (41, "ap_2026"),
}
# MLB's biography page gives only the year these two were born, and our
# table has no birth date for them.
BORN_IN_YEAR = {"Paul Clemons": 1989, "Emil Jimenez": 1986}
# One umpire did not work the plate in 2021 or 2022, so he is not in our
# tables. His birth date and first MLB season come from SABR.
NOT_IN_OUR_DATA = {
    "Paul Nauert": {
        "birth_date": "1963-07-07",
        "first_mlb_season": 1995,
        "found_in": "https://sabr.org/bioproj/person/paul-nauert/",
    }
}

# Umpires who left. Each announcement: last season on the staff, when,
# the day it was made public, the source, then everyone it names: name,
# MLB's id for him, and the source's words on his service.
LEFT = [
    (
        2021,
        AFTER,
        "2022-02-04",
        "mlb_2022",
        [
            ("Fieldin Culbreth", 427090, "25 years"),
            ("Kerwin Danley", 427095, "25 years"),
            ("Gerry Davis", 427103, "38 years"),
            ("Brian Gorman", 427192, "30 years"),
            ("Joe West", 427538, "first game in September 1976"),
        ],
    ),
    (
        2022,
        AFTER,
        "2023-01-19",
        "mlb_2023",
        [
            ("Ted Barrett", 427019, "26 years"),
            ("Marty Foster", 427168, "24 years"),
            ("Greg Gibson", 427184, "24 years"),
            ("Tom Hallion", 427206, "30th year in 2022"),
            ("Sam Holbrook", 427235, "more than 22 years"),
            ("Jerry Meals", 427339, "26 years"),
            ("Paul Nauert", None, "more than 22 years"),
            ("Jim Reynolds", 427424, "more than 23 years"),
            ("Tim Timmons", 427509, "more than 23 years"),
            ("Bill Welke", 427534, "more than 23 years"),
        ],
    ),
    (
        2023,
        AFTER,
        "2024-02-12",
        "mlb_2024",
        [
            ("Ed Hickox", 427224, "19 years"),
            ("Jeff Nelson", 427362, "26 years"),
        ],
    ),
    (
        2024,
        DURING,
        "2024-05-27",
        "mlb_hernandez",
        [("Angel Hernandez", 427220, "more than 30 seasons")],
    ),
    (
        2024,
        DURING,
        "2025-02-14",
        "mlb_2025",
        [("Paul Emmel", 427144, "more than 25 years")],
    ),
    (
        2024,
        AFTER,
        "2025-02-14",
        "mlb_2025",
        [
            ("Jerry Layne", 427299, "36 years"),
            ("Larry Vanover", 427520, "32 years"),
        ],
    ),
    (
        2025,
        DURING,
        "2025-08-01",
        "mlb_2025_august",
        [("Brian Knight", 427286, "16.5 years")],
    ),
    (
        2025,
        AFTER,
        "2026-02-20",
        "mlb_2026",
        [
            ("Mark Carlson", 427053, "26.5 seasons"),
            ("Phil Cuzzi", 427093, "27 years"),
        ],
    ),
]
# Reported, not yet announced by MLB: said to have taken a buyout offer
# and to retire after the 2026 season.
LEFT_REPORTED = (
    2026,
    AFTER,
    "2026-07-05",
    "usa_today_2026",
    [
        ("CB Bucknor", 427044, ""),
        ("Laz Diaz", 427113, ""),
        ("Brian O'Nora", 427366, ""),
        ("Lance Barksdale", 427013, ""),
        ("Marvin Hudson", 427243, ""),
        ("Tony Randazzo", 427413, ""),
        ("Andy Fletcher", 427164, ""),
    ],
)
# Not a retirement: MLB ended his employment (effective 31 May 2024,
# upheld on appeal on 3 February 2025). He did not umpire in 2024.
LEFT_DISMISSED = (
    2024,
    DURING,
    "2025-02-03",
    "mlb_hoberg",
    [("Pat Hoberg", 573596, "")],
)
# Umpires promoted to the full-time staff. Each announcement: first
# season on the staff, when, the day it was made public, the source,
# then everyone it names: name, MLB's id, the age the source gives (if
# any) and his MLB games as a call-up before the promotion. MLB put out
# no release for 2021; its biography page says who joined that season.
JOINED = [
    (
        2021,
        BEFORE,
        None,
        "mlb_bios",
        [("Jeremie Rehak", 605672, None, None)],
    ),
    (
        2022,
        BEFORE,
        "2022-02-04",
        "mlb_2022",
        [
            ("Ryan Additon", 596809, 36, 381),
            ("Sean Barber", 503493, 36, 690),
            ("John Libka", 596805, 34, 371),
            ("Ben May", 521251, 40, 650),
            ("Roberto Ortiz", 577468, 37, 411),
        ],
    ),
    (
        2023,
        BEFORE,
        "2023-01-19",
        "mlb_2023",
        [
            ("Erich Bacchus", 623938, 32, 234),
            ("Adam Beck", 644760, 34, 253),
            ("Nestor Ceja", 598411, 35, 253),
            ("Shane Livensparger", 575629, 38, 382),
            ("Nick Mahrley", 521051, 40, 473),
            ("Brennan Miller", 639723, 31, 195),
            ("Malachi Moore", 623946, 32, 156),
            ("Edwin Moscoso", 554242, 33, 333),
            ("Alex Tosi", 605673, 34, 187),
            ("Junior Valentine", 608093, 35, 233),
        ],
    ),
    (
        2024,
        BEFORE,
        "2024-02-12",
        "mlb_2024",
        [
            ("Ryan Wills", 605674, 36, 402),
            ("Clint Vondrak", 623949, 34, 286),
        ],
    ),
    (
        2024,
        DURING,
        "2025-02-14",
        "mlb_2025",
        [
            ("Dan Merzel", 605670, None, 452),
            ("Nate Tomlinson", 608158, None, 303),
        ],
    ),
    (
        2025,
        BEFORE,
        "2025-02-14",
        "mlb_2025",
        [
            ("Paul Clemons", 607884, None, 249),
            ("Emil Jimenez", 621660, None, 246),
            ("Alex MacKay", 623945, None, 262),
        ],
    ),
    (
        2025,
        DURING,
        "2025-08-01",
        "mlb_2025_august",
        [("Charlie Ramos", 605671, None, 529)],
    ),
    (
        2026,
        BEFORE,
        "2026-02-20",
        "mlb_2026",
        [
            ("Tom Hanahan", 665297, None, 329),
            ("Brian Walsh", 665281, None, 339),
        ],
    ),
]

SLIDE_WIDTH = 12.5
SEASON_COLUMNS = [
    ("Season", 0.0, "left"),
    ("Left the\nstaff", 0.17, "right"),
    ("Average\nage", 0.3, "right"),
    ("Years\nin MLB", 0.43, "right"),
    ("Against\nthe league", 0.58, "right"),
    ("Joined the\nstaff", 0.73, "right"),
    ("Average\nage", 0.86, "right"),
    ("Against\nthe league", 1.0, "right"),
]
LEAVING_COLUMNS = [
    ("Umpire", 0.0, "left"),
    ("Age", 0.26, "right"),
    ("Years\nin MLB", 0.37, "right"),
    ("Against the league\n2021 to 2025", 0.54, "right"),
    ("Plate games\n2026", 0.67, "right"),
    ("Against the\nleague 2026", 0.8, "right"),
    ("Rank\n2026", 0.91, "right"),
    ("Challenges\noverturned", 1.0, "right"),
]
NAME_COLUMNS = [
    ("Season", 0.0, "left"),
    ("Umpire", 0.15, "left"),
    ("Age", 0.64, "right"),
    ("Years\nin MLB", 0.8, "right"),
    ("Against\nthe league", 1.0, "right"),
]


def left_rows(announcement: tuple, kind: str) -> list[dict]:
    """Return one row for each umpire an announcement says has left."""
    season, when, day, source, names = announcement
    return [
        {
            "name": name,
            "official_id": official_id,
            "change": "left",
            "kind": kind,
            "season": season,
            "timing": when,
            "made_public": day,
            "source": source,
            "stated_service": service,
        }
        for name, official_id, service in names
    ]


def joined_rows(announcement: tuple) -> list[dict]:
    """Return one row for each umpire an announcement promotes."""
    season, when, day, source, names = announcement
    return [
        {
            "name": name,
            "official_id": official_id,
            "change": "joined",
            "kind": PROMOTED,
            "season": season,
            "timing": when,
            "made_public": day,
            "source": source,
            "stated_age": age,
            "games_as_call_up": games,
        }
        for name, official_id, age, games in names
    ]


def typed_rows() -> pd.DataFrame:
    """Return the typed-in changes as one table, one row a person."""
    rows = []
    for announcement in LEFT:
        rows += left_rows(announcement, RETIRED)
    rows += left_rows(LEFT_REPORTED, REPORTED)
    rows += left_rows(LEFT_DISMISSED, DISMISSED)
    for announcement in JOINED:
        rows += joined_rows(announcement)
    people = pd.DataFrame(rows)
    people["official_id"] = people["official_id"].astype("Int64")
    people["source_name"] = people["source"].map(lambda key: SOURCES[key][0])
    people["source_url"] = people["source"].map(lambda key: SOURCES[key][1])
    people["announced_by_mlb"] = people["kind"] != REPORTED
    return people


def full_years(born: pd.Series, day: pd.Series) -> pd.Series:
    """Return the full years between a birth date and a later day."""
    born = pd.to_datetime(born)
    day = pd.to_datetime(day)
    before_birthday = (day.dt.month < born.dt.month) | (
        (day.dt.month == born.dt.month) & (day.dt.day < born.dt.day)
    )
    years = day.dt.year - born.dt.year - before_birthday
    return years.where(born.notna()).astype("Int64")


def age_days(people: pd.DataFrame) -> pd.Series:
    """Return the day each person's age is counted on.

    Someone who left: 1 October of his last season, or the day of the
    announcement when it came in the middle of that season.
    Someone who joined: the day of the announcement. Two promotions
    during 2024 were only reported the next winter and one for 2021
    has no day, so those are counted in mid-season and on 1 April.
    """
    left = people["change"] == "left"
    during = people["timing"] == DURING
    season = people["season"].astype(str)
    public = people["made_public"]
    same_year = (public.str[:4] == season).fillna(False)
    usual = np.where(during, MID_SEASON_DAY, JOIN_DAY)
    day = season + np.where(left, LEAVE_DAY, usual)
    on_the_day = (during & same_year) | (~left & ~during & public.notna())
    return day.where(~on_the_day, public)


def with_people_facts(
    people: pd.DataFrame, table: pd.DataFrame
) -> pd.DataFrame:
    """Add each person's birth date, first MLB season, age and years."""
    facts = table.groupby("official_id")[
        ["birth_date", "first_mlb_season"]
    ].first()
    for column in facts.columns:
        people[column] = people["official_id"].map(facts[column])
    for name, known in NOT_IN_OUR_DATA.items():
        row = people["name"] == name
        people.loc[row, "birth_date"] = known["birth_date"]
        people.loc[row, "first_mlb_season"] = known["first_mlb_season"]
    people["age_counted_on"] = age_days(people)
    people["age_from_birth_date"] = full_years(
        people["birth_date"], people["age_counted_on"]
    )
    agency = people["name"].map({k: v[0] for k, v in AP_AGES.items()})
    stated = people["stated_age"].fillna(agency).astype("Int64")
    people["stated_age"] = stated
    people["stated_age_source"] = np.where(
        agency.notna(), "Associated Press", "MLB"
    )
    people.loc[stated.isna(), "stated_age_source"] = ""
    people["age"] = stated.fillna(people["age_from_birth_date"])
    people["age_from"] = np.select(
        [stated.notna(), people["age_from_birth_date"].notna()],
        ["source", "birth date"],
        default="",
    )
    born = people["name"].map(BORN_IN_YEAR)
    oldest = pd.to_datetime(people["age_counted_on"]).dt.year - born
    people["born_in_year"] = born.astype("Int64")
    people["age_at_most"] = oldest.where(people["age"].isna()).astype("Int64")
    people["years_in_mlb"] = people["season"] - people["first_mlb_season"]
    return people


def ranked_seasons(table: pd.DataFrame) -> pd.DataFrame:
    """Return the umpire-seasons that are ranked, with the field's size."""
    ranked = table[table["qualifies"] & table["tier"].notna()].copy()
    by_season = ranked.groupby("season")["official_id"]
    ranked["ranked_umpires"] = by_season.transform("size")
    return ranked


def with_accuracy(people: pd.DataFrame, table: pd.DataFrame) -> pd.DataFrame:
    """Add how each person did in our data.

    For someone who left: his last ranked season up to the one he left
    in. For someone who joined: his first ranked season from the one he
    joined in. A ranked season has 10 or more games behind the plate.
    """
    ranked = ranked_seasons(table).sort_values("season")
    names = {
        "season": "ranked_season",
        "plate_games": "ranked_plate_games",
        "accuracy": "ranked_accuracy",
        "aal_pp": "ranked_aal_pp",
        "rank_in_season": "ranked_rank",
        "ranked_umpires": "ranked_of",
        "tier": "ranked_tier",
    }
    out = []
    for person in people.itertuples():
        own = ranked.iloc[:0]
        if not pd.isna(person.official_id):
            own = ranked[ranked["official_id"] == person.official_id]
        if person.change == "left":
            own = own[own["season"] <= person.season].tail(1)
        else:
            own = own[own["season"] >= person.season].head(1)
        row = {"name": person.name}
        if not own.empty:
            row.update(own.iloc[0][list(names)].rename(names).to_dict())
        out.append(row)
    people = people.merge(pd.DataFrame(out), on="name", how="left")
    low = people["ranked_tier"].isin(BOTTOM_QUARTER).astype(float)
    people["ranked_bottom_quarter"] = low.where(people["ranked_tier"].notna())
    return people


def people_table(table: pd.DataFrame) -> pd.DataFrame:
    """Return everyone who left or joined, with every fact about him."""
    people = with_people_facts(typed_rows(), table)
    people = with_accuracy(people, table)
    order = ["change", "season", "made_public", "name"]
    people = people.sort_values(order, ascending=[False, True, True, True])
    return people.reset_index(drop=True)


def season_table(people: pd.DataFrame) -> pd.DataFrame:
    """Count who left and who joined in each season, with averages."""
    out = []
    for season in range(FIRST_SEASON, LAST_SEASON + 1):
        here = people[people["season"] == season]
        left = here[here["kind"].isin(LEAVING)]
        joined = here[here["change"] == "joined"]
        left_age = left["age"].astype(float)
        joined_age = joined["age"].astype(float)
        out.append(
            {
                "season": season,
                "left": len(left),
                "left_announced_by_mlb": int(left["announced_by_mlb"].sum()),
                "left_reported_only": int((~left["announced_by_mlb"]).sum()),
                "left_during_the_season": int(
                    (left["timing"] == DURING).sum()
                ),
                "left_mean_age": left_age.mean(),
                "left_youngest": left_age.min(),
                "left_oldest": left_age.max(),
                "left_under_55": int((left_age < OLDER_AGE).sum()),
                "left_mean_years_in_mlb": left["years_in_mlb"].mean(),
                "left_ranked": int(left["ranked_aal_pp"].notna().sum()),
                "left_mean_aal_pp": left["ranked_aal_pp"].mean(),
                "left_in_bottom_quarter": left["ranked_bottom_quarter"].sum(),
                "dismissed": int((here["kind"] == DISMISSED).sum()),
                "joined": len(joined),
                "joined_with_age": int(joined_age.notna().sum()),
                "joined_mean_age": joined_age.mean(),
                "joined_mean_years_in_mlb": joined["years_in_mlb"].mean(),
                "joined_mean_games_as_call_up": joined[
                    "games_as_call_up"
                ].mean(),
                "joined_mean_aal_pp": joined["ranked_aal_pp"].mean(),
            }
        )
    return pd.DataFrame(out)


def older_staff(
    people: pd.DataFrame, table: pd.DataFrame, season: int
) -> pd.DataFrame:
    """Return the umpires aged 55 and over who were on the staff.

    An umpire counts if he was 55 or over on 1 January and either worked
    the plate that season or had not left yet. An older umpire who
    missed one whole season and came back is not counted in that season.
    """
    worked = table.loc[
        table["season"] == season, ["official_id", "birth_date"]
    ].assign(leaves=np.nan)
    leavers = people[people["kind"].isin(LEAVING)]
    still = leavers.loc[
        leavers["season"] >= season, ["official_id", "name", "birth_date"]
    ].assign(leaves=leavers["season"])
    staff = pd.concat([still, worked], ignore_index=True)
    key = staff["official_id"].astype("string").fillna(staff["name"])
    staff = staff[~key.duplicated()].copy()
    day = pd.Series(f"{season}{NEW_YEAR}", index=staff.index)
    staff["age"] = full_years(staff["birth_date"], day)
    return staff[(staff["age"] >= OLDER_AGE).fillna(False)]


def exit_rate_table(people: pd.DataFrame, table: pd.DataFrame) -> pd.DataFrame:
    """Return the share of older umpires who left after each season."""
    out = []
    for season in range(FIRST_SEASON, LAST_SEASON + 1):
        staff = older_staff(people, table, season)
        gone = int((staff["leaves"] == season).sum())
        out.append(
            {
                "season": season,
                "umpires_55_and_over": len(staff),
                "left": gone,
                "share_who_left": gone / len(staff),
                "mean_age": staff["age"].astype(float).mean(),
            }
        )
    return pd.DataFrame(out)


def chance_of_as_many(
    left_now: int, staff_now: int, left_before: int, staff_before: int
) -> float:
    """Return how often chance alone gives as many leavers as now.

    Every umpire-season is treated alike: if the leavers were spread at
    random over all of them, this is the share of times the newest
    season would get as many as it did, or more (Fisher's exact test,
    one-sided).
    """
    everyone = staff_now + staff_before
    leavers = left_now + left_before
    most = min(staff_now, leavers)
    ways = sum(
        comb(leavers, count) * comb(everyone - leavers, staff_now - count)
        for count in range(left_now, most + 1)
    )
    return ways / comb(everyone, staff_now)


def exit_test_table(rates: pd.DataFrame) -> pd.DataFrame:
    """Set the newest season beside the earlier seasons together."""
    newest = rates[rates["season"] == LAST_SEASON]
    earlier = rates[rates["season"] < LAST_SEASON]
    out = []
    for label, part in (
        (f"{FIRST_SEASON} to {LAST_SEASON - 1}", earlier),
        (f"{LAST_SEASON}", newest),
    ):
        staff = int(part["umpires_55_and_over"].sum())
        gone = int(part["left"].sum())
        out.append(
            {
                "seasons": label,
                "umpire_seasons_55_and_over": staff,
                "left": gone,
                "share_who_left": gone / staff,
            }
        )
    test = pd.DataFrame(out)
    test["chance_of_as_many_in_newest"] = chance_of_as_many(
        out[1]["left"],
        out[1]["umpire_seasons_55_and_over"],
        out[0]["left"],
        out[0]["umpire_seasons_55_and_over"],
    )
    return test


def leaving_table(people: pd.DataFrame, table: pd.DataFrame) -> pd.DataFrame:
    """Return the umpires reported to leave after the newest season."""
    keep = ["name", "official_id", "age", "years_in_mlb"]
    going = people.loc[people["kind"] == REPORTED, keep]
    going = going.astype({"official_id": "int64"})
    columns = [
        "official_id",
        "plate_games",
        "qualifies",
        "accuracy",
        "aal_pp",
        "rank_in_season",
        "tier",
        "challenges",
        "overturned",
        "overturn_rate",
        "overturns_per_game",
    ]
    newest = table.loc[table["season"] == LAST_SEASON, columns]
    earlier = table[
        table["qualifies"]
        & (table["season"] < LAST_SEASON)
        & table["official_id"].isin(going["official_id"])
    ]
    before = earlier.groupby("official_id").agg(
        seasons_before=("season", "size"),
        seasons_below_league=("aal_pp", lambda gaps: int((gaps < 0).sum())),
        mean_aal_before_pp=("aal_pp", "mean"),
    )
    out = going.merge(newest, on="official_id", how="left")
    out = out.join(before, on="official_id")
    ranked = table["qualifies"] & (table["season"] == LAST_SEASON)
    out["ranked_umpires"] = int(ranked.sum())
    out = out.sort_values("aal_pp", na_position="last")
    return out.reset_index(drop=True)


def age_check_table(people: pd.DataFrame) -> pd.DataFrame:
    """Set the ages a source gives beside the ages from birth dates.

    The source gives the age on the day of the announcement, so the age
    from the birth date is counted on that same day here.
    """
    both = people[people["stated_age"].notna() & people["birth_date"].notna()]
    on_the_day = full_years(both["birth_date"], both["made_public"])
    keep = ["name", "season", "made_public", "birth_date", "stated_age"]
    check = both[keep].assign(age_from_birth_date_that_day=on_the_day)
    same = check["stated_age"] == check["age_from_birth_date_that_day"]
    return check.assign(same=same).reset_index(drop=True)


def build(
    tier_tables: dict[str, pd.DataFrame] | None = None,
) -> dict[str, pd.DataFrame]:
    """Build every table, keyed by the name of the CSV it is saved as."""
    if tier_tables is None:
        tier_tables = umpire_tiers.build()
    table = age_experience_summary.measures_table(tier_tables)
    people = people_table(table)
    rates = exit_rate_table(people, table)
    return {
        "staff_changes": people,
        "staff_changes_by_season": season_table(people),
        "staff_exit_rate_by_age": rates,
        "staff_exit_rate_test": exit_test_table(rates),
        "staff_leaving_2026": leaving_table(people, table),
        "staff_age_check": age_check_table(people),
    }


def plot_counts(by_season: pd.DataFrame) -> Figure:
    """Draw how many umpires left and joined the staff each season."""
    seasons = by_season["season"].to_list()
    left = by_season["left"].to_list()
    joined = by_season["joined"].to_list()
    reported = by_season["left_reported_only"].to_list()
    fig, ax = plot_style.new_figure(width=9.4, height=5.3, top=0.72)
    fig.subplots_adjust(bottom=0.2)
    width = 0.3
    places = list(range(len(seasons)))
    ax.set_xlim(-0.6, len(seasons) - 0.4)
    ax.set_ylim(0, max(*left, *joined) * 1.2)
    left_at = [place - width / 2 - 0.02 for place in places]
    joined_at = [place + width / 2 + 0.02 for place in places]
    blue, orange = plot_style.SERIES[:2]
    pale = plot_style.TIER_COLORS[5]
    colors = [pale if only else blue for only in reported]
    plot_style.rounded_columns(ax, left_at, left, colors, width=width)
    plot_style.rounded_columns(
        ax, joined_at, joined, [orange] * len(places), width=width
    )
    plot_style.label_columns(ax, left_at, left, [f"{n}" for n in left])
    plot_style.label_columns(ax, joined_at, joined, [f"{n}" for n in joined])
    ax.set_xticks(places, [f"{season}" for season in seasons])
    ax.tick_params(axis="x", labelsize=11, colors=plot_style.INK)
    ax.set_yticks([])
    ax.grid(False)
    ax.legend(
        handles=[
            Patch(color=blue, label="Left the staff (announced by MLB)"),
            Patch(color=pale, label="Reported to leave, not yet announced"),
            Patch(color=orange, label="Promoted to the full-time staff"),
        ],
        loc="lower left",
        bbox_to_anchor=(0.012, 0.74),
        bbox_transform=fig.transFigure,
        ncols=3,
        frameon=False,
        fontsize=9.5,
        labelcolor=plot_style.INK_SECONDARY,
    )
    fig.text(
        0.02,
        0.03,
        "Left = retired during or after that season. Joined = promoted "
        "before or during that season.\nSources: MLB press releases and "
        f"umpire biographies; the {LAST_SEASON} retirements are a USA "
        f"TODAY report of 5 July {LAST_SEASON}. No promotions for "
        f"{LAST_SEASON + 1} yet.",
        fontsize=9,
        color=plot_style.INK_MUTED,
        ha="left",
        va="bottom",
    )
    counts = by_season.set_index("season")["left"]
    busiest = int(counts.idxmax())
    newest = int(counts[LAST_SEASON])
    title = "Umpires who left and joined MLB's staff, by season"
    if busiest != LAST_SEASON and newest == counts.drop(busiest).max():
        title = (
            f"{int(counts[busiest])} umpires left after {busiest}, and "
            f"{newest} are reported to leave after {LAST_SEASON}"
        )
    plot_style.add_title(
        fig,
        title,
        "Umpires who left the full-time staff and umpires promoted to it, "
        f"{FIRST_SEASON} to {LAST_SEASON}.",
    )
    return fig


def plot_ages(people: pd.DataFrame) -> Figure:
    """Draw the age of every umpire who left, season by season."""
    left = people[people["kind"].isin(LEAVING) & people["age"].notna()]
    seasons = list(range(FIRST_SEASON, LAST_SEASON + 1))
    fig, ax = plot_style.new_figure(width=9.4, height=5.3, top=0.76)
    fig.subplots_adjust(bottom=0.19, left=0.07)
    blue, orange = plot_style.SERIES[:2]
    means = {}
    for place, season in enumerate(seasons):
        ages = left.loc[left["season"] == season, "age"].astype(float)
        ages = ages.sort_values().to_numpy()
        spread = np.linspace(-0.16, 0.16, len(ages)) if len(ages) > 1 else 0
        ax.scatter(
            place + spread,
            ages,
            s=62,
            color=orange if season == LAST_SEASON else blue,
            edgecolor=plot_style.SURFACE,
            linewidth=1.2,
            zorder=3,
        )
        means[season] = ages.mean()
        ax.hlines(
            ages.mean(),
            place - 0.3,
            place + 0.3,
            color=plot_style.INK,
            linewidth=1.6,
            zorder=2,
        )
        ax.text(
            place + 0.34,
            ages.mean(),
            f"{ages.mean():.0f}",
            ha="left",
            va="center",
            fontsize=10.5,
            color=plot_style.INK,
        )
    ax.set_xlim(-0.6, len(seasons) - 0.3)
    ax.set_xticks(range(len(seasons)), [f"{season}" for season in seasons])
    ax.tick_params(axis="x", labelsize=11, colors=plot_style.INK)
    ax.set_ylabel("Age", fontsize=10, color=plot_style.INK_SECONDARY)
    fig.text(
        0.02,
        0.03,
        "Each dot is an umpire who left during or after that season. The "
        "line and the number are the average age.\nAge at the end of his "
        "last season, or on the day a mid-season retirement was announced. "
        f"Orange: reported to leave after {LAST_SEASON}.",
        fontsize=9,
        color=plot_style.INK_MUTED,
        ha="left",
        va="bottom",
    )
    earlier = left[left["season"] < LAST_SEASON]["age"].astype(float).mean()
    title = (
        f"The umpires leaving after {LAST_SEASON} are no younger than "
        "those who left before"
    )
    if means[LAST_SEASON] < earlier - 1:
        title = (
            f"The umpires leaving after {LAST_SEASON} are younger than "
            "those who left before"
        )
    plot_style.add_title(
        fig,
        title,
        f"Average age {means[LAST_SEASON]:.1f} for {LAST_SEASON}, "
        f"{earlier:.1f} for {FIRST_SEASON} to {LAST_SEASON - 1}.",
    )
    return fig


def blank(value: float, pattern: str) -> str:
    """Write a number, or a dash when there is none."""
    return DASH if pd.isna(value) else pattern.format(value)


def league_gap(value: float) -> str:
    """Write a gap to the league, or a dash when there is none."""
    return DASH if pd.isna(value) else signed(value)


def season_picture(by_season: pd.DataFrame) -> Figure:
    """Draw the count of each season as a table for a slide."""
    rows = [
        [
            f"{int(row.season)}",
            f"{int(row.left)}" + ("*" if row.left_reported_only else ""),
            blank(row.left_mean_age, "{:.0f}"),
            blank(row.left_mean_years_in_mlb, "{:.0f}"),
            league_gap(row.left_mean_aal_pp),
            f"{int(row.joined)}",
            blank(row.joined_mean_age, "{:.0f}"),
            league_gap(row.joined_mean_aal_pp),
        ]
        for row in by_season.itertuples()
    ]
    left, joined = by_season[["left", "joined"]].sum()
    rows.append(["All", f"{left}", "", "", "", f"{joined}", "", ""])
    fig, axes = slide_tables.new_table(SLIDE_WIDTH, len(rows))
    slide_tables.draw_table(axes[0], SEASON_COLUMNS, rows)
    slide_tables.add_note(
        fig,
        "Against the league = accuracy in points above or below the "
        "league: last ranked season for those who left, first season on "
        "the staff for those who joined.\n* Reported by USA TODAY, not yet "
        "announced by MLB. Average age of those who joined: without the "
        "two whose birth year is all MLB gives.",
    )
    return fig


def leaving_picture(leaving: pd.DataFrame) -> Figure:
    """Draw the umpires reported to leave after the newest season."""
    rows = []
    for row in leaving.itertuples():
        worked = not pd.isna(row.plate_games)
        ranked = worked and bool(row.qualifies)
        rank = share = DASH
        if ranked:
            rank = f"{int(row.rank_in_season)} of {row.ranked_umpires}"
        if worked and not pd.isna(row.challenges) and row.challenges > 0:
            share = f"{row.overturn_rate:.0%}"
        rows.append(
            [
                row.name,
                f"{int(row.age)}",
                f"{int(row.years_in_mlb)}",
                league_gap(row.mean_aal_before_pp),
                f"{int(row.plate_games)}" if worked else "0",
                league_gap(row.aal_pp) if ranked else DASH,
                rank,
                share,
            ]
        )
    fig, axes = slide_tables.new_table(SLIDE_WIDTH, len(rows))
    slide_tables.draw_table(axes[0], LEAVING_COLUMNS, rows)
    least = umpire_tiers.MIN_PLATE_GAMES
    slide_tables.add_note(
        fig,
        f"Reported by USA TODAY on 5 July {LAST_SEASON}; not yet announced "
        f"by MLB. Age on 1 October {LAST_SEASON}. Against the league = "
        "accuracy in points above or below the league.\nRank among plate "
        f"umpires with {least} or more games. A dash: fewer than {least} "
        f"games behind the plate in {LAST_SEASON}. Challenges overturned = "
        "share of the challenges on his calls that won.",
    )
    return fig


def age_words(row: tuple) -> str:
    """Write a person's age; two numbers when only his birth year is known."""
    if pd.isna(row.age) and not pd.isna(row.age_at_most):
        return f"{row.age_at_most - 1} or {row.age_at_most}"
    return blank(row.age, "{:.0f}")


def name_rows(part: pd.DataFrame) -> list:
    """Return the table rows of a list of people."""
    return [
        [
            f"{int(row.season)}",
            row.name + ("*" if row.kind == REPORTED else ""),
            age_words(row),
            blank(row.years_in_mlb, "{:.0f}"),
            league_gap(row.ranked_aal_pp),
        ]
        for row in part.itertuples()
    ]


def names_picture(part: pd.DataFrame, note: str) -> Figure:
    """Draw a list of people in two halves, side by side."""
    half = (len(part) + 1) // 2
    halves = [part.iloc[:half], part.iloc[half:]]
    fig, axes = slide_tables.new_table(SLIDE_WIDTH, half, panels=2)
    for ax, rows in zip(axes, halves, strict=True):
        slide_tables.draw_table(ax, NAME_COLUMNS, name_rows(rows))
    slide_tables.add_note(fig, note)
    return fig


def make_figures(tables: dict[str, pd.DataFrame]) -> dict[str, Figure]:
    """Draw and save every chart, and return them by name."""
    people = tables["staff_changes"]
    by_season = tables["staff_changes_by_season"]
    left = people[people["kind"].isin(LEAVING)]
    joined = people[people["change"] == "joined"]
    figures = {
        "staff_changes_by_season": plot_counts(by_season),
        "staff_age_when_leaving": plot_ages(people),
        "slide_staff_changes": season_picture(by_season),
        "slide_staff_leaving_2026": leaving_picture(
            tables["staff_leaving_2026"]
        ),
        "slide_staff_left_names": names_picture(
            left,
            "Season = his last on the staff. Age at the end of that season. "
            "Years in MLB = since his first MLB game.\nAgainst the league = "
            "his last ranked season, in points. * Reported by USA TODAY, "
            "not yet announced by MLB.",
        ),
        "slide_staff_joined_names": names_picture(
            joined,
            "Season = his first on the full-time staff. Age when the "
            "promotion was announced; two numbers where MLB gives only "
            "his birth year.\nYears in MLB = since his first MLB game as a "
            "call-up. Against the league = his first ranked season on the "
            "staff, in points.",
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
        "staff_changes_by_season",
        "staff_exit_rate_by_age",
        "staff_exit_rate_test",
        "staff_leaving_2026",
        "staff_age_check",
    ):
        print()
        print(
            tables[name].to_string(index=False, float_format="{:.3f}".format)
        )


if __name__ == "__main__":
    main()
