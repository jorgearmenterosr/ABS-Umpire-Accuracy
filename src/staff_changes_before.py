"""Who left MLB's umpire staff and who joined it, 2011 to 2020.

Prof. Williams wrote that in his earlier study only one or two umpires
retired a season. In 2021 to 2025 it was 4.8 a season
(staff_changes.py), before the challenge system (ABS) began in 2026.
This script builds the ten seasons before our study in the same way, so
we can see whether umpires now leave more often, or younger.

The names and dates below are typed in from MLB's own announcements,
each with its link. Where MLB put out no release, an Associated Press
story (AP) is used, and its row says so. Nothing is estimated: a fact
that no source gives stays empty.

Words used here:
- the staff: MLB's full-time umpires (68 in 2013, 76 from 2015). Other
  umpires are Triple-A umpires called up to fill in ("call-ups");
- left: an umpire left the staff. Four kinds: retired, moved to a
  supervisor job, died, or dismissed. As in staff_changes.py, the count
  of those who "left" is the umpires who stopped by their own choice:
  retired or moved to a supervisor job. Deaths and the one dismissal
  are listed but not counted;
- a season: the last one an umpire was on the staff, or the first one.
  An umpire who missed his last season hurt, but was still on the
  staff, left in that season.

Age and years in MLB follow staff_changes.py:
- someone who left: full years on 1 October of his last season (for a
  mid-season announcement: on that day);
- someone who joined: the age MLB gave when he was promoted, or else
  full years from his birth date on the day of the announcement;
- years in MLB = that season minus the season of his first MLB game.
Birth dates and first MLB games come from Retrosheet's umpire file, as
in build_umpires.py, matched to MLB's ids by name.

Tables (reports/tables)
- staff_changes_2011_2020.csv: one row a person, with the source.
- staff_changes_2011_2020_by_season.csv: how many left and joined each
  season, and the average age and years of those who left.
- staff_exit_rate_by_age_2011_2026.csv: of the umpires aged 55 and
  over on 1 January, how many left during or after that season. The
  seasons 2021 to 2026 are staff_changes.py's numbers, as they are.
- staff_left_by_season_2011_2026.csv: the count of those who left,
  every season, ours and staff_changes.py's side by side.
- staff_changes_2011_2020_check.csv: every umpire who worked 100 or
  more games in a season and none in a later season, and where he is
  on the list (or why not).
- staff_age_check_2011_2020.csv: ages a source gives beside ages from
  birth dates.

Figures (reports/figures)
- staff_left_2011_2026.png: the umpires who left, every season.
- staff_exit_rate_55_2011_2026.png: the share of older umpires who
  left, every season.

Run from the project folder:  python src/staff_changes_before.py
"""

import unicodedata

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

import build_umpires
import plot_style
import staff_changes
import umpire_experience
import umpire_tiers
from staff_changes import (
    AFTER,
    BEFORE,
    DISMISSED,
    DURING,
    NEW_YEAR,
    OLDER_AGE,
    PROMOTED,
    RETIRED,
    full_years,
)

PROJECT_DIR = plot_style.PROJECT_DIR
FIRST_SEASON = 2011
LAST_SEASON = 2020
# Owen's seasons, set beside ours.
STUDY_FIRST = staff_changes.FIRST_SEASON
STUDY_LAST = staff_changes.LAST_SEASON
# What happened, besides staff_changes.py's words.
SUPERVISOR = "moved to a supervisor job"
DIED = "died"
LEAVING = (RETIRED, SUPERVISOR)
# A season with this many games is a full-time workload.
FULL_SEASON_GAMES = 100

RELEASE = "https://www.mlb.com/press-release/"
NEWS = "https://www.mlb.com/news/"
# Each source: who published it and when, and where it is.
SOURCES = {
    "ap_2011": (
        "Associated Press on ESPN.com, 23 February 2011 (archived copy)",
        (
            "https://web.archive.org/web/20241225135822/"
            "https://www.espn.com/mlb/news/story?id=6151393"
        ),
    ),
    "mlb_bios": staff_changes.SOURCES["mlb_bios"],
    "fox_2012": (
        "FOX Sports, 5 April 2012",
        (
            "https://www.foxsports.com/stories/mlb/"
            "umpire-bill-hohn-retires-after-23-years"
        ),
    ),
    "mlb_2013": (
        "MLB.com, 25 February 2013",
        NEWS + "umpiring-staff-changes-for-2013-announced/c-41980142",
    ),
    "mlb_2013_june": (
        "MLB.com, 14 June 2013",
        NEWS + "chris-conroy-appointed-to-umpiring-staff/c-50618020",
    ),
    "mlb_runge": (
        "MLB.com, 2 July 2013",
        NEWS
        + "report-umpire-brian-runge-dismissed-after-failed-drug-test/"
        + "c-52504426",
    ),
    "mlb_bell": (
        "MLB.com, 15 October 2013",
        NEWS
        + "major-league-umpire-wally-bell-dies-of-heart-attack/c-62954126",
    ),
    "mlb_2014": (
        "MLB.com, 13 February 2014",
        NEWS + "seven-new-umpires-appointed/c-67750386",
    ),
    "mlb_2014_july": (
        "MLB.com, 4 July 2014",
        NEWS
        + "quinn-wolcott-appointed-to-umpiring-staff-28-year-umpire-"
        + "gary-darling-retires/c-83047436",
    ),
    "mlb_2015": (
        "MLB.com, 20 February 2015",
        NEWS + "three-new-umpires-hired-tim-mcclelland-retires/c-109843850",
    ),
    "mlb_2016_july": (
        "MLB.com, 1 July 2016",
        NEWS + "c-187318642",
    ),
    "mlb_2017": (
        "MLB press release, 21 February 2017",
        RELEASE
        + "mlb-names-four-new-umpires-to-the-full-time-staff-216655750",
    ),
    "mlb_2017_news": (
        "MLB.com, 22 February 2017",
        NEWS + "four-umpires-promoted-to-major-league-crews-c216664894",
    ),
    "mlb_2018": (
        "MLB.com, 23 February 2018",
        NEWS + "c-267017172",
    ),
    "mlb_2019_july": (
        "MLB press release, 18 July 2019",
        RELEASE
        + "press-release-whitson-appointed-to-major-league-umpiring-staff",
    ),
    "mlb_cooper": (
        "MLB.com, 20 October 2019",
        NEWS + "eric-cooper-dies-at-52",
    ),
    "mlb_2020": (
        "MLB press release, 27 February 2020",
        RELEASE
        + "press-release-mlb-promotes-five-to-full-time-umpiring-staff",
    ),
    "ap_2021": (
        "Associated Press on Fox News, 9 February 2021",
        (
            "https://www.foxnews.com/sports/"
            "call-it-a-career-mlb-ump-winters-opted-out-in-20-now-done"
        ),
    ),
}
AP_SOURCES = ("ap_2011", "ap_2021")

# Umpires who left. Each announcement: last season on the staff, when,
# the day it was made public, the source, what happened, then everyone
# it names: name, MLB's id for him, the source's words on his service
# and the age the source gives (if any).
LEFT = [
    (
        2011,
        AFTER,
        "2012-04-05",
        "fox_2012",
        RETIRED,
        [("Bill Hohn", 427234, "23 years as a major league umpire", 56)],
    ),
    (
        2012,
        AFTER,
        "2013-02-25",
        "mlb_2013",
        RETIRED,
        [
            (
                "Derryl Cousins",
                427084,
                "a 34-year member of the Major League Umpiring staff",
                66,
            ),
            ("Tim Tschida", 427514, "a 27-year Major League Umpire", 52),
        ],
    ),
    (
        2012,
        AFTER,
        "2013-02-25",
        "mlb_2013",
        SUPERVISOR,
        [
            (
                "Ed Rapuano",
                427414,
                "22.5 years of Major League experience",
                55,
            )
        ],
    ),
    (
        2013,
        DURING,
        "2013-07-02",
        "mlb_runge",
        DISMISSED,
        [("Brian Runge", 427444, "a Major League umpire since 1999", 43)],
    ),
    (
        2013,
        AFTER,
        "2013-10-15",
        "mlb_bell",
        DIED,
        [("Wally Bell", 427026, "21 years of Major League experience", 48)],
    ),
    (
        2014,
        DURING,
        "2014-07-04",
        "mlb_2014_july",
        RETIRED,
        [("Gary Darling", 427097, "28 years of service", 56)],
    ),
    (
        2014,
        DURING,
        "2015-02-20",
        "mlb_2015",
        RETIRED,
        [("Tim McClelland", 427326, "32-plus years", None)],
    ),
    (
        2016,
        AFTER,
        "2017-02-21",
        "mlb_2017",
        RETIRED,
        [
            (
                "Bob Davidson",
                427099,
                "a 28-year Major League Umpire",
                64,
            ),
            (
                "John Hirschbeck",
                427229,
                "more than 33 years in the Majors",
                62,
            ),
            (
                "Tim Welke",
                427545,
                (
                    "a 33-year veteran in the Majors who missed the 2016 "
                    "season due to injury"
                ),
                59,
            ),
        ],
    ),
    (
        2016,
        AFTER,
        "2017-02-22",
        "mlb_2017_news",
        RETIRED,
        [("Jim Joyce", 427261, "a 29-year veteran", 61)],
    ),
    (
        2017,
        AFTER,
        "2018-02-23",
        "mlb_2018",
        RETIRED,
        [("Dale Scott", 427457, "32-year Major League Umpire", None)],
    ),
    (
        2019,
        DURING,
        "2019-07-18",
        "mlb_2019_july",
        RETIRED,
        [
            (
                "Mike DiMuro",
                427115,
                "20 years of Major League service",
                51,
            )
        ],
    ),
    (
        2019,
        AFTER,
        "2019-10-20",
        "mlb_cooper",
        DIED,
        [("Eric Cooper", 427081, "21-year Major League Umpire", 52)],
    ),
    (
        2019,
        AFTER,
        "2020-02-27",
        "mlb_2020",
        RETIRED,
        [
            ("Gary Cederstrom", 427058, "a 26-year Major League Umpire", None),
            ("Dana DeMuth", 427108, "a 36-year Major League Umpire", None),
        ],
    ),
    (
        2019,
        AFTER,
        "2020-02-27",
        "mlb_2020",
        SUPERVISOR,
        [
            (
                "Mike Everitt",
                427156,
                "a 21-year Major League career on the field",
                None,
            ),
            (
                "Jeff Kellogg",
                427269,
                "more than 27 years as a Major League Umpire",
                None,
            ),
        ],
    ),
    (
        2020,
        AFTER,
        "2021-02-09",
        "ap_2021",
        RETIRED,
        [
            (
                "Mike Winters",
                427552,
                "3,810 games in the regular season over 32 years",
                62,
            )
        ],
    ),
]
# Umpires promoted to the staff. Each announcement: first season on the
# staff, when, the day it was made public, the source, then everyone it
# names: name, MLB's id, the age the source gives (if any) and the
# source's words on his MLB games as a call-up before the promotion.
JOINED = [
    (
        2011,
        BEFORE,
        "2011-02-23",
        "ap_2011",
        [
            ("Scott Barry", 482608, None, ""),
            ("Brian Knight", 427286, None, ""),
        ],
    ),
    # No release found; MLB's biography page gives the season.
    (2011, BEFORE, None, "mlb_bios", [("Dan Bellino", 483564, None, "")]),
    (
        2012,
        BEFORE,
        "2012-04-05",
        "fox_2012",
        [("Todd Tichenor", 429805, 35, "530 major league games")],
    ),
    (
        2013,
        BEFORE,
        "2013-02-25",
        "mlb_2013",
        [
            ("Vic Carapazza", 483569, 33, "more than 300 regular season"),
            ("Manny Gonzalez", 484499, 33, "175 regular season games"),
            ("Alan Porter", 484198, 35, "300 games of regular season"),
        ],
    ),
    (
        2013,
        DURING,
        "2013-06-14",
        "mlb_2013_june",
        [("Chris Conroy", 482620, 38, "267 regular season games")],
    ),
    (
        2014,
        BEFORE,
        "2014-02-13",
        "mlb_2014",
        [
            ("Jordan Baker", 490319, 32, "199 regular season games"),
            ("Lance Barrett", 483561, 29, "237 big-league games"),
            ("Cory Blaser", 484183, 32, "346 Major League games"),
            ("Mike Estabrook", 482631, 37, "698 Major League games"),
            ("Mike Muchlinski", 483912, 36, "569 Major League games"),
            ("David Rackley", 482663, 32, "165 Major League games"),
            ("D.J. Reyburn", 482666, 37, "440 Major League games"),
        ],
    ),
    (
        2014,
        DURING,
        "2014-07-04",
        "mlb_2014_july",
        [("Quinn Wolcott", 511890, 28, "149 Major League games")],
    ),
    (
        2015,
        BEFORE,
        "2015-02-20",
        "mlb_2015",
        [
            ("Tripp Gibson", 503586, 33, "174 Major League games"),
            ("Will Little", 504381, 30, "198 Major League games"),
            ("Mark Ripperger", 483919, 34, "more than 200 Major League"),
        ],
    ),
    (
        2016,
        DURING,
        "2016-07-01",
        "mlb_2016_july",
        [("John Tumpane", 483630, 33, "")],
    ),
    (
        2017,
        BEFORE,
        "2017-02-21",
        "mlb_2017",
        [
            ("Adam Hamari", 503077, 33, "485 Major League regular season"),
            ("Pat Hoberg", 573596, 30, "371 Major League games"),
            ("Gabe Morales", 573597, 32, "420 Major League games"),
            ("Carlos Torres", 547380, 38, "179 regular season games"),
        ],
    ),
    (
        2018,
        BEFORE,
        "2018-02-23",
        "mlb_2018",
        [("Stu Scheurwater", 521889, 34, "268 Major League games")],
    ),
    (
        2019,
        DURING,
        "2019-07-18",
        "mlb_2019_july",
        [("Chad Whitson", 489985, 37, "399 regular season games")],
    ),
    (
        2020,
        BEFORE,
        "2020-02-27",
        "mlb_2020",
        [
            ("Ryan Blakney", 503502, 34, "more than 600 assignments"),
            ("Ramon De Jesus", 594151, 36, "more than 380 assignments"),
            ("Nic Lentz", 544728, 30, "more than 500 assignments"),
            ("Chris Segal", 503490, 37, "more than 650 assignments"),
            ("Jansen Visconti", 596740, 32, "more than 250 assignments"),
        ],
    ),
]
# Umpires who worked a full season and then no more, but are not on the
# list: why not. Checked against MLB's releases, AP and ESPN.
NOT_LISTED = {
    427087: "retired after 2010 (AP, 23 February 2011): before 2011",
    427419: "retired after 2010 (AP, 23 February 2011): before 2011",
    427454: ("no MLB, AP or ESPN source on how or when he left: left empty"),
    482613: "no source says he was on the full-time staff",
    489942: "call-up: in no promotion release",
    489954: "call-up: in no promotion release",
    524988: "call-up: in no promotion release",
    427361: "on the staff until after 2022 (staff_changes.py)",
}


def left_rows(announcement: tuple) -> list[dict]:
    """Return one row for each umpire an announcement says has left."""
    season, when, day, source, kind, names = announcement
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
            "age_in_source": age,
        }
        for name, official_id, service, age in names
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
            "age_in_source": age,
            "call_up_games_in_source": games,
        }
        for name, official_id, age, games in names
    ]


def typed_rows() -> pd.DataFrame:
    """Return the typed-in changes as one table, one row a person."""
    rows = []
    for announcement in LEFT:
        rows += left_rows(announcement)
    for announcement in JOINED:
        rows += joined_rows(announcement)
    people = pd.DataFrame(rows)
    people["official_id"] = people["official_id"].astype("Int64")
    people["source_name"] = people["source"].map(lambda key: SOURCES[key][0])
    people["source_url"] = people["source"].map(lambda key: SOURCES[key][1])
    people["source_is_mlb"] = ~people["source"].isin(AP_SOURCES)
    return people


def plain(name: str) -> str:
    """Return a name without accents, for a second try at matching."""
    letters = unicodedata.normalize("NFKD", name)
    return "".join(c for c in letters if not unicodedata.combining(c))


def retrosheet_dates(career: pd.DataFrame) -> pd.DataFrame:
    """Return each umpire's birth and debut dates from Retrosheet.

    The match is by name, as in build_umpires.py; a name with an accent
    is tried again without it. An umpire with no single match has no
    dates.
    """
    records = build_umpires.load_retrosheet_umpires()
    names = career.groupby("official_id")["official_name"].agg(set)
    rows = []
    for official_id, forms in names.items():
        found = {}
        for form in forms:
            for key in {form, plain(form)}:
                found.update(records.get(build_umpires.clean_name(key), {}))
        record = next(iter(found.values())) if len(found) == 1 else {}
        rows.append(
            {
                "official_id": official_id,
                "birth_date": record.get("birth_date"),
                "mlb_debut_date": record.get("mlb_debut_date"),
            }
        )
    dates = pd.DataFrame(rows)
    for column in ("birth_date", "mlb_debut_date"):
        dates[column] = pd.to_datetime(dates[column])
    return dates


def facts_table(career: pd.DataFrame) -> pd.DataFrame:
    """Return each umpire's birth date and first MLB season."""
    dates = retrosheet_dates(career)
    first = umpire_experience.first_seasons(career, dates)
    facts = first[["official_id", "birth_date", "first_mlb_season"]].copy()
    facts["birth_date"] = facts["birth_date"].dt.strftime("%Y-%m-%d")
    return facts


def people_table(facts: pd.DataFrame) -> pd.DataFrame:
    """Return everyone who left or joined, with age and years in MLB."""
    people = staff_changes.with_people_facts(typed_rows(), facts)
    # The age a source gives is credited to that source.
    stated = people["stated_age"].notna()
    people["stated_age_source"] = people["source_name"].where(stated, "")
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
                "left_retired": int((left["kind"] == RETIRED).sum()),
                "left_to_supervisor_job": int(
                    (left["kind"] == SUPERVISOR).sum()
                ),
                "left_during_the_season": int(
                    (left["timing"] == DURING).sum()
                ),
                "left_mean_age": left_age.mean(),
                "left_youngest": left_age.min(),
                "left_oldest": left_age.max(),
                "left_under_55": int((left_age < OLDER_AGE).sum()),
                "left_mean_years_in_mlb": left["years_in_mlb"].mean(),
                "died": int((here["kind"] == DIED).sum()),
                "dismissed": int((here["kind"] == DISMISSED).sum()),
                "joined": len(joined),
                "joined_during_the_season": int(
                    (joined["timing"] == DURING).sum()
                ),
                "joined_mean_age": joined_age.mean(),
                "joined_mean_years_in_mlb": joined["years_in_mlb"].mean(),
            }
        )
    return pd.DataFrame(out)


def older_staff(
    people: pd.DataFrame, worked: pd.DataFrame, season: int
) -> pd.DataFrame:
    """Return the umpires aged 55 and over who were on the staff.

    The rule of staff_changes.older_staff: an umpire counts if he was 55
    or over on 1 January and either worked the plate that season or had
    not left yet. Here "worked the plate" is one or more plate games in
    career_plate_games.csv, as our pitch tables start in 2021.
    """
    here = worked.loc[
        worked["season"] == season, ["official_id", "birth_date"]
    ].assign(leaves=np.nan)
    leavers = people[people["kind"].isin(LEAVING)]
    still = leavers.loc[
        leavers["season"] >= season, ["official_id", "name", "birth_date"]
    ].assign(leaves=leavers["season"])
    staff = pd.concat([still, here], ignore_index=True)
    staff = staff[~staff["official_id"].duplicated()].copy()
    day = pd.Series(f"{season}{NEW_YEAR}", index=staff.index)
    staff["age"] = full_years(staff["birth_date"], day)
    return staff[(staff["age"] >= OLDER_AGE).fillna(False)]


def worked_table(career: pd.DataFrame, facts: pd.DataFrame) -> pd.DataFrame:
    """Return the umpire-seasons with a plate game, with birth dates."""
    worked = career.loc[
        career["plate_games"] > 0, ["official_id", "season"]
    ].merge(facts[["official_id", "birth_date"]], on="official_id")
    return worked


def exit_rate_table(
    people: pd.DataFrame, worked: pd.DataFrame, study: pd.DataFrame
) -> pd.DataFrame:
    """Return the share of older umpires who left after each season.

    2011 to 2020 are worked out here; 2021 to 2026 are staff_changes.py's
    table as it is.
    """
    out = []
    for season in range(FIRST_SEASON, LAST_SEASON + 1):
        staff = older_staff(people, worked, season)
        gone = int((staff["leaves"] == season).sum())
        out.append(
            {
                "season": season,
                "umpires_55_and_over": len(staff),
                "left": gone,
                "share_who_left": gone / len(staff),
                "mean_age": staff["age"].astype(float).mean(),
                "from": "staff_changes_before.py",
            }
        )
    study = study.assign(**{"from": "staff_changes.py"})
    rates = pd.concat([pd.DataFrame(out), study], ignore_index=True)
    rates["reported_only"] = rates["season"] == STUDY_LAST
    return rates


def left_by_season(
    by_season: pd.DataFrame, study: pd.DataFrame
) -> pd.DataFrame:
    """Set the count of those who left, every season 2011 to 2026."""
    before = by_season[["season", "left", "left_mean_age"]].assign(
        left_reported_only=0, **{"from": "staff_changes_before.py"}
    )
    after = study[
        ["season", "left", "left_mean_age", "left_reported_only"]
    ].assign(**{"from": "staff_changes.py"})
    return pd.concat([before, after], ignore_index=True)


def check_table(career: pd.DataFrame, people: pd.DataFrame) -> pd.DataFrame:
    """Find every full-season umpire who stopped, and where he is.

    An umpire counts if he worked 100 or more games in a season from
    2010 on and no game in a later season; and also any umpire whose
    last game came in 2010 to 2020 after a full season some time before.
    Each is matched to the list by MLB's id.
    """
    last = career.groupby("official_id")["season"].max()
    full = career[career["games_worked"] >= FULL_SEASON_GAMES]
    last_full = full.groupby("official_id")["season"].max()
    keep = last.index.isin(last_full.index) & last.between(
        FIRST_SEASON - 1, LAST_SEASON
    )
    names = career.groupby("official_id")["official_name"].last()
    check = pd.DataFrame(
        {
            "official_id": last.index[keep],
            "official_name": names[last.index[keep]].to_numpy(),
            "last_season_with_games": last[keep].to_numpy(),
            "last_full_season": last_full[last.index[keep]].to_numpy(),
        }
    )
    check["stopped_after_a_full_season"] = (
        check["last_season_with_games"] == check["last_full_season"]
    )
    listed = people[people["change"] == "left"].set_index("official_id")
    check["listed_season"] = check["official_id"].map(listed["season"])
    check["listed_kind"] = check["official_id"].map(listed["kind"])
    check["why_not_listed"] = check["official_id"].map(NOT_LISTED)
    check["why_not_listed"] = check["why_not_listed"].where(
        check["listed_season"].isna(), ""
    )
    return check.sort_values(["last_season_with_games", "official_name"])


def age_check_table(people: pd.DataFrame) -> pd.DataFrame:
    """Set the ages a source gives beside the ages from birth dates.

    The source gives the age on the day it was published, so the age
    from the birth date is counted on that same day here.
    """
    both = people[
        people["age_in_source"].notna()
        & people["birth_date"].notna()
        & people["made_public"].notna()
    ]
    on_the_day = full_years(both["birth_date"], both["made_public"])
    keep = ["name", "change", "season", "made_public", "birth_date"]
    check = both[keep].assign(
        age_in_source=both["age_in_source"].astype("Int64"),
        age_from_birth_date_that_day=on_the_day,
    )
    same = check["age_in_source"] == check["age_from_birth_date_that_day"]
    return check.assign(same=same).reset_index(drop=True)


def build(
    tier_tables: dict[str, pd.DataFrame] | None = None,
) -> dict[str, pd.DataFrame]:
    """Build every table, keyed by the name of the CSV it is saved as."""
    study = staff_changes.build(tier_tables)
    career = umpire_experience.load_career()
    facts = facts_table(career)
    people = people_table(facts)
    by_season = season_table(people)
    worked = worked_table(career, facts)
    return {
        "staff_changes_2011_2020": people,
        "staff_changes_2011_2020_by_season": by_season,
        "staff_exit_rate_by_age_2011_2026": exit_rate_table(
            people, worked, study["staff_exit_rate_by_age"]
        ),
        "staff_left_by_season_2011_2026": left_by_season(
            by_season, study["staff_changes_by_season"]
        ),
        "staff_changes_2011_2020_check": check_table(career, people),
        "staff_age_check_2011_2020": age_check_table(people),
    }


def period_mean(counts: pd.DataFrame, first: int, last: int) -> float:
    """Return the average count of those who left in some seasons."""
    part = counts[counts["season"].between(first, last)]
    return part["left"].mean()


def plot_left(counts: pd.DataFrame) -> Figure:
    """Draw how many umpires left the staff, every season 2011 to 2026."""
    seasons = counts["season"].to_list()
    left = counts["left"].to_list()
    fig, ax = plot_style.new_figure(width=10.5, height=5.3, top=0.72)
    fig.subplots_adjust(bottom=0.2)
    places = list(range(len(seasons)))
    ax.set_xlim(-0.6, len(seasons) - 0.4)
    ax.set_ylim(0, max(left) * 1.2)
    blue = plot_style.SERIES[0]
    pale = plot_style.TIER_COLORS[5]
    reported = counts["left_reported_only"] > 0
    colors = [pale if only else blue for only in reported]
    plot_style.rounded_columns(ax, places, left, colors, width=0.55)
    plot_style.label_columns(ax, places, left, [f"{n}" for n in left])
    before = period_mean(counts, FIRST_SEASON, LAST_SEASON)
    study = period_mean(counts, STUDY_FIRST, STUDY_LAST - 1)
    for first, last, mean in (
        (FIRST_SEASON, LAST_SEASON, before),
        (STUDY_FIRST, STUDY_LAST - 1, study),
    ):
        ax.hlines(
            mean,
            seasons.index(first) - 0.4,
            seasons.index(last) + 0.4,
            color=plot_style.INK,
            linewidth=1.4,
            linestyle=(0, (4, 3)),
            zorder=1,
        )
    ax.set_xticks(places, [f"{season}" for season in seasons])
    ax.tick_params(axis="x", labelsize=10, colors=plot_style.INK)
    ax.set_yticks([])
    ax.grid(False)
    ax.legend(
        handles=[
            Patch(color=blue, label="Left the staff (announced)"),
            Patch(color=pale, label="Reported to leave, not yet announced"),
            Line2D(
                [],
                [],
                color=plot_style.INK,
                linestyle=(0, (4, 3)),
                label="Average of the seasons under the line",
            ),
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
        "Left = retired or moved to a supervisor job; the season is his "
        "last on the staff. Two deaths (2013, 2019) and one dismissal "
        "(2013) are not counted.\nSources: MLB press releases and "
        "MLB.com; AP or FOX Sports where MLB has none. 2026: a USA TODAY "
        f"report of 5 July {STUDY_LAST}.",
        fontsize=9,
        color=plot_style.INK_MUTED,
        ha="left",
        va="bottom",
    )
    title = "Umpires who left MLB's staff, by season"
    if study > before + 1:
        title = (
            "Umpires left the staff more often in 2021 to 2025 than in "
            "the ten seasons before"
        )
    plot_style.add_title(
        fig,
        title,
        f"Umpires who left the full-time staff, {FIRST_SEASON} to "
        f"{STUDY_LAST}: {before:.1f} a season in {FIRST_SEASON} to "
        f"{LAST_SEASON}, {study:.1f} in {STUDY_FIRST} to {STUDY_LAST - 1}.",
    )
    return fig


def plot_exit_rate(rates: pd.DataFrame) -> Figure:
    """Draw the share of umpires aged 55 and over who left, by season."""
    seasons = rates["season"].to_list()
    share = (rates["share_who_left"] * 100).to_list()
    fig, ax = plot_style.new_figure(width=10.5, height=5.3, top=0.76)
    fig.subplots_adjust(bottom=0.2)
    places = list(range(len(seasons)))
    ax.set_xlim(-0.6, len(seasons) - 0.4)
    ax.set_ylim(0, max(share) * 1.22)
    blue = plot_style.SERIES[0]
    pale = plot_style.TIER_COLORS[5]
    colors = [pale if only else blue for only in rates["reported_only"]]
    plot_style.rounded_columns(ax, places, share, colors, width=0.55)
    labels = [
        f"{value:.0f}%\n{int(row.left)} of {int(row.umpires_55_and_over)}"
        for value, row in zip(share, rates.itertuples(), strict=True)
    ]
    plot_style.label_columns(ax, places, share, labels)
    ax.set_xticks(places, [f"{season}" for season in seasons])
    ax.tick_params(axis="x", labelsize=10, colors=plot_style.INK)
    ax.set_yticks([])
    ax.grid(False)
    fig.text(
        0.02,
        0.03,
        "Umpires 55 or over on 1 January who were on the staff that "
        "season; left = retired or moved to a supervisor job during or "
        "after it. 2020: eight older umpires sat out the short season and "
        "came back, so are not counted.\nLighter: the 2026 retirements are "
        "a USA TODAY report, not yet announced by MLB. 2021 to 2026 are "
        "notebook 44's numbers.",
        fontsize=9,
        color=plot_style.INK_MUTED,
        ha="left",
        va="bottom",
    )
    newest = rates.iloc[-1]
    earlier = rates.iloc[:-1]
    top = earlier.loc[earlier["share_who_left"].idxmax()]
    if newest["share_who_left"] > top["share_who_left"]:
        title = (
            f"No season since {FIRST_SEASON} lost as large a share of its "
            f"older umpires as {STUDY_LAST}"
        )
    else:
        title = (
            f"Older umpires left at the {STUDY_LAST} rate before: "
            f"{top['share_who_left']:.0%} in {int(top['season'])}"
        )
    plot_style.add_title(
        fig,
        title,
        f"Of the umpires aged {OLDER_AGE} and over, the share who left "
        f"during or after each season, {FIRST_SEASON} to {STUDY_LAST}.",
    )
    return fig


def make_figures(tables: dict[str, pd.DataFrame]) -> dict[str, Figure]:
    """Draw and save every chart, and return them by name."""
    figures = {
        "staff_left_2011_2026": plot_left(
            tables["staff_left_by_season_2011_2026"]
        ),
        "staff_exit_rate_55_2011_2026": plot_exit_rate(
            tables["staff_exit_rate_by_age_2011_2026"]
        ),
    }
    for name, fig in figures.items():
        path = plot_style.save_figure(fig, name)
        print(f"saved {path.relative_to(PROJECT_DIR)}")
    return figures


def answers(tables: dict[str, pd.DataFrame]) -> list[str]:
    """Answer Prof. Williams' three questions in plain sentences."""
    people = tables["staff_changes_2011_2020"]
    counts = tables["staff_left_by_season_2011_2026"]
    rates = tables["staff_exit_rate_by_age_2011_2026"]
    before = people[people["kind"].isin(LEAVING)]
    ten = counts[counts["season"].between(FIRST_SEASON, LAST_SEASON)]
    study = counts[counts["season"].between(STUDY_FIRST, STUDY_LAST - 1)]
    age_before = before["age"].astype(float).mean()
    ages = study["left"] * study["left_mean_age"]
    age_study = ages.sum() / study["left"].sum()
    old = rates[rates["season"] < STUDY_FIRST]
    top = old.loc[old["share_who_left"].idxmax()]
    newest = rates[rates["season"] == STUDY_LAST].iloc[0]
    ten_words = f"{FIRST_SEASON} to {LAST_SEASON}"
    study_words = f"{STUDY_FIRST} to {STUDY_LAST - 1}"
    return [
        (
            f"In {ten_words}, {ten['left'].sum()} umpires left the staff, "
            f"{ten['left'].mean():.1f} a season (from {ten['left'].min()} "
            f"to {ten['left'].max()}). In {study_words}, "
            f"{study['left'].sum()} left, {study['left'].mean():.1f} a "
            "season."
        ),
        (
            f"Average age at leaving: {age_before:.1f} in {ten_words}, "
            f"{age_study:.1f} in {study_words}."
        ),
        (
            f"Highest share of umpires aged {OLDER_AGE} and over who left "
            f"before {STUDY_FIRST}: {top['share_who_left']:.0%} in "
            f"{int(top['season'])} ({int(top['left'])} of "
            f"{int(top['umpires_55_and_over'])}); in {STUDY_LAST}: "
            f"{newest['share_who_left']:.0%} ({int(newest['left'])} of "
            f"{int(newest['umpires_55_and_over'])})."
        ),
    ]


def main() -> None:
    """Build the tables and charts, save them and print a summary."""
    tables = build()
    umpire_tiers.save(tables)
    for fig in make_figures(tables).values():
        plt.close(fig)
    for name in (
        "staff_changes_2011_2020_by_season",
        "staff_exit_rate_by_age_2011_2026",
        "staff_changes_2011_2020_check",
        "staff_age_check_2011_2020",
    ):
        print()
        print(
            tables[name].to_string(index=False, float_format="{:.3f}".format)
        )
    print()
    for line in answers(tables):
        print(line)


if __name__ == "__main__":
    main()
