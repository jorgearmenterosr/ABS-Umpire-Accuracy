"""How consistent umpires are, and whether accuracy is bell-shaped.

Three questions
1. Is umpire accuracy bell-shaped (a normal distribution)?
2. Does an umpire's accuracy carry over from one season to the next?
3. Which umpires hold their level, and which move around?

Each season is graded on its own strike zone. So an umpire is compared
with the league of the same season: his share of calls right minus the
league's, in points ("accuracy above league").

Tables (reports/tables)
- accuracy_distribution.csv: the shape of umpire accuracy every season,
  beside what a normal curve gives.
- season_to_season.csv: every umpire and pair of seasons in a row.
- season_to_season_summary.csv: how well one season predicts the next.
- tier_moves.csv: where the umpires of each tier are the next season.
- umpire_history.csv: one row per umpire: every season's accuracy and
  tier, his average, his swing between seasons and his trend.
- game_to_game_by_tier.csv: how much an umpire's accuracy moves from
  game to game, by tier and season.

Figures (reports/figures)
- accuracy_distribution.png
- accuracy_this_season_vs_next.png
- tier_moves.png
- slide_steadiest_umpires.png: the steadiest umpires and the biggest
  movers, as a table picture for a slide.

Run from the project folder:  python src/umpire_consistency.py
"""

import math

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from matplotlib.ticker import MultipleLocator

import plot_style
import slide_tables
import umpire_tiers
from umpire_tiers import NEW_ZONE_FIRST_SEASON, TIER_NAMES, UMPIRE_SEASON, Z_95

PROJECT_DIR = plot_style.PROJECT_DIR
ALL_SEASONS = "all seasons"
ALL_PAIRS = "all pairs"
OLD_PAIRS = "old-zone pairs"
ALL_UMPIRES = "All umpires"
# What a perfect normal curve holds within 1 and 2 standard deviations.
NORMAL_WITHIN_1_SD = 0.6827
NORMAL_WITHIN_2_SD = 0.9545
TWO_SD = 2
NORMAL_EXCESS = 3
SIMULATIONS = 10_000
SEED = 2026
ALPHA = 0.05
# A correlation's range is worked out on n - 3 (Fisher's method).
FISHER_LOSS = 3
MIN_SEASONS_FOR_SWING = 2
MIN_SEASONS_FOR_TREND = 3
MIN_SEASONS_FOR_LIST = 5
TOP_TIERS = (1, 2)
BOTTOM_TIERS = (4, 5)
PAIR_COLUMNS = [
    "season",
    "official_id",
    "official_name",
    "plate_games",
    "accuracy",
    "aal_pp",
    "tier",
    "rank_in_season",
]
WIDE_COLUMNS = {"accuracy": "accuracy", "aal_pp": "aal_pp", "tier": "tier"}
# The dot chart: how wide a stack of dots is, in points of accuracy.
BIN_PP = 0.2
DOT_AREA = 150
PAIR_DOT_AREA = 46
DARK_CELL = 0.42
# The table picture: how many umpires a panel lists.
SLIDE_ROWS = 8
SLIDE_WIDTH = 12.5
STEADY_PANELS = {"Steadiest umpires": True, "Biggest movers": False}


def jarque_bera(values: np.ndarray) -> np.ndarray:
    """Return the Jarque-Bera number of each row: 0 is a perfect bell.

    It adds up how lopsided the values are (skew) and how heavy their
    tails are (kurtosis). The last axis holds the umpires.
    """
    centre = values.mean(axis=-1, keepdims=True)
    spread = values.std(axis=-1, keepdims=True)
    z = (values - centre) / spread
    skew = (z**3).mean(axis=-1)
    excess = (z**4).mean(axis=-1) - NORMAL_EXCESS
    return values.shape[-1] / 6 * (skew**2 + excess**2 / 4)


def shape_row(label: str, points: pd.Series, rng: np.random.Generator) -> dict:
    """Describe the shape of one set of umpires' accuracy.

    p_value is how often a true bell curve of this many umpires looks
    at least this far from a bell, found by drawing 10,000 of them.
    """
    values = points.to_numpy(dtype=float)
    z = (values - values.mean()) / values.std()
    observed = float(jarque_bera(values))
    drawn = jarque_bera(rng.standard_normal((SIMULATIONS, len(values))))
    p_value = float((drawn >= observed).mean())
    return {
        "season": label,
        "umpires": len(values),
        "sd_pp": values.std(ddof=1),
        "lowest_pp": values.min(),
        "highest_pp": values.max(),
        "skew": float((z**3).mean()),
        "excess_kurtosis": float((z**4).mean() - NORMAL_EXCESS),
        "share_within_1_sd": float((np.abs(z) <= 1).mean()),
        "normal_within_1_sd": NORMAL_WITHIN_1_SD,
        "share_within_2_sd": float((np.abs(z) <= TWO_SD).mean()),
        "normal_within_2_sd": NORMAL_WITHIN_2_SD,
        "jarque_bera": observed,
        "p_value": p_value,
        "bell_shaped": p_value > ALPHA,
    }


def distribution_table(tiers: pd.DataFrame) -> pd.DataFrame:
    """Return the shape of umpire accuracy every season.

    The numbers are accuracy above league, in points. The last row puts
    all seasons together after setting each season on its own scale.
    """
    pool = tiers[tiers["qualifies"]]
    rng = np.random.default_rng(SEED)
    rows = []
    for season, group in pool.groupby("season"):
        row = shape_row(str(season), group["aal_pp"], rng)
        row["mean_accuracy"] = group["accuracy"].mean()
        rows.append(row)
    by_season = pool.groupby("season")["aal_pp"]
    scaled = (pool["aal_pp"] - by_season.transform("mean")) / (
        by_season.transform("std")
    )
    together = shape_row(ALL_SEASONS, scaled, rng)
    # The scaled numbers are not in points, so these three stay empty.
    together.update(sd_pp=np.nan, lowest_pp=np.nan, highest_pp=np.nan)
    rows.append(together)
    table = pd.DataFrame(rows)
    return table[["season", "umpires", "mean_accuracy", *table.columns[2:-1]]]


def season_pairs(tiers: pd.DataFrame) -> pd.DataFrame:
    """Return every umpire's pair of seasons in a row.

    Only umpires with 10 or more plate games in both seasons.
    """
    pool = tiers.loc[tiers["qualifies"], PAIR_COLUMNS]
    following = pool.drop(columns="official_name")
    following = following.assign(season=following["season"] - 1)
    pairs = pool.merge(
        following, on=UMPIRE_SEASON, suffixes=("_from", "_to")
    ).rename(columns={"season": "season_from"})
    pairs = pairs.astype({"tier_from": int, "tier_to": int})
    pairs.insert(1, "season_to", pairs["season_from"] + 1)
    pairs["aal_change_pp"] = pairs["aal_pp_to"] - pairs["aal_pp_from"]
    pairs["tier_step"] = pairs["tier_to"] - pairs["tier_from"]
    return pairs.sort_values(["season_from", "rank_in_season_from"])


def correlation_range(correlation: float, pairs: int) -> tuple[float, float]:
    """Return the 95% range of a correlation (Fisher's method)."""
    half_width = Z_95 / math.sqrt(pairs - FISHER_LOSS)
    centre = math.atanh(correlation)
    return math.tanh(centre - half_width), math.tanh(centre + half_width)


def summary_row(label: str, pairs: pd.DataFrame) -> dict:
    """Summarise how well one season predicts the next.

    A correlation of 1 would mean nobody moves; 0 would mean a season
    says nothing about the next one.
    """
    correlation = pairs["aal_pp_from"].corr(pairs["aal_pp_to"])
    low, high = correlation_range(correlation, len(pairs))
    step = pairs["tier_step"].abs()
    same_by_chance, within_one_by_chance = umpire_tiers.chance_shares(pairs)
    top = pairs[pairs["tier_from"].isin(TOP_TIERS)]
    bottom = pairs[pairs["tier_from"].isin(BOTTOM_TIERS)]
    same_side = (pairs["aal_pp_from"] > 0) == (pairs["aal_pp_to"] > 0)
    return {
        "seasons": label,
        "umpires": len(pairs),
        "correlation": correlation,
        "correlation_low": low,
        "correlation_high": high,
        "typical_change_pp": pairs["aal_change_pp"].abs().median(),
        "same_side_of_league_share": float(same_side.mean()),
        "same_tier_share": float((step == 0).mean()),
        "same_tier_by_chance": same_by_chance,
        "within_one_tier_share": float((step <= 1).mean()),
        "within_one_tier_by_chance": within_one_by_chance,
        "top_quarter_above_league_next": float((top["aal_pp_to"] > 0).mean()),
        "bottom_quarter_below_league_next": float(
            (bottom["aal_pp_to"] < 0).mean()
        ),
    }


def summary_table(pairs: pd.DataFrame) -> pd.DataFrame:
    """Return the carry-over for every pair of seasons and all together."""
    rows = [
        summary_row(f"{season_from}-{season_from + 1}", group)
        for season_from, group in pairs.groupby("season_from")
    ]
    old = pairs[pairs["season_to"] < NEW_ZONE_FIRST_SEASON]
    rows.append(summary_row(OLD_PAIRS, old))
    rows.append(summary_row(ALL_PAIRS, pairs))
    return pd.DataFrame(rows)


def moves_table(pairs: pd.DataFrame) -> pd.DataFrame:
    """Count where the umpires of each tier are the next season."""
    moves = (
        pairs.groupby(["tier_from", "tier_to"])
        .size()
        .rename("umpires")
        .reset_index()
    )
    in_tier = moves.groupby("tier_from")["umpires"].transform("sum")
    moves["share_of_tier"] = moves["umpires"] / in_tier
    return moves


def constant_level_p(aal: np.ndarray, se: np.ndarray) -> float:
    """Return how likely swings this big are if his level never moved.

    Each season counts by how sure it is. The test number follows a
    chi-square curve, worked out with the Wilson-Hilferty formula.
    """
    weights = 1 / se**2
    centre = (weights * aal).sum() / weights.sum()
    q = (weights * (aal - centre) ** 2).sum()
    freedom = len(aal) - 1
    spread = 2 / (9 * freedom)
    z = ((q / freedom) ** (1 / 3) - (1 - spread)) / math.sqrt(spread)
    return 0.5 * math.erfc(z / math.sqrt(2))


def history_row(group: pd.DataFrame) -> dict:
    """Summarise one umpire's seasons: his level, swing and trend.

    swing_pp is how much his accuracy above league moves between
    seasons (standard deviation). chance_swing_pp is the swing chance
    alone would give an umpire whose true level never moves.
    """
    group = group.sort_values("season")
    aal = group["aal_pp"].to_numpy()
    seasons = group["season"].to_numpy()
    se = group["se_game_pp"].to_numpy()
    row = {
        "official_name": group["official_name"].iloc[0],
        "seasons": len(group),
        "first_season": int(seasons[0]),
        "last_season": int(seasons[-1]),
        "plate_games": int(group["plate_games"].sum()),
        "mean_aal_pp": aal.mean(),
        "best_tier": int(group["tier"].min()),
        "worst_tier": int(group["tier"].max()),
    }
    if len(group) >= MIN_SEASONS_FOR_SWING:
        p_value = constant_level_p(aal, se)
        row["swing_pp"] = aal.std(ddof=1)
        row["chance_swing_pp"] = math.sqrt((se**2).mean())
        row["p_level_never_moved"] = p_value
        row["moved_for_sure"] = p_value < ALPHA
    if len(group) >= MIN_SEASONS_FOR_TREND:
        row["trend_pp_per_season"] = np.polyfit(seasons, aal, 1)[0]
    return row


def history_table(tiers: pd.DataFrame) -> pd.DataFrame:
    """Return one row per umpire with every season side by side."""
    pool = tiers[tiers["qualifies"]].astype({"tier": int})
    rows = [
        {"official_id": umpire, **history_row(group)}
        for umpire, group in pool.groupby("official_id")
    ]
    table = pd.DataFrame(rows)
    seasons = sorted(pool["season"].unique())
    tier_wide = pool.pivot(
        index="official_id", columns="season", values="tier"
    )
    table["tiers_by_season"] = [
        " ".join(
            "-" if pd.isna(tier) else f"{int(tier)}"
            for tier in tier_wide.loc[umpire, seasons]
        )
        for umpire in table["official_id"]
    ]
    for column, prefix in WIDE_COLUMNS.items():
        wide = pool.pivot(
            index="official_id", columns="season", values=column
        ).add_prefix(f"{prefix}_")
        table = table.merge(wide, left_on="official_id", right_index=True)
    listed = table["seasons"] >= MIN_SEASONS_FOR_LIST
    table["steadiness_rank"] = table.loc[listed, "swing_pp"].rank(
        method="first"
    )
    return table.sort_values("mean_aal_pp", ascending=False).reset_index(
        drop=True
    )


def game_spread_table(tiers: pd.DataFrame) -> pd.DataFrame:
    """Return how much accuracy moves from game to game, by tier.

    game_sd_pp is the standard deviation of an umpire's accuracy over
    his games, in points, averaged over the umpires of the group.
    """
    pool = tiers[tiers["qualifies"]].astype({"tier": int})
    numbers = {
        "umpires": ("official_id", "size"),
        "game_sd_pp": ("game_sd_pp", "mean"),
        "worst_game": ("worst_game", "mean"),
        "best_game": ("best_game", "mean"),
    }
    by_tier = pool.groupby(["season", "tier"]).agg(**numbers).reset_index()
    by_tier.insert(2, "tier_name", by_tier["tier"].map(TIER_NAMES))
    league = pool.groupby("season").agg(**numbers).reset_index()
    league.insert(1, "tier_name", ALL_UMPIRES)
    table = pd.concat([by_tier, league], ignore_index=True)
    return table.sort_values(["season", "tier"]).reset_index(drop=True)


def plot_distribution(tiers: pd.DataFrame, title: str) -> Figure:
    """Draw every umpire of the newest season as a dot under a bell."""
    season = int(tiers["season"].max())
    pool = tiers[tiers["qualifies"] & (tiers["season"] == season)]
    points = pool["accuracy"] * 100
    stack = (np.floor(points / BIN_PP) + 0.5) * BIN_PP
    dots = pool.assign(stack=stack).sort_values(["stack", "tier"])
    dots["level"] = dots.groupby("stack").cumcount() + 0.5
    fig, ax = plot_style.new_figure(height=4.9, top=0.7)
    fig.subplots_adjust(bottom=0.1)
    for tier, group in dots.groupby("tier"):
        ax.scatter(
            group["stack"],
            group["level"],
            s=DOT_AREA,
            color=plot_style.TIER_COLORS[int(tier)],
            edgecolor=plot_style.SURFACE,
            linewidth=1.5,
            label=f"Tier {int(tier)}",
            zorder=3,
        )
    centre = points.mean()
    spread = points.std(ddof=1)
    across = np.linspace(points.min() - 0.5, points.max() + 0.5, 200)
    height = np.exp(-0.5 * ((across - centre) / spread) ** 2) / (
        spread * math.sqrt(2 * math.pi)
    )
    ax.plot(
        across,
        height * len(points) * BIN_PP,
        color=plot_style.INK_SECONDARY,
        linewidth=2,
        label="Normal curve",
        zorder=2,
    )
    ax.set_ylim(0, dots["level"].max() + 1.5)
    ax.yaxis.set_major_locator(MultipleLocator(2))
    ax.xaxis.set_major_locator(MultipleLocator(0.5))
    ax.xaxis.set_major_formatter(lambda value, _: f"{value:.1f}%")
    ax.legend(
        loc="lower left",
        bbox_to_anchor=(0.008, 0.71),
        bbox_transform=fig.transFigure,
        ncol=6,
        frameon=False,
        fontsize=10,
        labelcolor=plot_style.INK_SECONDARY,
        columnspacing=1.4,
        handletextpad=0.3,
    )
    plot_style.add_title(
        fig,
        title,
        f"Each dot is one plate umpire in {season}, placed by his share of "
        "calls right.\nThe line is a normal curve with the same average "
        "and spread.",
    )
    return fig


def plot_carry_over(
    pairs: pd.DataFrame, summary: pd.DataFrame, title: str
) -> Figure:
    """Draw each umpire's accuracy in one season against the next."""
    newest = int(pairs["season_to"].max())
    is_old = pairs["season_to"] < NEW_ZONE_FIRST_SEASON
    groups = {
        "Two old-zone seasons in a row": pairs[is_old],
        f"{newest - 1} to {newest}": pairs[~is_old],
    }
    reach = pairs[["aal_pp_from", "aal_pp_to"]].abs().to_numpy().max() * 1.08
    fig, ax = plot_style.new_figure(height=5.4, top=0.74)
    fig.subplots_adjust(left=0.11, bottom=0.14)
    ax.grid(axis="x", color=plot_style.GRID, linewidth=1)
    ax.plot(
        [-reach, reach],
        [-reach, reach],
        color=plot_style.BASELINE,
        linewidth=1.2,
        zorder=2,
    )
    for index, (name, group) in enumerate(groups.items()):
        ax.scatter(
            group["aal_pp_from"],
            group["aal_pp_to"],
            s=PAIR_DOT_AREA,
            color=plot_style.SERIES[index],
            edgecolor=plot_style.SURFACE,
            linewidth=1,
            label=name,
            zorder=3,
        )
    ax.set_xlim(-reach, reach)
    ax.set_ylim(-reach, reach)
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_formatter(
            lambda value, _: "0" if value == 0 else f"{value:+.0f}"
        )
        axis.set_major_locator(MultipleLocator(1))
    ax.set_xlabel(
        "Accuracy above the league in one season (points)",
        fontsize=10,
        color=plot_style.INK_SECONDARY,
        labelpad=8,
    )
    ax.set_ylabel(
        "The next season (points)",
        fontsize=10,
        color=plot_style.INK_SECONDARY,
        labelpad=8,
    )
    ax.legend(
        loc="lower left",
        bbox_to_anchor=(0.008, 0.755),
        bbox_transform=fig.transFigure,
        ncol=2,
        frameon=False,
        fontsize=10,
        labelcolor=plot_style.INK_SECONDARY,
        columnspacing=1.6,
        handletextpad=0.3,
    )
    row = summary.set_index("seasons").loc[ALL_PAIRS]
    plot_style.add_title(
        fig,
        title,
        f"Each dot is one umpire in two seasons in a row ({len(pairs)} "
        f"pairs). Correlation {row['correlation']:.2f}:\n1 would mean "
        "nobody moves, 0 that a season says nothing about the next.",
    )
    return fig


def plot_tier_moves(
    moves: pd.DataFrame, summary: pd.DataFrame, title: str
) -> Figure:
    """Draw where the umpires of each tier are the next season."""
    wide = moves.pivot(
        index="tier_from", columns="tier_to", values="share_of_tier"
    ).fillna(0)
    counts = moves.groupby("tier_from")["umpires"].sum()
    shares = wide.to_numpy()
    tiers = [int(tier) for tier in wide.index]
    fig, ax = plot_style.new_figure(height=5.4, top=0.76)
    fig.subplots_adjust(left=0.3, right=0.95, bottom=0.14)
    shades = LinearSegmentedColormap.from_list(
        "moves", [plot_style.SURFACE, plot_style.TIER_COLORS[2]]
    )
    ax.pcolormesh(
        shares,
        cmap=shades,
        vmin=0,
        vmax=shares.max(),
        edgecolors=plot_style.SURFACE,
        linewidth=3,
    )
    ax.invert_yaxis()
    for row, col in np.ndindex(shares.shape):
        share = shares[row, col]
        dark = share >= DARK_CELL
        ax.text(
            col + 0.5,
            row + 0.5,
            f"{share:.0%}",
            ha="center",
            va="center",
            fontsize=12,
            color=plot_style.SURFACE if dark else plot_style.INK,
        )
    centres = [place + 0.5 for place in range(len(tiers))]
    ax.set_xticks(centres, [f"Tier {tier}" for tier in tiers])
    ax.set_yticks(
        centres,
        [
            f"Tier {tier}: {TIER_NAMES[tier]} ({int(counts[tier])})"
            for tier in tiers
        ],
    )
    ax.tick_params(axis="both", labelsize=10.5, colors=plot_style.INK)
    ax.grid(visible=False)
    ax.spines["bottom"].set_visible(False)
    ax.set_xlabel(
        "Tier the next season",
        fontsize=10,
        color=plot_style.INK_SECONDARY,
        labelpad=8,
    )
    row = summary.set_index("seasons").loc[ALL_PAIRS]
    plot_style.add_title(
        fig,
        title,
        f"{row['same_tier_share']:.0%} keep their tier and "
        f"{row['within_one_tier_share']:.0%} stay within one tier. Chance "
        f"alone would give {row['same_tier_by_chance']:.0%} and "
        f"{row['within_one_tier_by_chance']:.0%}.\nEach row is the tier in "
        "one season (umpires in brackets). All pairs of seasons in a row.",
    )
    return fig


def steady_rows(pool: pd.DataFrame, steadiest_first: bool) -> list:
    """Return the table rows of the umpires at one end of the list."""
    chosen = pool.sort_values("swing_pp", ascending=steadiest_first).head(
        SLIDE_ROWS
    )
    return [
        [
            row.official_name,
            f"{int(row.seasons)}",
            f"{row.mean_aal_pp:+.2f}",
            f"{row.swing_pp:.2f}" + ("*" if row.moved_for_sure else ""),
            row.tiers_by_season,
        ]
        for row in chosen.itertuples()
    ]


def steady_picture(history: pd.DataFrame) -> Figure:
    """Draw the steadiest umpires beside the biggest movers."""
    pool = history[history["seasons"] >= MIN_SEASONS_FOR_LIST]
    first = int(history["first_season"].min())
    last = int(history["last_season"].max())
    columns = [
        ("Umpire", 0.0, "left"),
        ("Seasons", 0.39, "right"),
        ("Against\nthe league", 0.585, "right"),
        ("Swing", 0.71, "right"),
        (f"Tiers\n{first} to {last}", 1.0, "right"),
    ]
    fig, axes = slide_tables.new_table(
        SLIDE_WIDTH, SLIDE_ROWS, panels=len(STEADY_PANELS), heading=True
    )
    panels = zip(axes, STEADY_PANELS.items(), strict=True)
    for place, (ax, (heading, steadiest_first)) in enumerate(panels):
        slide_tables.draw_table(
            ax, columns, steady_rows(pool, steadiest_first)
        )
        slide_tables.panel_heading(ax, heading, plot_style.SERIES[place])
    chance = pool["chance_swing_pp"].median()
    slide_tables.add_note(
        fig,
        f"{len(pool)} umpires with {MIN_SEASONS_FOR_LIST} or more seasons. "
        "Against the league = his share of calls right minus the "
        "league's, in points, on average.\nSwing = how much that number "
        "moves between seasons. Chance alone gives a swing of about "
        f"{chance:.2f}. * = moved more than chance. - = no season.",
    )
    return fig


def build(tiers: pd.DataFrame | None = None) -> dict[str, pd.DataFrame]:
    """Build every table, keyed by the name of the CSV it is saved as."""
    if tiers is None:
        tiers = umpire_tiers.build()["umpire_tiers"]
    pairs = season_pairs(tiers)
    return {
        "accuracy_distribution": distribution_table(tiers),
        "season_to_season": pairs,
        "season_to_season_summary": summary_table(pairs),
        "tier_moves": moves_table(pairs),
        "umpire_history": history_table(tiers),
        "game_to_game_by_tier": game_spread_table(tiers),
    }


def make_figures(
    tables: dict[str, pd.DataFrame], tiers: pd.DataFrame | None = None
) -> dict[str, Figure]:
    """Draw the charts and save them to reports/figures."""
    if tiers is None:
        tiers = umpire_tiers.build()["umpire_tiers"]
    pairs = tables["season_to_season"]
    summary = tables["season_to_season_summary"]
    figures = {
        "accuracy_distribution": plot_distribution(
            tiers, "Umpire accuracy is close to a bell curve"
        ),
        "accuracy_this_season_vs_next": plot_carry_over(
            pairs, summary, "Good umpires stay good the next season"
        ),
        "tier_moves": plot_tier_moves(
            tables["tier_moves"],
            summary,
            "Most umpires keep their tier or move one step",
        ),
        "slide_steadiest_umpires": steady_picture(tables["umpire_history"]),
    }
    for name, fig in figures.items():
        path = plot_style.save_figure(fig, name)
        print(f"saved {path.relative_to(PROJECT_DIR)}")
    return figures


def main() -> None:
    """Build the tables and charts, save them and print a short summary."""
    tiers = umpire_tiers.build()["umpire_tiers"]
    tables = build(tiers)
    umpire_tiers.save(tables)
    for fig in make_figures(tables, tiers).values():
        plt.close(fig)
    for name in ("accuracy_distribution", "season_to_season_summary"):
        print()
        print(tables[name].round(3).to_string(index=False))
    history = tables["umpire_history"]
    listed = history[history["seasons"] >= MIN_SEASONS_FOR_LIST]
    moved = int(listed["moved_for_sure"].sum())
    print(f"\n{moved} of {len(listed)} umpires moved more than chance")
    league = tables["game_to_game_by_tier"]
    league = league[league["tier_name"] == ALL_UMPIRES]
    print()
    print(league.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
