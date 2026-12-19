"""Analyze monthly accuracy and the 2026 ABS feedback learning curve."""

from __future__ import annotations

import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import plot_style
from stats_helpers import wilson_interval


PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_TABLES = PROJECT_DIR / "data" / "tables"
REPORT_TABLES = PROJECT_DIR / "reports" / "tables"
REPORT_FIGURES = PROJECT_DIR / "reports" / "figures"

PITCHES_PATH = DATA_TABLES / "pitches_graded" / "all_seasons.parquet"
GAMES_PATH = DATA_TABLES / "games" / "all_seasons.parquet"
GAME_ACCURACY_PATH = REPORT_TABLES / "umpire_game_accuracy.csv"
TIERS_PATH = REPORT_TABLES / "umpire_tiers.csv"

MONTHS = range(4, 10)  # April through September
MONTH_NAMES = {4: "Apr", 5: "May", 6: "Jun", 7: "Jul", 8: "Aug", 9: "Sep"}
SEASONS = range(2021, 2027)
TIER_SEASON = 2026


def make_monthly_accuracy() -> pd.DataFrame:
    """Calculate monthly accuracy and Wilson intervals by season."""
    pitches = pd.read_parquet(
        PITCHES_PATH,
        columns=[
            "season",
            "game_date",
            "original_call_code",
            "is_call_correct",
        ],
    )

    pitches["game_date"] = pd.to_datetime(pitches["game_date"], errors="coerce")
    pitches["month"] = pitches["game_date"].dt.month
    pitches = pitches[
        pitches["season"].isin(SEASONS)
        & pitches["month"].isin(MONTHS)
        & pitches["original_call_code"].isin(["B", "C"])
        & pitches["is_call_correct"].notna()
    ].copy()

    pitches["is_call_correct"] = pitches["is_call_correct"].astype(bool)
    monthly = (
        pitches.groupby(["season", "month"])
        .agg(
            called_pitches=("is_call_correct", "size"),
            correct_calls=("is_call_correct", "sum"),
        )
        .reset_index()
    )

    monthly["accuracy"] = (
        monthly["correct_calls"] / monthly["called_pitches"]
    )
    intervals = monthly.apply(
        lambda row: wilson_interval(
            int(row["correct_calls"]),
            int(row["called_pitches"]),
        ),
        axis=1,
    )
    monthly["ci_low"] = [interval[0] for interval in intervals]
    monthly["ci_high"] = [interval[1] for interval in intervals]
    monthly["zone"] = np.where(monthly["season"].eq(2026), "new", "old")

    return monthly.sort_values(["season", "month"]).reset_index(drop=True)


def save_monthly_table(monthly: pd.DataFrame) -> None:
    """Save monthly accuracy and create the learning-curve chart."""
    REPORT_TABLES.mkdir(parents=True, exist_ok=True)
    REPORT_FIGURES.mkdir(parents=True, exist_ok=True)

    output_path = REPORT_TABLES / "accuracy_by_month.csv"
    monthly.to_csv(output_path, index=False)
    print(f"Saved {output_path.relative_to(PROJECT_DIR)} ({len(monthly)} rows)")

    fig, ax = plt.subplots(figsize=(9, 5.5))

    historical = monthly[monthly["season"].between(2021, 2025)]
    for season, group in historical.groupby("season"):
        ax.plot(
            group["month"],
            group["accuracy"] * 100,
            marker="o",
            linewidth=1,
            alpha=0.35,
            label=str(season),
        )

    historical_mean = (
        historical.groupby("month")["accuracy"].mean().sort_index()
    )
    ax.plot(
        historical_mean.index,
        historical_mean.values * 100,
        color="black",
        linestyle="--",
        marker="o",
        linewidth=2,
        label="2021–2025 average",
    )

    season_2026 = monthly[monthly["season"].eq(2026)].sort_values("month")
    if not season_2026.empty:
        y = season_2026["accuracy"].to_numpy() * 100
        yerr = np.vstack(
            [
                (season_2026["accuracy"] - season_2026["ci_low"]).to_numpy()
                * 100,
                (season_2026["ci_high"] - season_2026["accuracy"]).to_numpy()
                * 100,
            ]
        )
        ax.errorbar(
            season_2026["month"],
            y,
            yerr=yerr,
            color="#c62828",
            marker="o",
            linewidth=2.5,
            capsize=3,
            label="2026 (new zone)",
        )

    month_labels = ["Apr", "May", "Jun", "Jul", "Aug", "Sep"]
    ax.set_xticks(list(MONTHS), month_labels)
    ax.set_ylabel("Called-pitch accuracy (%)")
    ax.set_xlabel("Month")
    ax.set_title("Monthly Umpire Accuracy: 2021–2026")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(ncol=2, frameon=False)
    fig.tight_layout()

    figure_path = REPORT_FIGURES / "learning_curve_2026.png"
    fig.savefig(figure_path, dpi=200)
    plt.close(fig)
    print(f"Saved {figure_path.relative_to(PROJECT_DIR)}")

    slopes = []
    for season, group in monthly.groupby("season"):
        if len(group) >= 2:
            slope = np.polyfit(
                group["month"].to_numpy(),
                group["accuracy"].to_numpy() * 100,
                1,
            )[0]
            slopes.append({"season": int(season), "slope_pp_per_month": slope})

    slope_table = pd.DataFrame(slopes)
    old_slope = slope_table.loc[
        slope_table["season"].between(2021, 2025), "slope_pp_per_month"
    ].mean()
    new_slope = slope_table.loc[
        slope_table["season"].eq(2026), "slope_pp_per_month"
    ]

    print("\nMonthly accuracy slopes (percentage points per month):")
    print(slope_table.to_string(index=False))
    if not new_slope.empty:
        print(f"2021–2025 average slope: {old_slope:.3f}")
        print(f"2026 slope: {new_slope.iloc[0]:.3f}")


def add_rate_columns(table: pd.DataFrame) -> pd.DataFrame:
    """Add accuracy and a 95% Wilson interval from correct and called."""
    table = table.copy()
    table["accuracy"] = table["correct_calls"] / table["called_pitches"]
    bounds = [
        wilson_interval(int(correct), int(called))
        for correct, called in zip(
            table["correct_calls"], table["called_pitches"]
        )
    ]
    table["ci_low"] = [bound[0] for bound in bounds]
    table["ci_high"] = [bound[1] for bound in bounds]
    return table


def save_monthly_change_table(monthly: pd.DataFrame) -> pd.DataFrame:
    """Pool 2021-2025, keep 2026 apart, and add month-on-month change.

    Each season keeps its own grading; 2021-2025 are pooled by adding
    their called and correct pitches, with no reweighting.
    """
    pooled = monthly.assign(
        period=np.where(monthly["season"].eq(2026), "2026", "2021-2025")
    )
    pooled = (
        pooled.groupby(["period", "month"])
        .agg(
            seasons=("season", "nunique"),
            called_pitches=("called_pitches", "sum"),
            correct_calls=("correct_calls", "sum"),
        )
        .reset_index()
    )
    pooled = add_rate_columns(pooled)
    pooled["change_from_previous_month_pp"] = (
        pooled.groupby("period")["accuracy"].diff() * 100
    )
    pooled = pooled.sort_values(
        ["period", "month"], ascending=[False, True]
    ).reset_index(drop=True)

    path = REPORT_TABLES / "accuracy_by_month_change.csv"
    pooled.to_csv(path, index=False)
    print(f"\nSaved {path.relative_to(PROJECT_DIR)} ({len(pooled)} rows)")
    shown = pooled.assign(
        accuracy_pct=pooled["accuracy"] * 100,
        month=pooled["month"].map(MONTH_NAMES),
    )
    print(
        shown[
            [
                "period",
                "month",
                "called_pitches",
                "accuracy_pct",
                "change_from_previous_month_pp",
            ]
        ]
        .round(2)
        .to_string(index=False)
    )
    for period, group in pooled.groupby("period"):
        total = (
            group["accuracy"].iloc[-1] - group["accuracy"].iloc[0]
        ) * 100
        print(f"{period}: Apr -> Sep change {total:+.2f} pts")
    return pooled


def load_tier_pitches() -> pd.DataFrame:
    """Return 2026 called pitches with month and plate umpire tier."""
    for path in (PITCHES_PATH, GAMES_PATH, TIERS_PATH):
        if not path.exists():
            raise FileNotFoundError(f"Required input not found: {path}")

    pitches = pd.read_parquet(
        PITCHES_PATH,
        columns=[
            "season",
            "game_pk",
            "game_date",
            "original_call_code",
            "is_call_correct",
        ],
        filters=[("season", "=", TIER_SEASON)],
    )
    pitches["month"] = pd.to_datetime(
        pitches["game_date"], errors="coerce"
    ).dt.month
    called = pitches["original_call_code"].isin(["B", "C"]) & pitches[
        "is_call_correct"
    ].notna()
    outside_months = int((called & ~pitches["month"].isin(MONTHS)).sum())
    print(
        f"\n{TIER_SEASON} called pitches outside April-September "
        f"(left out): {outside_months:,}"
    )
    pitches = pitches.loc[called & pitches["month"].isin(MONTHS)].copy()
    pitches["is_call_correct"] = pitches["is_call_correct"].astype(bool)

    games = pd.read_parquet(
        GAMES_PATH, columns=["game_pk", "plate_umpire_id"]
    ).drop_duplicates("game_pk")
    pitches = pitches.merge(
        games, on="game_pk", how="left", validate="many_to_one"
    )

    tiers = pd.read_csv(TIERS_PATH)
    tiers = tiers.loc[
        tiers["season"].eq(TIER_SEASON) & tiers["qualifies"].astype(bool),
        ["official_id", "tier", "tier_name"],
    ]
    tiers["tier"] = tiers["tier"].astype(int)
    pitches["plate_umpire_id"] = pitches["plate_umpire_id"].astype("Int64")
    tiers["official_id"] = tiers["official_id"].astype("Int64")
    pitches = pitches.merge(
        tiers,
        left_on="plate_umpire_id",
        right_on="official_id",
        how="inner",
        validate="many_to_one",
    )
    return pitches


def tier_change_summary(by_tier: pd.DataFrame) -> pd.DataFrame:
    """Return each tier's April-to-September change with a 95% CI."""
    rows = []
    first, last = min(MONTHS), max(MONTHS)
    for (tier, name), group in by_tier.groupby(["tier", "tier_name"]):
        start = group.loc[group["month"].eq(first)].iloc[0]
        end = group.loc[group["month"].eq(last)].iloc[0]
        change = end["accuracy"] - start["accuracy"]
        se = math.sqrt(
            start["accuracy"] * (1 - start["accuracy"])
            / start["called_pitches"]
            + end["accuracy"] * (1 - end["accuracy"])
            / end["called_pitches"]
        )
        slope = np.polyfit(group["month"], group["accuracy"] * 100, 1)[0]
        rows.append(
            {
                "tier": tier,
                "tier_name": name,
                "apr_accuracy": start["accuracy"],
                "sep_accuracy": end["accuracy"],
                "apr_to_sep_change_pp": change * 100,
                "se_pp": se * 100,
                "slope_pp_per_month": slope,
            }
        )
    return pd.DataFrame(rows)


def tier_title(summary: pd.DataFrame) -> tuple[str, str]:
    """State whether the bottom tier improved more than the top tier."""
    top = summary.loc[summary["tier"].idxmin()]
    bottom = summary.loc[summary["tier"].idxmax()]
    gap = bottom["apr_to_sep_change_pp"] - top["apr_to_sep_change_pp"]
    gap_se = math.hypot(bottom["se_pp"], top["se_pp"])
    low, high = gap - 1.96 * gap_se, gap + 1.96 * gap_se
    if low > 0:
        verdict = "improved more than"
    elif high < 0:
        verdict = "improved less than"
    else:
        verdict = "did not clearly improve more than"
    title = (
        f"Tier {bottom['tier']} ({bottom['tier_name']}) {verdict} "
        f"Tier {top['tier']} ({top['tier_name']}) during {TIER_SEASON}"
    )
    subtitle = (
        f"April to September: Tier {bottom['tier']} "
        f"{bottom['apr_to_sep_change_pp']:+.1f} pts, Tier {top['tier']} "
        f"{top['apr_to_sep_change_pp']:+.1f} pts; difference "
        f"{gap:+.1f} pts (95% CI {low:+.1f} to {high:+.1f})"
    )
    return title, subtitle


def save_tier_learning_curve() -> pd.DataFrame:
    """Save 2026 monthly accuracy by tier, and its chart."""
    pitches = load_tier_pitches()
    by_tier = (
        pitches.groupby(["tier", "tier_name", "month"])
        .agg(
            umpires=("plate_umpire_id", "nunique"),
            called_pitches=("is_call_correct", "size"),
            correct_calls=("is_call_correct", "sum"),
        )
        .reset_index()
    )
    by_tier = add_rate_columns(by_tier)
    by_tier["change_from_previous_month_pp"] = (
        by_tier.groupby("tier")["accuracy"].diff() * 100
    )
    path = REPORT_TABLES / f"accuracy_by_month_and_tier_{TIER_SEASON}.csv"
    by_tier.to_csv(path, index=False)
    print(f"Saved {path.relative_to(PROJECT_DIR)} ({len(by_tier)} rows)")

    summary = tier_change_summary(by_tier)
    print("\nApril to September change by tier:")
    print(summary.round(3).to_string(index=False))
    title, subtitle = tier_title(summary)

    fig, ax = plot_style.new_figure(width=9, height=6, top=0.8)
    offsets = np.linspace(-0.12, 0.12, by_tier["tier"].nunique())
    for offset, ((tier, name), group) in zip(
        offsets, by_tier.groupby(["tier", "tier_name"])
    ):
        accuracy = group["accuracy"].to_numpy() * 100
        ax.errorbar(
            group["month"] + offset,
            accuracy,
            yerr=[
                accuracy - group["ci_low"].to_numpy() * 100,
                group["ci_high"].to_numpy() * 100 - accuracy,
            ],
            color=plot_style.TIER_COLORS[tier],
            marker="o",
            linewidth=2,
            capsize=2,
            label=f"Tier {tier}: {name}",
        )
    ax.set_xticks(list(MONTHS), [MONTH_NAMES[m] for m in MONTHS])
    ax.set_ylabel("Called-pitch accuracy (%)", color=plot_style.INK_MUTED)
    fig.subplots_adjust(bottom=0.2)
    ax.legend(
        frameon=False,
        fontsize=9,
        ncol=5,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.08),
    )
    plot_style.add_title(fig, title, subtitle)
    fig.text(
        0.02,
        0.02,
        "Qualifying 2026 plate umpires, tiers from umpire_tiers.csv. "
        "Bars are 95% Wilson intervals. Tiers are set on full-season "
        "accuracy.",
        fontsize=8.5,
        color=plot_style.INK_SECONDARY,
    )
    figure_path = plot_style.save_figure(
        fig, f"learning_curve_{TIER_SEASON}_by_tier"
    )
    plt.close(fig)
    print(f"Saved {figure_path.relative_to(PROJECT_DIR)}")
    print(f"  title: {' '.join(title.split())}")
    print(f"  {subtitle}")
    return by_tier


def build_feedback_observations() -> pd.DataFrame:
    """Build first-15 versus next-15 game observations for 2025 and 2026."""
    required_paths = [GAMES_PATH, GAME_ACCURACY_PATH, PITCHES_PATH]
    for path in required_paths:
        if not path.exists():
            raise FileNotFoundError(f"Required input not found: {path}")

    games = pd.read_parquet(
        GAMES_PATH,
        columns=["game_pk", "game_date"],
    )
    games["game_date"] = pd.to_datetime(games["game_date"], errors="coerce")

    game_accuracy = pd.read_csv(GAME_ACCURACY_PATH)
    game_accuracy = game_accuracy[
        game_accuracy["season"].isin([2025, 2026])
    ].copy()
    game_accuracy = game_accuracy.merge(
        games,
        on="game_pk",
        how="left",
        validate="many_to_one",
    )
    game_accuracy = game_accuracy.dropna(subset=["game_date"]).copy()
    game_accuracy["called"] = pd.to_numeric(
        game_accuracy["called"], errors="coerce"
    )
    game_accuracy["correct"] = pd.to_numeric(
        game_accuracy["correct"], errors="coerce"
    )
    game_accuracy = game_accuracy.dropna(
        subset=["called", "correct"]
    ).copy()
    game_accuracy["misses"] = (
        game_accuracy["called"] - game_accuracy["correct"]
    )

    overturned = pd.read_parquet(
        PITCHES_PATH,
        columns=["season", "game_pk", "is_overturned"],
    )
    overturned = overturned[overturned["season"].eq(2026)].copy()
    overturned["is_overturned"] = (
        overturned["is_overturned"].fillna(False).astype(bool)
    )
    overturns_by_game = (
        overturned.groupby("game_pk")["is_overturned"]
        .sum()
        .rename("overturns")
    )
    game_accuracy = game_accuracy.merge(
        overturns_by_game,
        on="game_pk",
        how="left",
        validate="many_to_one",
    )
    game_accuracy["overturns"] = game_accuracy["overturns"].fillna(0)

    observations = []
    for season in [2025, 2026]:
        season_games = game_accuracy[
            game_accuracy["season"].eq(season)
        ].copy()

        for (official_id, official_name), group in season_games.groupby(
            ["official_id", "official_name"], dropna=False
        ):
            group = group.sort_values(["game_date", "game_pk"])
            if len(group) < 30:
                continue

            first = group.iloc[:15]
            second = group.iloc[15:30]

            first_called = int(first["called"].sum())
            second_called = int(second["called"].sum())
            if first_called == 0 or second_called == 0:
                continue

            first_accuracy = first["correct"].sum() / first_called
            second_accuracy = second["correct"].sum() / second_called

            if season == 2026:
                dose_name = "overturns_first_15"
                dose = int(first["overturns"].sum())
            else:
                dose_name = "placebo_misses_first_15"
                dose = int(first["misses"].sum())

            observations.append(
                {
                    "season": season,
                    "official_id": official_id,
                    "official_name": official_name,
                    "first_15_games": len(first),
                    "second_15_games": len(second),
                    "first_half_called": first_called,
                    "second_half_called": second_called,
                    "first_half_accuracy": first_accuracy,
                    "second_half_accuracy": second_accuracy,
                    "accuracy_change_pp": (
                        second_accuracy - first_accuracy
                    )
                    * 100,
                    "dose_definition": dose_name,
                    "dose_first_15": dose,
                }
            )

    return pd.DataFrame(observations)


def fit_hc3_model(frame: pd.DataFrame, label: str) -> dict[str, object]:
    """Regress accuracy change on early dose, controlling for early accuracy."""
    if len(frame) < 4:
        raise ValueError(f"Not enough umpire observations for {label}.")

    dose = frame["dose_first_15"].to_numpy(dtype=float)
    first_accuracy_pp = (
        frame["first_half_accuracy"].to_numpy(dtype=float) * 100
    )
    outcome = frame["accuracy_change_pp"].to_numpy(dtype=float)
    design = np.column_stack(
        [np.ones(len(frame)), dose, first_accuracy_pp]
    )

    if np.linalg.matrix_rank(design) < design.shape[1]:
        raise ValueError(f"Regression predictors are collinear for {label}.")

    beta = np.linalg.lstsq(design, outcome, rcond=None)[0]
    residuals = outcome - design @ beta

    bread = np.linalg.inv(design.T @ design)
    leverage = np.sum((design @ bread) * design, axis=1)
    adjusted = residuals / (1 - leverage)
    weighted_design = design * adjusted[:, None]
    meat = weighted_design.T @ weighted_design
    covariance = bread @ meat @ bread
    standard_errors = np.sqrt(np.maximum(np.diag(covariance), 0))

    dose_se = standard_errors[1]
    dose_coefficient = beta[1]
    if dose_se > 0:
        z_score = dose_coefficient / dose_se
        p_value = math.erfc(abs(z_score) / math.sqrt(2))
    else:
        p_value = float("nan")

    return {
        "analysis": label,
        "umpires": len(frame),
        "dose_definition": frame["dose_definition"].iloc[0],
        "dose_coefficient_pp": dose_coefficient,
        "hc3_standard_error": dose_se,
        "ci_low": dose_coefficient - 1.96 * dose_se,
        "ci_high": dose_coefficient + 1.96 * dose_se,
        "normal_approx_p_value": p_value,
        "first_half_accuracy_coefficient": beta[2],
    }


def save_feedback_tables(observations: pd.DataFrame) -> None:
    """Save umpire-level observations and feedback-dose model results."""
    if observations.empty:
        raise ValueError("No umpire has 30 qualifying games in 2025 or 2026.")

    REPORT_TABLES.mkdir(parents=True, exist_ok=True)

    observations_path = REPORT_TABLES / "feedback_dose_response.csv"
    observations.to_csv(observations_path, index=False)
    print(
        f"Saved {observations_path.relative_to(PROJECT_DIR)} "
        f"({len(observations):,} rows)"
    )

    models = []
    for season, label in [
        (2026, "2026 ABS feedback"),
        (2025, "2025 placebo"),
    ]:
        sample = observations[observations["season"].eq(season)]
        if sample.empty:
            print(f"No eligible observations for {label}.")
            continue
        models.append(fit_hc3_model(sample, label))

    model_table = pd.DataFrame(models)
    model_path = REPORT_TABLES / "feedback_dose_response_model.csv"
    model_table.to_csv(model_path, index=False)
    print(f"Saved {model_path.relative_to(PROJECT_DIR)}")
    print(model_table.to_string(index=False))


def main() -> None:
    """Run the monthly learning-curve and feedback-dose analyses."""
    monthly = make_monthly_accuracy()
    save_monthly_table(monthly)
    save_monthly_change_table(monthly)
    save_tier_learning_curve()

    observations = build_feedback_observations()
    print("\nEligible umpire observations:")
    print(observations.groupby("season")["official_id"].nunique().to_string())
    save_feedback_tables(observations)


if __name__ == "__main__":
    main()