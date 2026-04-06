Content is user-generated and unverified.
2
"""
Football Score Predictor
========================
Uses a Dixon-Coles inspired Poisson model trained on the
2024/25 season dataset (Premier League, La Liga, Serie A,
Bundesliga, Ligue 1, UEFA Champions League).

Usage:
    python football_predictor.py

Requirements:
    pip install pandas scipy numpy
"""

import math
import pandas as pd
import numpy as np
from scipy.stats import poisson


# ---------------------------------------------------------------------------
# 1. Load and prepare data
# ---------------------------------------------------------------------------

def load_data(csv_path: str) -> pd.DataFrame:
    """Load the match dataset and keep only finished matches."""
    df = pd.read_csv(csv_path)
    df = df[df["status"].isin(["FINISHED", "AWARDED"])].copy()
    df["date_utc"] = pd.to_datetime(df["date_utc"], utc=True)
    return df


def compute_team_stats(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute per-team attack / defence strength indices from raw match data.

    Returns a DataFrame indexed by team name with columns:
        home_attack, home_defense, away_attack, away_defense,
        win_rate, avg_scored, avg_conceded, total_games, total_wins
    """
    home = df.groupby("home_team").agg(
        home_games=("match_id", "count"),
        home_wins=("match_outcome", lambda x: (x == "Home Win").sum()),
        home_draws=("match_outcome", lambda x: (x == "Draw").sum()),
        home_goals_scored=("fulltime_home", "sum"),
        home_goals_conceded=("fulltime_away", "sum"),
    ).rename_axis("team")

    away = df.groupby("away_team").agg(
        away_games=("match_id", "count"),
        away_wins=("match_outcome", lambda x: (x == "Away Win").sum()),
        away_draws=("match_outcome", lambda x: (x == "Draw").sum()),
        away_goals_scored=("fulltime_away", "sum"),
        away_goals_conceded=("fulltime_home", "sum"),
    ).rename_axis("team")

    stats = home.join(away, how="outer").fillna(0)

    stats["total_games"] = stats["home_games"] + stats["away_games"]
    stats["total_wins"]  = stats["home_wins"]  + stats["away_wins"]
    stats["win_rate"]    = stats["total_wins"]  / stats["total_games"]

    stats["avg_scored"]   = (stats["home_goals_scored"]   + stats["away_goals_scored"])   / stats["total_games"]
    stats["avg_conceded"] = (stats["home_goals_conceded"] + stats["away_goals_conceded"]) / stats["total_games"]

    stats["home_attack"]  = stats["home_goals_scored"]   / stats["home_games"].replace(0, np.nan)
    stats["home_defense"] = stats["home_goals_conceded"] / stats["home_games"].replace(0, np.nan)
    stats["away_attack"]  = stats["away_goals_scored"]   / stats["away_games"].replace(0, np.nan)
    stats["away_defense"] = stats["away_goals_conceded"] / stats["away_games"].replace(0, np.nan)

    return stats.fillna(0).round(4)


# ---------------------------------------------------------------------------
# 2. Poisson / Dixon-Coles prediction engine
# ---------------------------------------------------------------------------

LEAGUE_AVG_GOALS    = 2.876   # Total avg goals per match (both teams)
LEAGUE_AVG_PER_TEAM = LEAGUE_AVG_GOALS / 2
HOME_ADVANTAGE      = 1.12    # Multiplicative home-field boost


def expected_goals(home_team: str, away_team: str, stats: pd.DataFrame) -> tuple[float, float]:
    """
    Estimate expected goals for each side using Dixon-Coles strength indices.

    lambda_home = home_attack_str * away_defense_str * league_avg * home_adv
    lambda_away = away_attack_str * home_defense_str * league_avg
    """
    h = stats.loc[home_team]
    a = stats.loc[away_team]

    home_attack_str  = h["home_attack"]  / LEAGUE_AVG_PER_TEAM
    home_defense_str = h["home_defense"] / LEAGUE_AVG_PER_TEAM
    away_attack_str  = a["away_attack"]  / LEAGUE_AVG_PER_TEAM
    away_defense_str = a["away_defense"] / LEAGUE_AVG_PER_TEAM

    lambda_home = home_attack_str  * away_defense_str * LEAGUE_AVG_PER_TEAM * HOME_ADVANTAGE
    lambda_away = away_attack_str  * home_defense_str * LEAGUE_AVG_PER_TEAM

    return lambda_home, lambda_away


def score_matrix(lambda_home: float, lambda_away: float, max_goals: int = 7) -> np.ndarray:
    """
    Build an (max_goals x max_goals) matrix of joint score probabilities
    P(home=i, away=j) using independent Poisson distributions.
    """
    p_home = np.array([poisson.pmf(i, lambda_home) for i in range(max_goals)])
    p_away = np.array([poisson.pmf(j, lambda_away) for j in range(max_goals)])
    return np.outer(p_home, p_away)


def outcome_probabilities(matrix: np.ndarray) -> dict[str, float]:
    """Derive 1X2 probabilities from the score matrix."""
    home_win = float(np.tril(matrix, k=-1).sum())
    draw     = float(np.trace(matrix))
    away_win = float(np.triu(matrix, k=1).sum())
    return {"home_win": home_win, "draw": draw, "away_win": away_win}


def top_scorelines(matrix: np.ndarray, n: int = 6) -> list[dict]:
    """Return the n most probable exact scorelines."""
    rows, cols = matrix.shape
    results = [
        {"home": i, "away": j, "probability": matrix[i, j]}
        for i in range(rows)
        for j in range(cols)
    ]
    results.sort(key=lambda x: x["probability"], reverse=True)
    return results[:n]


def predict(home_team: str, away_team: str, stats: pd.DataFrame) -> dict:
    """
    Full prediction pipeline.

    Returns a dict with:
        lambda_home, lambda_away,
        outcome_probs (home_win / draw / away_win),
        top_scorelines (list of up to 6 dicts),
        predicted_score (most likely exact score),
        predicted_outcome (Home Win / Draw / Away Win)
    """
    if home_team not in stats.index:
        raise ValueError(f"Unknown team: {home_team!r}")
    if away_team not in stats.index:
        raise ValueError(f"Unknown team: {away_team!r}")

    lh, la       = expected_goals(home_team, away_team, stats)
    matrix       = score_matrix(lh, la)
    outcomes     = outcome_probabilities(matrix)
    scorelines   = top_scorelines(matrix)

    best_score   = scorelines[0]
    best_outcome = (
        "Home Win" if outcomes["home_win"] > outcomes["away_win"]
                   and outcomes["home_win"] > outcomes["draw"]
        else "Away Win" if outcomes["away_win"] > outcomes["home_win"]
                        and outcomes["away_win"] > outcomes["draw"]
        else "Draw"
    )

    return {
        "home_team":        home_team,
        "away_team":        away_team,
        "lambda_home":      round(lh, 3),
        "lambda_away":      round(la, 3),
        "outcome_probs":    {k: round(v * 100, 2) for k, v in outcomes.items()},
        "top_scorelines":   [
            {**s, "probability": round(s["probability"] * 100, 2)}
            for s in scorelines
        ],
        "predicted_score":  f"{best_score['home']}–{best_score['away']}",
        "predicted_outcome": best_outcome,
    }


# ---------------------------------------------------------------------------
# 3. Display helpers
# ---------------------------------------------------------------------------

def print_prediction(result: dict) -> None:
    """Pretty-print a prediction result to stdout."""
    ht = result["home_team"]
    at = result["away_team"]
    op = result["outcome_probs"]

    bar_len = 30

    def bar(pct: float, char: str = "█") -> str:
        filled = round(pct / 100 * bar_len)
        return char * filled + "░" * (bar_len - filled)

    print("\n" + "═" * 60)
    print(f"  ⚽  {ht}  vs  {at}")
    print("═" * 60)
    print(f"\n  Expected goals:  {ht}: {result['lambda_home']:.2f}  |  "
          f"{at}: {result['lambda_away']:.2f}")

    print("\n  ── WIN PROBABILITIES ──────────────────────────")
    print(f"  Home  {bar(op['home_win'])} {op['home_win']:5.1f}%")
    print(f"  Draw  {bar(op['draw']    )} {op['draw']:5.1f}%")
    print(f"  Away  {bar(op['away_win'])} {op['away_win']:5.1f}%")

    print("\n  ── TOP SCORELINES ─────────────────────────────")
    for s in result["top_scorelines"]:
        tag = (
            " ← most likely" if s == result["top_scorelines"][0] else ""
        )
        print(f"  {s['home']}–{s['away']}   {s['probability']:5.2f}%{tag}")

    print("\n  ── PREDICTION ─────────────────────────────────")
    print(f"  Score:   {result['predicted_score']}")
    print(f"  Result:  {result['predicted_outcome']}")
    print("═" * 60 + "\n")


# ---------------------------------------------------------------------------
# 4. Interactive CLI
# ---------------------------------------------------------------------------

def interactive_cli(stats: pd.DataFrame) -> None:
    """Simple command-line interface for making predictions."""
    teams = sorted(stats.index.tolist())
    print("\n🏟️  Football Score Predictor  (2024/25 Season)")
    print(f"   {len(teams)} teams across 6 competitions\n")

    while True:
        print("Available teams (type part of a name):")
        query = input("  Home team (or 'q' to quit): ").strip()
        if query.lower() == "q":
            break

        matches = [t for t in teams if query.lower() in t.lower()]
        if not matches:
            print("  No teams found. Try again.\n")
            continue
        if len(matches) == 1:
            home = matches[0]
        else:
            for i, t in enumerate(matches, 1):
                print(f"    {i}. {t}")
            idx = input("  Choose number: ").strip()
            try:
                home = matches[int(idx) - 1]
            except (ValueError, IndexError):
                print("  Invalid choice.\n")
                continue

        query = input("  Away team (or 'q' to quit): ").strip()
        if query.lower() == "q":
            break

        matches = [t for t in teams if query.lower() in t.lower()]
        if not matches:
            print("  No teams found. Try again.\n")
            continue
        if len(matches) == 1:
            away = matches[0]
        else:
            for i, t in enumerate(matches, 1):
                print(f"    {i}. {t}")
            idx = input("  Choose number: ").strip()
            try:
                away = matches[int(idx) - 1]
            except (ValueError, IndexError):
                print("  Invalid choice.\n")
                continue

        if home == away:
            print("  Home and away teams must differ.\n")
            continue

        try:
            result = predict(home, away, stats)
            print_prediction(result)
        except ValueError as e:
            print(f"  Error: {e}\n")

        again = input("  Another prediction? (y/n): ").strip().lower()
        if again != "y":
            break

    print("\nGoodbye! ⚽\n")


# ---------------------------------------------------------------------------
# 5. Quick demo (non-interactive)
# ---------------------------------------------------------------------------

def run_demo(stats: pd.DataFrame) -> None:
    """Print predictions for a handful of showcase fixtures."""
    fixtures = [
        ("Liverpool FC",      "Arsenal FC"),
        ("FC Barcelona",      "Real Madrid CF"),
        ("Bayern München",    "FC Internazionale Milano"),
        ("Paris Saint-Germain FC", "Olympique de Marseille"),
        ("SSC Napoli",        "Juventus FC"),
    ]
    print("\n🏟️  Football Score Predictor — Demo Predictions\n")
    for home, away in fixtures:
        try:
            result = predict(home, away, stats)
            print_prediction(result)
        except ValueError as e:
            print(f"  Skipped ({e})")


# ---------------------------------------------------------------------------
# 6. Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys
    import os

    csv_path = "football_matches_2024_2025.csv"

    # Allow passing the CSV path as an argument
    if len(sys.argv) > 1:
        csv_path = sys.argv[1]

    if not os.path.exists(csv_path):
        print(f"Dataset not found: {csv_path!r}")
        print("Usage: python football_predictor.py [path/to/dataset.csv]")
        sys.exit(1)

    print("Loading dataset …")
    df    = load_data(csv_path)
    stats = compute_team_stats(df)
    print(f"Loaded {len(df):,} matches · {len(stats)} teams")

    mode = input("\nRun [d]emo or [i]nteractive predictor? (d/i): ").strip().lower()
    if mode == "i":
        interactive_cli(stats)
    else:
        run_demo(stats)

