import streamlit as st
import pandas as pd
import requests
import math
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, timedelta, datetime, timezone

st.set_page_config(page_title="Basketball Matchup Lab", layout="wide")
st.title("🏀 Basketball Matchup Lab")
LEAGUES = {
    "NBA": {"path": "nba", "groups": None, "home": 2.0, "sd": 12.0, "total": 220.5},
    "NCAA Men Division I": {"path": "mens-college-basketball", "groups": 50, "home": 2.0, "sd": 11.0, "total": 145.5},
    "NCAA Women Division I": {"path": "womens-college-basketball", "groups": 50, "home": 2.0, "sd": 11.0, "total": 135.5},
    "WNBA": {"path": "wnba", "groups": None, "home": 2.0, "sd": 11.0, "total": 160.5},
    "Men's Olympics": {"path": "mens-olympics-basketball", "groups": None, "home": 0.0, "sd": 12.0, "total": 150.5},
    "Women's Olympics": {"path": "womens-olympics-basketball", "groups": None, "home": 0.0, "sd": 11.0, "total": 140.5},
}

league = st.sidebar.selectbox("League", list(LEAGUES.keys()))
config = LEAGUES[league]
path = config["path"]
groups = config["groups"]
home_factor = st.sidebar.slider("Home-court margin adjustment (points)", 0.0, 6.0, config["home"], 0.5)
spread_sd = st.sidebar.slider("Margin uncertainty (standard deviation)", 6.0, 22.0, config["sd"], 0.5)
st.sidebar.caption("Parameters are starting assumptions, not fitted estimates.")
st.sidebar.info(
    "Not yet connected: China CBA, South Korea KBL, Japan B.League, "
    "Argentina Liga Nacional, Brazil NBB, FIBA competitions, Australia NBL, "
    "and European domestic leagues. "
    "These need a verified schedule/results provider; no unverified ESPN league "
    "codes are being used."
)

@st.cache_data(ttl=900, show_spinner=False)
def fetch(day, league_path, league_groups=None):
    url = f"https://site.api.espn.com/apis/site/v2/sports/basketball/{league_path}/scoreboard"
    params = {"dates": day.replace("-", ""), "limit": 500 if league_path != "nba" else 100}
    if league_groups is not None:
        params["groups"] = league_groups
    r = requests.get(url, params=params, timeout=20)
    r.raise_for_status()
    rows = []
    for e in r.json().get("events", []):
        c = e["competitions"][0]
        status = c.get("status", {}).get("type", {})
        teams = {x["homeAway"]: x for x in c["competitors"]}
        if not {"home", "away"} <= teams.keys():
            continue
        h, a = teams["home"], teams["away"]
        if any(x.get("team", {}).get("id") is None for x in (h, a)):
            continue
        def score(x):
            try:
                return float(x.get("score"))
            except (TypeError, ValueError):
                return None
        # ESPN may provide period-by-period scores in competitor.linescores.
        def periods(team):
            values = []
            for item in team.get("linescores", []) or []:
                try:
                    values.append(float(item.get("displayValue", item.get("value"))))
                except (TypeError, ValueError):
                    values.append(None)
            values = (values + [None] * 4)[:4]
            return values
        hp = periods(h)
        ap = periods(a)
        rows.append(dict(id=e["id"], date=e["date"][:10],
            home=h["team"]["displayName"], away=a["team"]["displayName"],
            hid=str(h["team"]["id"]), aid=str(a["team"]["id"]),
            hs=score(h), as_=score(a), final=bool(status.get("completed")),
            status=status.get("description", ""), time=e["date"],
            neutral=bool(c.get("neutralSite", False)),
            h_p1=hp[0], h_p2=hp[1], h_p3=hp[2], h_p4=hp[3],
            a_p1=ap[0], a_p2=ap[1], a_p3=ap[2], a_p4=ap[3]))
    return rows

def load(start, end, league_path, league_groups=None):
    """Load daily scoreboards concurrently, with bounded requests and visible progress."""
    days = []
    d = start
    while d <= end:
        days.append(d)
        d += timedelta(days=1)

    rows, errors = [], []
    progress = st.progress(0)
    status = st.empty()
    total = len(days)
    completed_days = 0

    # A small worker pool speeds up long history windows without flooding ESPN.
    with ThreadPoolExecutor(max_workers=8) as executor:
        futures = {
            executor.submit(fetch, day.isoformat(), league_path, league_groups): day
            for day in days
        }
        for future in as_completed(futures):
            day = futures[future]
            try:
                rows.extend(future.result())
            except Exception as exc:
                errors.append(f"{day}: {type(exc).__name__}")
            completed_days += 1
            progress.progress(completed_days / total)
            status.caption(
                f"Loading {league_path}: {completed_days}/{total} days "
                f"({len(rows)} games received)"
            )

    progress.empty()
    status.empty()

    if errors:
        st.warning(
            f"{len(errors)} of {total} daily ESPN requests failed. "
            "Results are incomplete and should not be treated as a full backtest. "
            "Failed dates: " + ", ".join(errors[:12])
        )
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).drop_duplicates("id").sort_values("time").reset_index(drop=True)

def completed(df):
    return df[df.final & df.hs.notna() & df.as_.notna()].sort_values("time")

def team_rest_days(history, team_id, target_date):
    """Calendar days since the team's latest completed game before target_date."""
    if history.empty:
        return None
    team_games = history[
        (history.hid.astype(str) == str(team_id)) |
        (history.aid.astype(str) == str(team_id))
    ]
    if team_games.empty:
        return None
    last_date = pd.to_datetime(team_games.date, errors="coerce").max()
    target = pd.Timestamp(target_date)
    if pd.isna(last_date):
        return None
    return max(0, int((target.normalize() - last_date.normalize()).days))


def expanding_probability_calibration(raw_probabilities, outcomes, dates, min_history=60):
    """Calibrate each game using completed games from strictly earlier dates only.

    All games on the same date receive probabilities from the same prior-date
    training set. No result from the evaluation date can influence another
    game on that date.
    """
    raw = [float(x) for x in raw_probabilities]
    y = [int(x) for x in outcomes]
    day_keys = [pd.Timestamp(d).normalize() for d in dates]
    calibrated = [None] * len(raw)
    audit_rows = [None] * len(raw)
    prior_indices = []

    unique_days = sorted(set(day_keys))
    for day in unique_days:
        current_indices = [i for i, d in enumerate(day_keys) if d == day]
        # Strictly earlier dates only; all same-day games are excluded.
        train_indices = [i for i in prior_indices]
        if len(train_indices) < min_history or len({y[i] for i in train_indices}) < 2:
            for i in current_indices:
                calibrated[i] = max(0.01, min(0.99, raw[i]))
                audit_rows[i] = f"Raw (warm-up; {len(train_indices)} prior games)"
        else:
            xvals = [
                math.log(max(1e-5, min(1-1e-5, raw[i])) /
                         (1-max(1e-5, min(1-1e-5, raw[i]))))
                for i in train_indices
            ]
            targets = [y[i] for i in train_indices]
            slope, intercept = 1.0, 0.0

            # Regularized Platt scaling, fitted only on earlier dates.
            for _ in range(40):
                g0 = g1 = 0.0
                h00, h01, h11 = 1e-3, 0.0, 1e-3
                for x, target in zip(xvals, targets):
                    z = max(-30.0, min(30.0, intercept + slope*x))
                    pred = 1.0 / (1.0 + math.exp(-z))
                    weight = max(1e-6, pred*(1-pred))
                    error = target-pred
                    g0 += error
                    g1 += error*x
                    h00 += weight
                    h01 += weight*x
                    h11 += weight*x*x
                det = h00*h11-h01*h01
                if abs(det) < 1e-10:
                    break
                step_i = (g0*h11-g1*h01)/det
                step_s = (g1*h00-g0*h01)/det
                intercept += max(-1.0, min(1.0, step_i))
                slope = max(0.05, min(5.0, slope + max(-0.5, min(0.5, step_s))))
                if abs(step_i)+abs(step_s) < 1e-6:
                    break

            for i in current_indices:
                x = math.log(max(1e-5, min(1-1e-5, raw[i])) /
                             (1-max(1e-5, min(1-1e-5, raw[i]))))
                z = max(-30.0, min(30.0, intercept+slope*x))
                q = 1.0/(1.0+math.exp(-z))
                calibrated[i] = max(0.01, min(0.99, q))
                audit_rows[i] = f"Expanding Platt (earlier dates; {len(train_indices)} games)"

        # Add today's outcomes to the training pool only after every prediction
        # for this date has been calibrated.
        prior_indices.extend(current_indices)

    return calibrated, audit_rows


def opponent_adjusted_ratings(history, as_of=None, half_life_days=90):
    """Fast, regularized opponent ratings using completed games before as_of."""
    data = completed(history.copy())
    if data.empty:
        return {}

    dates = pd.to_datetime(data["date"], errors="coerce")
    if as_of is not None:
        cutoff = pd.Timestamp(as_of).normalize()
        data = data.loc[dates < cutoff].copy()
    if data.empty:
        return {}

    dates = pd.to_datetime(data["date"], errors="coerce")
    end_day = dates.max()
    age = (end_day - dates).dt.days.clip(lower=0)
    weights = (0.5 ** (age / float(half_life_days))).to_numpy(dtype=float)

    base_home = float(data["hs"].mean())
    base_away = float(data["as_"].mean())

    # Long format: one row for each team's performance in each game.
    home_rows = pd.DataFrame({
        "team": data["hid"].astype(str).to_numpy(),
        "opponent": data["aid"].astype(str).to_numpy(),
        "scored": data["hs"].astype(float).to_numpy(),
        "allowed": data["as_"].astype(float).to_numpy(),
        "base_for": base_home,
        "base_against": base_away,
        "weight": weights,
    })
    away_rows = pd.DataFrame({
        "team": data["aid"].astype(str).to_numpy(),
        "opponent": data["hid"].astype(str).to_numpy(),
        "scored": data["as_"].astype(float).to_numpy(),
        "allowed": data["hs"].astype(float).to_numpy(),
        "base_for": base_away,
        "base_against": base_home,
        "weight": weights,
    })
    long = pd.concat([home_rows, away_rows], ignore_index=True)
    teams = sorted(set(long["team"]) | set(long["opponent"]))
    offense = {team: 0.0 for team in teams}
    defense = {team: 0.0 for team in teams}
    prior = 6.0

    # Vectorized updates replace the previous teams × games nested Python loop.
    for _ in range(12):
        opponent_off = long["opponent"].map(offense).fillna(0.0).to_numpy()
        opponent_def = long["opponent"].map(defense).fillna(0.0).to_numpy()
        off_residual = long["scored"].to_numpy() - long["base_for"].to_numpy() - opponent_def
        def_residual = long["base_against"].to_numpy() + opponent_off - long["allowed"].to_numpy()
        w = long["weight"].to_numpy()

        work = pd.DataFrame({
            "team": long["team"].to_numpy(),
            "off_num": w * off_residual,
            "def_num": w * def_residual,
            "den": w,
        })
        grouped = work.groupby("team", sort=False)[["off_num", "def_num", "den"]].sum()
        new_off, new_def = {}, {}
        for team in teams:
            if team in grouped.index:
                row = grouped.loc[team]
                denom = float(row["den"]) + prior
                new_off[team] = float(row["off_num"]) / denom
                new_def[team] = float(row["def_num"]) / denom
            else:
                new_off[team] = 0.0
                new_def[team] = 0.0
        offense, defense = new_off, new_def

    return {team: {"off": offense[team], "def": defense[team]} for team in teams}


def model(history, h, a, neutral=False, target_date=None, opponent_ratings=None):
    """
    V5 exploratory model:
    - blends last 5/10/20 games with shrinkage to league scoring baseline
    - adjusts offense/defense for home/away venue
    - includes a small, capped rest advantage adjustment
    All history supplied must be strictly earlier than target_date.
    """
    history = completed(history.copy())
    if history.empty:
        raise ValueError("Model requires completed historical games.")

    league_home = float(history.hs.mean())
    league_away = float(history.as_.mean())
    league_base = (league_home + league_away) / 2
    venue_gap = (league_home - league_away) / 2
    if opponent_ratings is None:
        opponent_ratings = opponent_adjusted_ratings(history, as_of=target_date)

    def estimate(team_id, expected_home):
        team_games = history[
            (history.hid.astype(str) == str(team_id)) |
            (history.aid.astype(str) == str(team_id))
        ].sort_values("time").tail(20)

        records = []
        for g in team_games.itertuples(index=False):
            at_home = str(g.hid) == str(team_id)
            scored = float(g.hs if at_home else g.as_)
            allowed = float(g.as_ if at_home else g.hs)
            # Remove the historical venue scoring gap before comparing teams.
            venue_adj = 0.0 if bool(g.neutral) else (venue_gap if at_home else -venue_gap)
            records.append({
                "at_home": at_home,
                "off": scored - venue_adj,
                "def": allowed + venue_adj,
                "date": g.date,
                "opponent_id": str(g.aid if at_home else g.hid),
            })

        def shrunk_mean(values, baseline, sample_records=None):
            prior_weight = 5.0
            if not values:
                return baseline
            if sample_records is None:
                weights = [1.0] * len(values)
            else:
                newest = pd.Timestamp(sample_records[-1]["date"])
                weights = [
                    0.5 ** (max(0, (newest - pd.Timestamp(r["date"])).days) / 45.0)
                    for r in sample_records
                ]
            return (sum(v*w for v, w in zip(values, weights)) + prior_weight*baseline) / (sum(weights) + prior_weight)

        # Recent form is blended over three windows, with a venue-specific component.
        blended_off, blended_def = 0.0, 0.0
        for window, weight in [(5, 0.25), (10, 0.35), (20, 0.40)]:
            sample = records[-window:]
            all_off = shrunk_mean([r["off"] for r in sample], league_base, sample)
            all_def = shrunk_mean([r["def"] for r in sample], league_base, sample)
            venue_sample = [r for r in sample if r["at_home"] == expected_home]
            venue_off = shrunk_mean([r["off"] for r in venue_sample], league_base, venue_sample)
            venue_def = shrunk_mean([r["def"] for r in venue_sample], league_base, venue_sample)
            blended_off += weight * (0.70 * all_off + 0.30 * venue_off)
            blended_def += weight * (0.70 * all_def + 0.30 * venue_def)

        # Adjust estimates for the strength of opponents faced.
        opponent_adj_off, opponent_adj_def = 0.0, 0.0
        if records:
            for r in records[-20:]:
                rating = opponent_ratings.get(r["opponent_id"], {"off": 0.0, "def": 0.0})
                opponent_adj_off += rating["def"]
                opponent_adj_def += rating["off"]
            opponent_adj_off /= min(20, len(records))
            opponent_adj_def /= min(20, len(records))
            blended_off -= 0.20 * opponent_adj_off
            blended_def -= 0.20 * opponent_adj_def

        return blended_off, blended_def, len(records)

    home_off, home_def, home_n = estimate(h, True)
    away_off, away_def, away_n = estimate(a, False)

    # Opponent-adjusted scoring: blend each team's offense with opponent defense.
    home_points = (home_off + away_def) / 2
    away_points = (away_off + home_def) / 2

    # V7.1: estimate home-court margin from prior non-neutral games.
    # Shrink the estimate toward the user setting to limit small-sample noise.
    non_neutral = history[~history.neutral.fillna(False).astype(bool)]
    if len(non_neutral):
        observed_home_margin = float((non_neutral.hs - non_neutral.as_).mean())
        prior_games = 80.0
        estimated_home_margin = (
            observed_home_margin * len(non_neutral) + home_factor * prior_games
        ) / (len(non_neutral) + prior_games)
    else:
        estimated_home_margin = float(home_factor)
    estimated_home_margin = max(0.0, min(4.0, estimated_home_margin))

    # Neutral-site games receive no home-court adjustment.
    venue_advantage = 0.0 if neutral else estimated_home_margin / 2.0
    home_points += venue_advantage
    away_points -= venue_advantage

    home_rest = away_rest = None
    rest_adjustment = 0.0
    if target_date is not None:
        home_rest = team_rest_days(history, h, target_date)
        away_rest = team_rest_days(history, a, target_date)
        if home_rest is not None and away_rest is not None:
            # Small capped adjustment: one point per rest-day difference, max +/- 1.5.
            rest_adjustment = max(-1.5, min(1.5, 0.5 * (home_rest - away_rest)))
            home_points += rest_adjustment
            away_points -= rest_adjustment

    home_points = round(max(0.0, home_points), 1)
    away_points = round(max(0.0, away_points), 1)
    margin = home_points - away_points
    # V7: widen uncertainty using historical game-margin variability.
    # This is a conservative shrinkage of extreme probabilities, not a fitted
    # calibration model; proper calibration is reported in the backtest below.
    historical_margin_sd = float((history.hs - history.as_).std()) if len(history) > 1 else spread_sd
    effective_sd = max(8.0, min(24.0, 0.80 * spread_sd + 0.20 * historical_margin_sd))
    home_probability = 0.5 * (1 + math.erf(margin / (effective_sd * math.sqrt(2))))
    home_probability = max(0.01, min(0.99, home_probability))

    return (
        home_points, away_points, round(home_points + away_points, 1),
        home_probability, home_n, away_n, home_rest, away_rest
    )


today = date.today()
st.caption("ESPN public scoreboard • V10 experimental model: shrunk historical home-court estimate and volatility-aware win uncertainty. Player/market factors require separate data sources.")
mode = st.radio("Workspace", ["Daily scan", "Prediction archive", "Backtest", "Data explorer", "Match analysis", "100-factor audit"], horizontal=True)

if mode == "Daily scan":
    target = st.date_input("Game date", today)
    look = st.slider("History lookback (days)", 30, 730, 180, 30)
    key = (league, str(target), look, home_factor, spread_sd)
    if st.button("Scan games", type="primary"):
        st.session_state.pop("scan", None)
        with st.spinner("Loading schedule and history..."):
            hist = load(target-timedelta(days=look), target-timedelta(days=1), path, groups)
            games = load(target, target, path, groups)
        if hist.empty or games.empty:
            st.warning("No games or history returned.")
        else:
            hist = completed(hist)
            if hist.empty:
                st.warning("No completed historical games.")
            else:
                rows = []
                for g in games.itertuples(index=False):
                    if g.final:
                        continue
                    # Some teams may have no completed game in the selected lookback.
                    try:
                        hp, ap, total, p, hn, an, hrest, arest = model(
                            hist, g.hid, g.aid, g.neutral, target_date=target
                        )
                    except ValueError:
                        continue
                    rows.append({"Prediction ID": f"{league}:{g.id}",
                        "Game ID": str(g.id), "Date": str(g.date), "League": league,
                        "Model version": "V10-frozen-test",
                        "Predicted at UTC": datetime.now(timezone.utc).isoformat(),
                        "Home": g.home, "Away": g.away,
                        "Home win %": round(100*p, 1), "Away win %": round(100*(1-p), 1),
                        "Raw home probability": round(p, 6),
                        "Projected home": hp, "Projected away": ap, "Projected total": total,
                        "Margin": round(hp-ap, 1), "Home history": hn, "Away history": an,
                        "Home rest days": hrest, "Away rest days": arest,
                        "Status": g.status, "Total line": config["total"],
                        "Actual home score": None, "Actual away score": None,
                        "Actual home win": None, "Result status": "PENDING"})
                st.session_state["scan"] = (key, rows)
                if rows:
                    new_archive = pd.DataFrame(rows)
                    old_archive = st.session_state.get("prediction_archive", pd.DataFrame())
                    merged = pd.concat([old_archive, new_archive], ignore_index=True)
                    st.session_state["prediction_archive"] = (
                        merged.drop_duplicates("Prediction ID", keep="last")
                        .sort_values(["Date", "League", "Home"])
                        .reset_index(drop=True)
                    )
    saved = st.session_state.get("scan")
    if saved and saved[0] == key:
        if not saved[1]:
            st.info("No upcoming games returned.")
        else:
            df = pd.DataFrame(saved[1])
            st.subheader("Individual total lines")
            st.caption("Replace the default lines with the actual line for each game.")
            edited = st.data_editor(df, disabled=[c for c in df.columns if c != "Total line"],
                hide_index=True, width="stretch", key="lines_"+str(key),
                column_config={"Total line": st.column_config.NumberColumn(min_value=0, max_value=400, step=0.5, required=True)})
            df = edited.copy()
            df["Difference"] = (df["Projected total"]-df["Total line"]).round(1)
            df["Total lean"] = df["Difference"].apply(lambda x: "OVER" if x>0 else "UNDER" if x<0 else "NO LEAN")
            st.subheader("Matchup predictions")
            st.dataframe(df, hide_index=True, width="stretch")
            st.download_button("Download predictions", df.to_csv(index=False), "predictions.csv", "text/csv")
            i = st.selectbox("Individual matchup", range(len(df)), format_func=lambda i: f"{df.iloc[i]['Home']} vs {df.iloc[i]['Away']}")
            g = df.iloc[i]
            c1,c2,c3 = st.columns(3)
            c1.metric("Home points", g["Projected home"])
            c2.metric("Away points", g["Projected away"])
            c3.metric("Total points", g["Projected total"])
            st.write(f"Home win: {g['Home win %']}% | Away win: {g['Away win %']}%")
            st.write(f"Total lean: {g['Total lean']} ({g['Difference']:+.1f} points)")
            st.caption("Daily-scan probabilities are raw model estimates; walk-forward calibration is learned only during historical backtests. A total lean is not a probability.")


elif mode == "Prediction archive":
    st.subheader("Prospective prediction archive")
    st.caption(
        "Records predictions made by Daily scan before games start. "
        "The archive is session-based unless you download the CSV and upload it again after a restart."
    )

    uploaded_archive = st.file_uploader(
        "Upload an existing prediction archive CSV (optional)",
        type=["csv"],
        key="prediction_archive_upload"
    )
    if uploaded_archive is not None:
        try:
            imported = pd.read_csv(uploaded_archive)
            required = {"Prediction ID", "Game ID", "Date", "League", "Home", "Away",
                        "Raw home probability", "Model version"}
            missing = required - set(imported.columns)
            if missing:
                st.error("This CSV is missing required archive columns: " + ", ".join(sorted(missing)))
            else:
                current = st.session_state.get("prediction_archive", pd.DataFrame())
                combined = pd.concat([current, imported], ignore_index=True)
                st.session_state["prediction_archive"] = (
                    combined.drop_duplicates("Prediction ID", keep="last")
                    .sort_values(["Date", "League", "Home"])
                    .reset_index(drop=True)
                )
                st.success(f"Imported and merged {len(imported)} archive rows.")
        except Exception as exc:
            st.error(f"Could not read archive CSV: {type(exc).__name__}: {exc}")

    archive = st.session_state.get("prediction_archive", pd.DataFrame()).copy()
    if archive.empty:
        st.info("No predictions have been archived yet. Run Daily scan and its predictions will appear here.")
    else:
        if "Result status" not in archive:
            archive["Result status"] = "PENDING"
        pending_dates = pd.to_datetime(
            archive.loc[archive["Result status"] != "FINAL", "Date"],
            errors="coerce"
        ).dropna()
        if st.button("Refresh actual results from ESPN", type="primary"):
            if pending_dates.empty:
                st.info("There are no pending games to refresh.")
            else:
                updated = archive.copy()
                refreshed_rows = 0
                with st.spinner("Checking archived game results with ESPN..."):
                    for league_name, league_rows in updated[
                        updated["Result status"] != "FINAL"
                    ].groupby("League"):
                        league_config = LEAGUES.get(league_name)
                        if league_config is None:
                            continue
                        league_dates = pd.to_datetime(league_rows["Date"], errors="coerce").dropna()
                        if league_dates.empty:
                            continue
                        results_data = load(
                            league_dates.min().date(),
                            league_dates.max().date(),
                            league_config["path"],
                            league_config["groups"]
                        )
                        if results_data.empty:
                            continue
                        by_id = results_data.drop_duplicates("id").set_index("id")
                        for idx, record in league_rows.iterrows():
                            game_id = str(record["Game ID"])
                            if game_id in by_id.index:
                                game = by_id.loc[game_id]
                                if isinstance(game, pd.DataFrame):
                                    game = game.iloc[-1]
                                if bool(game["final"]) and pd.notna(game["hs"]) and pd.notna(game["as_"]):
                                    updated.at[idx, "Actual home score"] = float(game["hs"])
                                    updated.at[idx, "Actual away score"] = float(game["as_"])
                                    updated.at[idx, "Actual home win"] = int(float(game["hs"]) > float(game["as_"]))
                                    updated.at[idx, "Result status"] = "FINAL"
                                    refreshed_rows += 1
                st.session_state["prediction_archive"] = updated
                archive = updated
                finalized = int((archive["Result status"] == "FINAL").sum())
                st.success(
                    f"Results refreshed. {refreshed_rows} new games finalized; "
                    f"{finalized} archived games have final scores."
                )

        archive = st.session_state.get("prediction_archive", archive).copy()
        final_mask = archive.get("Result status", pd.Series(index=archive.index, dtype=str)).eq("FINAL")
        st.metric("Archived predictions", len(archive))
        st.metric("Games with final results", int(final_mask.sum()))
        if final_mask.any():
            scored = archive.loc[final_mask].copy()
            scored["Raw correct"] = (
                (pd.to_numeric(scored["Raw home probability"], errors="coerce") >= 0.5)
                == pd.to_numeric(scored["Actual home win"], errors="coerce").astype(bool)
            )
            scored["Raw Brier"] = (
                pd.to_numeric(scored["Raw home probability"], errors="coerce")
                - pd.to_numeric(scored["Actual home win"], errors="coerce")
            ) ** 2
            m1, m2, m3 = st.columns(3)
            m1.metric("Live sample accuracy", f"{scored['Raw correct'].mean():.1%}")
            m2.metric("Live sample Brier", f"{scored['Raw Brier'].mean():.4f}")
            m3.metric("Final games", len(scored))
        st.dataframe(archive, hide_index=True, width="stretch")
        st.download_button(
            "Download prediction archive CSV",
            archive.to_csv(index=False),
            "basketball_prediction_archive.csv",
            "text/csv"
        )
        st.caption(
            "Important: Streamlit Community Cloud may restart and clear session memory. "
            "Download the archive after each scan and keep a backup. Upload the latest CSV when reopening the app."
        )

elif mode == "Backtest":
    end = st.date_input("End date", today-timedelta(days=1))
    test_days = st.slider("Backtest range (days)", 7, 90, 30, 1)
    start = end - timedelta(days=test_days - 1)
    st.caption(f"Testing {test_days} calendar days: {start} through {end}.")
    warm = st.slider("Warm-up history (days)", 7, 365, 90, 7)
    st.caption("Walk-forward test: only earlier UTC dates are used; same-day results are excluded.")
    if st.button("Run backtest", type="primary"):
        if start > end or (end-start).days > 90 or end >= today:
            st.error("Choose up to 91 days, ending before today.")
            st.stop()
        data = load(start-timedelta(days=warm), end, path, groups)
        if data.empty:
            st.warning("No data.")
            st.stop()
        data = completed(data)
        results = []
        rating_cache = {}
        skipped = {"insufficient_history": 0, "model_error": 0}
        # Build out-of-sample predictions throughout warm-up AND test periods.
        # Warm-up predictions become calibration training examples for later dates.
        candidate_games = [
            g for g in data.itertuples(index=False)
            if pd.notna(g.hs) and pd.notna(g.as_) and g.hs != g.as_
        ]
        test_candidate_count = sum(g.date >= start.isoformat() for g in candidate_games)
        progress = st.progress(0)
        progress_text = st.empty()
        total_candidates = max(1, len(candidate_games))
        for game_number, g in enumerate(candidate_games, start=1):
            hist = data[data.date < g.date]
            if len(hist) < 20:
                skipped["insufficient_history"] += 1
                progress.progress(game_number / total_candidates)
                progress_text.caption(
                    f"Evaluating game {game_number}/{total_candidates} "
                    f"({len(results)} predictions; {sum(skipped.values())} skipped)"
                )
                continue
            # Build the opponent ratings once per date from strictly earlier games.
            if g.date not in rating_cache:
                rating_cache[g.date] = opponent_adjusted_ratings(hist, as_of=g.date)
            try:
                hp, ap, total, p, hn, an, hrest, arest = model(
                    hist, g.hid, g.aid, g.neutral,
                    target_date=g.date,
                    opponent_ratings=rating_cache[g.date]
                )
            except (ValueError, KeyError, TypeError, ZeroDivisionError):
                skipped["model_error"] += 1
                progress.progress(game_number / total_candidates)
                progress_text.caption(
                    f"Evaluating game {game_number}/{total_candidates} "
                    f"({len(results)} predictions; {sum(skipped.values())} skipped)"
                )
                continue
            y = int(g.hs > g.as_)
            results.append(dict(date=g.date, home=g.home, away=g.away,
                p_home_raw=p, home_won=y,
                projected_home=hp, projected_away=ap, projected_total=total,
                actual_home=g.hs, actual_away=g.as_, actual_total=g.hs+g.as_,
                home_error=hp-g.hs, away_error=ap-g.as_, total_error=total-g.hs-g.as_,
                absolute_error=abs(total-g.hs-g.as_), home_history=hn, away_history=an, home_rest_days=hrest, away_rest_days=arest,
                ))
            progress.progress(game_number / total_candidates)
            progress_text.caption(
                f"Evaluating game {game_number}/{total_candidates} "
                f"({len(results)} predictions completed)"
            )
        progress.empty()
        progress_text.empty()
        if not results:
            st.warning("Insufficient completed games.")
        else:
            all_predictions = pd.DataFrame(results).sort_values("date").reset_index(drop=True)
            calibrated, calibration_method = expanding_probability_calibration(
                all_predictions["p_home_raw"].tolist(),
                all_predictions["home_won"].tolist(),
                all_predictions["date"].tolist(),
                min_history=60
            )
            all_predictions["p_home"] = calibrated
            all_predictions["calibration_method"] = calibration_method
            # Score only the requested test window; warm-up rows train calibration only.
            df = all_predictions[
                all_predictions["date"] >= start.isoformat()
            ].copy().reset_index(drop=True)
            if df.empty:
                st.warning("No test-window games could be evaluated after the warm-up period.")
                st.stop()

            # Score raw and walk-forward-calibrated probabilities independently.
            df["raw_correct"] = ((df["p_home_raw"] >= 0.5) == df["home_won"].astype(bool)).astype(int)
            df["calibrated_correct"] = ((df["p_home"] >= 0.5) == df["home_won"].astype(bool)).astype(int)
            df["raw_brier"] = (df["p_home_raw"] - df["home_won"]) ** 2
            df["calibrated_brier"] = (df["p_home"] - df["home_won"]) ** 2
            df["correct"] = df["calibrated_correct"]
            df["brier"] = df["calibrated_brier"]

            calibrated_mask = df["calibration_method"].astype(str).str.startswith("Expanding Platt")
            calibrated_games = int(calibrated_mask.sum())
            raw_games = int(len(df) - calibrated_games)

            # Compare calibration on exactly the same games where it was applied.
            # Full-window metrics remain useful, but can hide calibration's effect
            # because warm-up rows are intentionally unchanged.
            if calibrated_games:
                calibrated_subset = df.loc[calibrated_mask].copy()
                subset_raw_p = calibrated_subset["p_home_raw"].clip(1e-6, 1-1e-6)
                subset_cal_p = calibrated_subset["p_home"].clip(1e-6, 1-1e-6)
                subset_raw_brier = float(
                    ((subset_raw_p - calibrated_subset["home_won"]) ** 2).mean()
                )
                subset_cal_brier = float(
                    ((subset_cal_p - calibrated_subset["home_won"]) ** 2).mean()
                )
                subset_raw_log_loss = float(-(
                    calibrated_subset["home_won"] * subset_raw_p.apply(math.log) +
                    (1-calibrated_subset["home_won"]) * (1-subset_raw_p).apply(math.log)
                ).mean())
                subset_cal_log_loss = float(-(
                    calibrated_subset["home_won"] * subset_cal_p.apply(math.log) +
                    (1-calibrated_subset["home_won"]) * (1-subset_cal_p).apply(math.log)
                ).mean())
                subset_raw_accuracy = float(
                    ((subset_raw_p >= 0.5) == calibrated_subset["home_won"].astype(bool)).mean()
                )
                subset_cal_accuracy = float(
                    ((subset_cal_p >= 0.5) == calibrated_subset["home_won"].astype(bool)).mean()
                )

            eps = 1e-6
            raw_p = df["p_home_raw"].clip(eps, 1-eps)
            calibrated_p = df["p_home"].clip(eps, 1-eps)
            raw_log_loss = float(-(df.home_won*raw_p.apply(math.log) +
                                   (1-df.home_won)*(1-raw_p).apply(math.log)).mean())
            calibrated_log_loss = float(-(df.home_won*calibrated_p.apply(math.log) +
                                          (1-df.home_won)*(1-calibrated_p).apply(math.log)).mean())

            a,b,c,d = st.columns(4)
            a.metric("Games", len(df))
            b.metric("Raw accuracy", f"{df.raw_correct.mean():.1%}")
            c.metric("Raw Brier", f"{df.raw_brier.mean():.3f}")
            d.metric("Total MAE", f"{df.absolute_error.mean():.2f}")

            st.markdown("### Raw vs calibrated performance")
            comparison = pd.DataFrame([
                {"Metric": "Games scored", "Raw": len(df), "Walk-forward calibrated": len(df)},
                {"Metric": "Games actually calibrated", "Raw": 0, "Walk-forward calibrated": calibrated_games},
                {"Metric": "Win accuracy", "Raw": f"{df.raw_correct.mean():.1%}", "Walk-forward calibrated": f"{df.calibrated_correct.mean():.1%}"},
                {"Metric": "Brier score (lower is better)", "Raw": f"{df.raw_brier.mean():.4f}", "Walk-forward calibrated": f"{df.calibrated_brier.mean():.4f}"},
                {"Metric": "Log loss (lower is better)", "Raw": f"{raw_log_loss:.4f}", "Walk-forward calibrated": f"{calibrated_log_loss:.4f}"},
            ])
            st.dataframe(comparison, hide_index=True, width="stretch")
            if calibrated_games:
                st.markdown("#### Calibration effect on calibrated games only")
                paired_comparison = pd.DataFrame([
                    {"Metric": "Games", "Raw probabilities": calibrated_games, "Calibrated probabilities": calibrated_games},
                    {"Metric": "Win accuracy", "Raw probabilities": f"{subset_raw_accuracy:.1%}", "Calibrated probabilities": f"{subset_cal_accuracy:.1%}"},
                    {"Metric": "Brier score (lower is better)", "Raw probabilities": f"{subset_raw_brier:.4f}", "Calibrated probabilities": f"{subset_cal_brier:.4f}"},
                    {"Metric": "Log loss (lower is better)", "Raw probabilities": f"{subset_raw_log_loss:.4f}", "Calibrated probabilities": f"{subset_cal_log_loss:.4f}"},
                ])
                st.dataframe(paired_comparison, hide_index=True, width="stretch")
            if calibrated_games == 0:
                st.warning(
                    f"Calibration has not started: all {len(df)} test games used raw probabilities. "
                    "The calibrator requires at least 60 earlier out-of-sample predictions."
                )
            else:
                st.info(
                    f"Calibration was applied to {calibrated_games} of {len(df)} test games. "
                    f"{raw_games} test games remained raw because the earlier-history requirement was not yet met."
                )
                if df.loc[calibrated_mask, "calibrated_brier"].mean() > df.loc[calibrated_mask, "raw_brier"].mean():
                    st.warning(
                        "On the calibrated subset, Brier score worsened versus raw probabilities. "
                        "Treat calibration as experimental; do not assume it improves predictions."
                    )
                if calibrated_games < 100:
                    st.caption(
                        f"Only {calibrated_games} test games were calibrated. This is too small to establish "
                        "a reliable calibration advantage; collect a larger walk-forward sample."
                    )
            st.markdown("### Backtest coverage")
            coverage = len(df) / max(1, test_candidate_count)
            warmup_predictions = int((all_predictions["date"] < start.isoformat()).sum())
            st.write(f"Test-window completed games considered: **{test_candidate_count}**")
            st.write(f"Test-window games successfully evaluated: **{len(df)}** ({coverage:.1%})")
            st.write(f"Warm-up out-of-sample predictions available for calibration: **{warmup_predictions}**")
            st.write(f"Skipped games across warm-up and test: **{sum(skipped.values())}**")
            st.write(f"Skipped for insufficient prior history: **{skipped['insufficient_history']}**")
            st.write(f"Skipped after model/data errors: **{skipped['model_error']}**")
            st.write("Home points MAE:", round(df.home_error.abs().mean(), 2))
            st.write("Away points MAE:", round(df.away_error.abs().mean(), 2))
            st.write("Home scoring bias:", round(df.home_error.mean(), 2))
            st.write("Away scoring bias:", round(df.away_error.mean(), 2))
            st.write("Predicted home favorites:", f"{(df.p_home>=.5).mean():.1%}")
            st.write("Actual home wins:", f"{df.home_won.mean():.1%}")
            st.write("Raw log loss:", round(raw_log_loss, 4))
            st.write("Walk-forward calibrated log loss:", round(calibrated_log_loss, 4))
            st.write(
                "Calibration rule:",
                "Warm-up games are first predicted using earlier games only, then their outcomes can train calibration "
                "for later dates. A game is calibrated only when at least 60 earlier out-of-sample predictions exist. "
                "Games on the same date never train one another."
            )
            calibration = df.copy()
            calibration["Probability band"] = pd.cut(
                calibration.p_home,
                bins=[0, .4, .5, .6, .7, .8, .9, 1.0],
                include_lowest=True
            )
            calibration_table = calibration.groupby("Probability band", observed=False).agg(
                Games=("home_won", "size"),
                Mean_predicted_home_win=("p_home", "mean"),
                Actual_home_win_rate=("home_won", "mean")
            ).reset_index()
            calibration_table["Mean_predicted_home_win"] = (100*calibration_table["Mean_predicted_home_win"]).round(1)
            calibration_table["Actual_home_win_rate"] = (100*calibration_table["Actual_home_win_rate"]).round(1)
            st.markdown("### Probability calibration (walk-forward probabilities)")
            st.dataframe(calibration_table, hide_index=True, width="stretch")

            raw_calibration = df.copy()
            raw_calibration["Probability band"] = pd.cut(
                raw_calibration.p_home_raw,
                bins=[0, .4, .5, .6, .7, .8, .9, 1.0],
                include_lowest=True
            )
            raw_table = raw_calibration.groupby("Probability band", observed=False).agg(
                Games=("home_won", "size"),
                Mean_predicted_home_win=("p_home_raw", "mean"),
                Actual_home_win_rate=("home_won", "mean")
            ).reset_index()
            raw_table["Mean_predicted_home_win"] = (100*raw_table["Mean_predicted_home_win"]).round(1)
            raw_table["Actual_home_win_rate"] = (100*raw_table["Actual_home_win_rate"]).round(1)
            st.markdown("### Probability calibration (raw model probabilities)")
            st.dataframe(raw_table, hide_index=True, width="stretch")
            monthly = df.copy()
            monthly["Month"] = pd.to_datetime(monthly.date).dt.to_period("M").astype(str)
            monthly_table = monthly.groupby("Month").agg(
                Games=("home_won", "size"),
                Accuracy=("correct", "mean"),
                Brier=("brier", "mean"),
                Total_MAE=("absolute_error", "mean")
            ).reset_index()
            monthly_table["Accuracy"] = (100*monthly_table["Accuracy"]).round(1)
            monthly_table["Brier"] = monthly_table["Brier"].round(3)
            monthly_table["Total_MAE"] = monthly_table["Total_MAE"].round(2)
            st.markdown("### Results by month")
            st.dataframe(monthly_table, hide_index=True, width="stretch")
            st.caption(
                "Walk-forward calibration is date-batched: each game can use only completed games from strictly earlier dates. "
                "Same-date outcomes never train one another. Raw and calibrated metrics are both reported; "
                "warm-up predictions train calibration for later test dates; if fewer than 60 earlier predictions "
                "exist, the calibrated probability remains raw. "
                "Lower Brier score, log loss and MAE are better. This remains experimental."
            )
            st.dataframe(df, width="stretch")
            st.download_button("Export backtest", df.to_csv(index=False), "backtest.csv", "text/csv")

elif mode == "Data explorer":
    end = st.date_input("End date", today-timedelta(days=1))
    start = st.date_input("Start date", end-timedelta(days=7))
    if st.button("Load results"):
        if start > end or (end-start).days > 90:
            st.error("Choose a valid range of at most 91 days.")
            st.stop()
        df = load(start, end, path, groups)
        if df.empty:
            st.info("No results.")
            st.stop()
        df["total_points"] = df.hs+df.as_
        st.dataframe(df, width="stretch")
        st.download_button("Export CSV", df.to_csv(index=False), "games.csv", "text/csv")
        teams = sorted(set(df.home) | set(df.away))
        t1 = st.selectbox("Team 1", teams)
        t2 = st.selectbox("Team 2", teams, index=min(1,len(teams)-1))
        hh = df[df.final & (((df.home==t1)&(df.away==t2)) | ((df.home==t2)&(df.away==t1)))]
        st.write(f"{len(hh)} completed meetings in selected range")
        st.dataframe(hh, width="stretch")

elif mode == "100-factor audit":
    st.subheader("V10 — 100-factor inventory and data availability")
    st.caption("This audits candidate factors; it does not claim all 100 are currently measured or used.")
    factor_rows = []
    factor_rows.append({"Category": 'Team strength', "Factor": 'Elo rating', "Current status": 'Available / derived'})
    factor_rows.append({"Category": 'Team strength', "Factor": 'Opponent-adjusted Elo', "Current status": 'Available / derived'})
    factor_rows.append({"Category": 'Team strength', "Factor": 'Overall win rate', "Current status": 'Available / derived'})
    factor_rows.append({"Category": 'Team strength', "Factor": 'Home win rate', "Current status": 'Available / derived'})
    factor_rows.append({"Category": 'Team strength', "Factor": 'Away win rate', "Current status": 'Available / derived'})
    factor_rows.append({"Category": 'Team strength', "Factor": 'Offensive rating proxy', "Current status": 'Available / derived'})
    factor_rows.append({"Category": 'Team strength', "Factor": 'Defensive rating proxy', "Current status": 'Available / derived'})
    factor_rows.append({"Category": 'Team strength', "Factor": 'Net rating proxy', "Current status": 'Available / derived'})
    factor_rows.append({"Category": 'Team strength', "Factor": 'Average point differential', "Current status": 'Available / derived'})
    factor_rows.append({"Category": 'Team strength', "Factor": 'Strength of schedule proxy', "Current status": 'Partial / proxy'})
    factor_rows.append({"Category": 'Recent form', "Factor": 'Last 3 game margin', "Current status": 'Available / derived'})
    factor_rows.append({"Category": 'Recent form', "Factor": 'Last 5 game margin', "Current status": 'Available / derived'})
    factor_rows.append({"Category": 'Recent form', "Factor": 'Last 10 game margin', "Current status": 'Available / derived'})
    factor_rows.append({"Category": 'Recent form', "Factor": 'Last 20 game margin', "Current status": 'Available / derived'})
    factor_rows.append({"Category": 'Recent form', "Factor": 'Weighted recent margin', "Current status": 'Available / derived'})
    factor_rows.append({"Category": 'Recent form', "Factor": 'Scoring trend', "Current status": 'Available / derived'})
    factor_rows.append({"Category": 'Recent form', "Factor": 'Defensive trend', "Current status": 'Available / derived'})
    factor_rows.append({"Category": 'Recent form', "Factor": 'Win streak', "Current status": 'Available / derived'})
    factor_rows.append({"Category": 'Recent form', "Factor": 'Loss streak', "Current status": 'Available / derived'})
    factor_rows.append({"Category": 'Recent form', "Factor": 'Form volatility', "Current status": 'Available / derived'})
    factor_rows.append({"Category": 'Scoring and efficiency', "Factor": 'Points scored average', "Current status": 'Available / derived'})
    factor_rows.append({"Category": 'Scoring and efficiency', "Factor": 'Points allowed average', "Current status": 'Available / derived'})
    factor_rows.append({"Category": 'Scoring and efficiency', "Factor": 'Combined points average', "Current status": 'Available / derived'})
    factor_rows.append({"Category": 'Scoring and efficiency', "Factor": 'Scoring pace proxy', "Current status": 'Partial / proxy'})
    factor_rows.append({"Category": 'Scoring and efficiency', "Factor": 'Points per game trend', "Current status": 'Available / derived'})
    factor_rows.append({"Category": 'Scoring and efficiency', "Factor": 'Opponent points trend', "Current status": 'Available / derived'})
    factor_rows.append({"Category": 'Scoring and efficiency', "Factor": 'Score differential variance', "Current status": 'Available / derived'})
    factor_rows.append({"Category": 'Scoring and efficiency', "Factor": 'Overtime frequency', "Current status": 'Partial / proxy'})
    factor_rows.append({"Category": 'Scoring and efficiency', "Factor": 'Period scoring profile', "Current status": 'Partial / proxy'})
    factor_rows.append({"Category": 'Scoring and efficiency', "Factor": 'First-half scoring profile', "Current status": 'Partial / proxy'})
    factor_rows.append({"Category": 'Venue and travel', "Factor": 'Home-court record', "Current status": 'Available / derived'})
    factor_rows.append({"Category": 'Venue and travel', "Factor": 'Away record', "Current status": 'Available / derived'})
    factor_rows.append({"Category": 'Venue and travel', "Factor": 'Home scoring average', "Current status": 'Available / derived'})
    factor_rows.append({"Category": 'Venue and travel', "Factor": 'Away scoring average', "Current status": 'Available / derived'})
    factor_rows.append({"Category": 'Venue and travel', "Factor": 'Home defensive average', "Current status": 'Available / derived'})
    factor_rows.append({"Category": 'Venue and travel', "Factor": 'Away defensive average', "Current status": 'Available / derived'})
    factor_rows.append({"Category": 'Venue and travel', "Factor": 'Neutral-court record', "Current status": 'Available / derived'})
    factor_rows.append({"Category": 'Venue and travel', "Factor": 'Venue-adjusted offense', "Current status": 'Available / derived'})
    factor_rows.append({"Category": 'Venue and travel', "Factor": 'Venue-adjusted defense', "Current status": 'Available / derived'})
    factor_rows.append({"Category": 'Venue and travel', "Factor": 'Travel distance', "Current status": 'Partial / proxy'})
    factor_rows.append({"Category": 'Rest and schedule', "Factor": 'Days since last game', "Current status": 'Available / derived'})
    factor_rows.append({"Category": 'Rest and schedule', "Factor": 'Back-to-back indicator', "Current status": 'Available / derived'})
    factor_rows.append({"Category": 'Rest and schedule', "Factor": 'Games in last 4 days', "Current status": 'Available / derived'})
    factor_rows.append({"Category": 'Rest and schedule', "Factor": 'Games in last 7 days', "Current status": 'Available / derived'})
    factor_rows.append({"Category": 'Rest and schedule', "Factor": 'Games in last 14 days', "Current status": 'Available / derived'})
    factor_rows.append({"Category": 'Rest and schedule', "Factor": 'Consecutive road games', "Current status": 'Partial / proxy'})
    factor_rows.append({"Category": 'Rest and schedule', "Factor": 'Rest advantage', "Current status": 'Available / derived'})
    factor_rows.append({"Category": 'Rest and schedule', "Factor": 'Schedule congestion', "Current status": 'Available / derived'})
    factor_rows.append({"Category": 'Rest and schedule', "Factor": 'Time-zone change', "Current status": 'Partial / proxy'})
    factor_rows.append({"Category": 'Rest and schedule', "Factor": 'Long road-trip indicator', "Current status": 'Partial / proxy'})
    factor_rows.append({"Category": 'Head-to-head', "Factor": 'Last 5 H2H wins', "Current status": 'Available / derived'})
    factor_rows.append({"Category": 'Head-to-head', "Factor": 'Last 10 H2H wins', "Current status": 'Available / derived'})
    factor_rows.append({"Category": 'Head-to-head', "Factor": 'H2H average margin', "Current status": 'Available / derived'})
    factor_rows.append({"Category": 'Head-to-head', "Factor": 'H2H average total', "Current status": 'Available / derived'})
    factor_rows.append({"Category": 'Head-to-head', "Factor": 'Recent H2H margin', "Current status": 'Available / derived'})
    factor_rows.append({"Category": 'Head-to-head', "Factor": 'Home-team H2H record', "Current status": 'Available / derived'})
    factor_rows.append({"Category": 'Head-to-head', "Factor": 'Away-team H2H record', "Current status": 'Available / derived'})
    factor_rows.append({"Category": 'Head-to-head', "Factor": 'H2H scoring trend', "Current status": 'Partial / proxy'})
    factor_rows.append({"Category": 'Head-to-head', "Factor": 'H2H venue split', "Current status": 'Partial / proxy'})
    factor_rows.append({"Category": 'Head-to-head', "Factor": 'H2H sample reliability', "Current status": 'Partial / proxy'})
    factor_rows.append({"Category": 'First half and periods', "Factor": 'First-half points for', "Current status": 'Partial / if linescores supplied'})
    factor_rows.append({"Category": 'First half and periods', "Factor": 'First-half points against', "Current status": 'Partial / if linescores supplied'})
    factor_rows.append({"Category": 'First half and periods', "Factor": 'First-half win rate', "Current status": 'Partial / if linescores supplied'})
    factor_rows.append({"Category": 'First half and periods', "Factor": 'First-half margin', "Current status": 'Partial / if linescores supplied'})
    factor_rows.append({"Category": 'First half and periods', "Factor": 'Period 1 scoring', "Current status": 'Partial / if linescores supplied'})
    factor_rows.append({"Category": 'First half and periods', "Factor": 'Period 2 scoring', "Current status": 'Partial / if linescores supplied'})
    factor_rows.append({"Category": 'First half and periods', "Factor": 'Period 3 scoring', "Current status": 'Partial / if linescores supplied'})
    factor_rows.append({"Category": 'First half and periods', "Factor": 'Period 4 scoring', "Current status": 'Partial / if linescores supplied'})
    factor_rows.append({"Category": 'First half and periods', "Factor": 'Second-half scoring', "Current status": 'Partial / if linescores supplied'})
    factor_rows.append({"Category": 'First half and periods', "Factor": 'Period scoring consistency', "Current status": 'Partial / if linescores supplied'})
    factor_rows.append({"Category": 'Players and availability', "Factor": 'Player availability', "Current status": 'Requires another data source'})
    factor_rows.append({"Category": 'Players and availability', "Factor": 'Starting lineup strength', "Current status": 'Requires another data source'})
    factor_rows.append({"Category": 'Players and availability', "Factor": 'Injured player impact', "Current status": 'Requires another data source'})
    factor_rows.append({"Category": 'Players and availability', "Factor": 'Minutes availability', "Current status": 'Requires another data source'})
    factor_rows.append({"Category": 'Players and availability', "Factor": 'Top scorer availability', "Current status": 'Requires another data source'})
    factor_rows.append({"Category": 'Players and availability', "Factor": 'Rebound rate', "Current status": 'Requires another data source'})
    factor_rows.append({"Category": 'Players and availability', "Factor": 'Assist rate', "Current status": 'Requires another data source'})
    factor_rows.append({"Category": 'Players and availability', "Factor": 'Player efficiency rating', "Current status": 'Requires another data source'})
    factor_rows.append({"Category": 'Players and availability', "Factor": 'Bench depth', "Current status": 'Requires another data source'})
    factor_rows.append({"Category": 'Players and availability', "Factor": 'Lineup continuity', "Current status": 'Requires another data source'})
    factor_rows.append({"Category": 'Tactical matchup', "Factor": 'Rebounding matchup', "Current status": 'Requires another data source'})
    factor_rows.append({"Category": 'Tactical matchup', "Factor": 'Turnover matchup', "Current status": 'Requires another data source'})
    factor_rows.append({"Category": 'Tactical matchup', "Factor": 'Three-point matchup', "Current status": 'Requires another data source'})
    factor_rows.append({"Category": 'Tactical matchup', "Factor": 'Free-throw rate matchup', "Current status": 'Requires another data source'})
    factor_rows.append({"Category": 'Tactical matchup', "Factor": 'Paint scoring matchup', "Current status": 'Requires another data source'})
    factor_rows.append({"Category": 'Tactical matchup', "Factor": 'Transition scoring matchup', "Current status": 'Requires another data source'})
    factor_rows.append({"Category": 'Tactical matchup', "Factor": 'Opponent shot profile', "Current status": 'Requires another data source'})
    factor_rows.append({"Category": 'Tactical matchup', "Factor": 'Foul tendency matchup', "Current status": 'Requires another data source'})
    factor_rows.append({"Category": 'Tactical matchup', "Factor": 'Pace matchup', "Current status": 'Requires another data source'})
    factor_rows.append({"Category": 'Tactical matchup', "Factor": 'Coaching and tactical tendency', "Current status": 'Requires another data source'})
    factor_rows.append({"Category": 'Market and calibration', "Factor": 'Opening moneyline', "Current status": 'Requires another data source'})
    factor_rows.append({"Category": 'Market and calibration', "Factor": 'Current moneyline', "Current status": 'Requires another data source'})
    factor_rows.append({"Category": 'Market and calibration', "Factor": 'Closing moneyline', "Current status": 'Requires another data source'})
    factor_rows.append({"Category": 'Market and calibration', "Factor": 'Moneyline movement', "Current status": 'Requires another data source'})
    factor_rows.append({"Category": 'Market and calibration', "Factor": 'Bookmaker consensus', "Current status": 'Requires another data source'})
    factor_rows.append({"Category": 'Market and calibration', "Factor": 'Market spread', "Current status": 'Requires another data source'})
    factor_rows.append({"Category": 'Market and calibration', "Factor": 'Spread movement', "Current status": 'Requires another data source'})
    factor_rows.append({"Category": 'Market and calibration', "Factor": 'Market total', "Current status": 'Requires another data source'})
    factor_rows.append({"Category": 'Market and calibration', "Factor": 'Total movement', "Current status": 'Requires another data source'})
    factor_rows.append({"Category": 'Market and calibration', "Factor": 'Market-implied probability', "Current status": 'Requires another data source'})
    audit_df = pd.DataFrame(factor_rows)
    st.metric("Candidate factors catalogued", len(audit_df))
    st.metric("Categories", int(audit_df["Category"].nunique()))
    st.dataframe(audit_df, hide_index=True, width="stretch")
    st.download_button("Download factor audit", audit_df.to_csv(index=False), "v10_factor_audit.csv", "text/csv")
    st.warning("Player availability, detailed box-score efficiency and historical bookmaker movement are not supplied by the current scoreboard feed. They are not fabricated or treated as zero.")

else:
    st.subheader("Match analysis")
    st.caption("Team comparison and head-to-head analysis are calculated from completed ESPN games in the selected date range.")
    end = st.date_input("Analysis end date", today-timedelta(days=1), key="analysis_end")
    start = st.date_input("Analysis start date", end-timedelta(days=180), key="analysis_start")
    if st.button("Load matchup data", type="primary", key="load_match_analysis"):
        if start > end or (end-start).days > 730:
            st.error("Choose a valid date range of at most 731 days.")
            st.stop()
        data = load(start, end, path, groups)
        if data.empty:
            st.warning("No matches returned for this league and date range.")
            st.stop()
        data = completed(data)
        if data.empty:
            st.warning("No completed games in this date range.")
            st.stop()
        st.session_state["analysis_data"] = data

    data = st.session_state.get("analysis_data")
    if data is not None and not data.empty:
        teams = sorted(set(data.home.dropna()) | set(data.away.dropna()))
        if len(teams) < 2:
            st.info("Not enough teams in the selected data.")
        else:
            c1, c2 = st.columns(2)
            home_team = c1.selectbox("Home team", teams, key="analysis_home")
            away_options = [t for t in teams if t != home_team]
            away_team = c2.selectbox("Away team", away_options, key="analysis_away")

            def team_games(frame, team):
                return frame[(frame.hid == str(frame.loc[(frame.home == team), "hid"].iloc[0]) if (frame.home == team).any() else frame.hid == "__none__") |
                             (frame.aid == str(frame.loc[(frame.away == team), "aid"].iloc[0]) if (frame.away == team).any() else frame.aid == "__none__")].sort_values("time")

            # Team identity is taken from either home or away rows; names are the stable selector.
            tg_home = data[(data.home == home_team) | (data.away == home_team)].sort_values("time")
            tg_away = data[(data.home == away_team) | (data.away == away_team)].sort_values("time")

            def summarize_team(games, team):
                if games.empty:
                    return {}
                is_home = games.home == team
                scored = games.hs.where(is_home, games.as_)
                conceded = games.as_.where(is_home, games.hs)
                wins = ((is_home & (games.hs > games.as_)) | (~is_home & (games.as_ > games.hs)))
                return {
                    "Games": len(games),
                    "Wins": int(wins.sum()),
                    "Win %": round(100*wins.mean(), 1),
                    "Avg scored": round(scored.mean(), 1),
                    "Avg conceded": round(conceded.mean(), 1),
                    "Avg margin": round((scored-conceded).mean(), 1),
                    "Avg total": round((games.hs+games.as_).mean(), 1),
                }

            s1, s2 = summarize_team(tg_home, home_team), summarize_team(tg_away, away_team)
            st.markdown("### Team comparison")
            comparison = pd.DataFrame([s1, s2], index=[home_team, away_team]).T
            st.dataframe(comparison, width="stretch")

            # Venue splits, calculated separately for each team's home and away games.
            st.markdown("### Home / away performance")
            venue_rows = []
            for team, games in [(home_team, tg_home), (away_team, tg_away)]:
                for venue_name, subset in [("Home", games[games.home == team]),
                                           ("Away", games[games.away == team])]:
                    if subset.empty:
                        venue_rows.append({"Team": team, "Venue": venue_name, "Games": 0,
                                           "Wins": 0, "Win %": None, "Avg scored": None,
                                           "Avg conceded": None, "Avg margin": None, "Avg total": None})
                        continue
                    scored = subset.hs if venue_name == "Home" else subset.as_
                    conceded = subset.as_ if venue_name == "Home" else subset.hs
                    wins = scored > conceded
                    venue_rows.append({
                        "Team": team, "Venue": venue_name, "Games": len(subset),
                        "Wins": int(wins.sum()), "Win %": round(100*wins.mean(), 1),
                        "Avg scored": round(scored.mean(), 1),
                        "Avg conceded": round(conceded.mean(), 1),
                        "Avg margin": round((scored-conceded).mean(), 1),
                        "Avg total": round((subset.hs+subset.as_).mean(), 1)
                    })
            st.dataframe(pd.DataFrame(venue_rows), hide_index=True, width="stretch")

            st.markdown("### Historical handicap and totals")
            st.caption("Rates are calculated from completed games in the selected date range. They are descriptive, not predictions.")
            line_col1, line_col2 = st.columns(2)
            spread_line = line_col1.number_input(
                f"{home_team} handicap line (points)", min_value=-50.0, max_value=50.0,
                value=-5.5, step=0.5, key="analysis_spread_line")
            total_line = line_col2.number_input(
                "Match total points line", min_value=50.0, max_value=400.0,
                value=float(config["total"]), step=0.5, key="analysis_total_line")

            def team_margin(games, team):
                return (games.hs - games.as_) if (games.home == team).all() else pd.Series(dtype=float)

            # Use each team's own score margin; positive means that team won by that many.
            def margins_for(games, team):
                return games.apply(
                    lambda r: (r.hs-r.as_) if r.home == team else (r.as_-r.hs), axis=1)

            margin_home = margins_for(tg_home, home_team)
            margin_away = margins_for(tg_away, away_team)
            totals_home = tg_home.hs + tg_home.as_
            totals_away = tg_away.hs + tg_away.as_
            h2h_all_totals = None
            h2h_all_margins = None

            market_rows = []
            for label, margins, totals in [
                (home_team, margin_home, totals_home),
                (away_team, margin_away, totals_away)
            ]:
                # A negative handicap means the selected team is giving points.
                cover = (margins + spread_line) > 0 if label == home_team else (margins - spread_line) > 0
                market_rows.append({
                    "Team": label, "Games": len(margins),
                    "Win %": round(100*(margins > 0).mean(), 1) if len(margins) else None,
                    "Handicap cover %": round(100*cover.mean(), 1) if len(cover) else None,
                    "Over %": round(100*(totals > total_line).mean(), 1) if len(totals) else None,
                    "Under %": round(100*(totals < total_line).mean(), 1) if len(totals) else None,
                    "Push %": round(100*(totals == total_line).mean(), 1) if len(totals) else None
                })
            st.dataframe(pd.DataFrame(market_rows), hide_index=True, width="stretch")
            st.caption("Handicap convention: the home team's entered line is applied to its historical margin; the away team's comparison uses the opposite line. Pushes are excluded from over/under win rates.")

            st.markdown("### First-half / period analysis")
            period_rows = []
            for team, games in [(home_team, tg_home), (away_team, tg_away)]:
                for venue_name, subset in [("All games", games)]:
                    if subset.empty:
                        continue
                    is_home_rows = subset.home == team

                    # Some ESPN league responses do not include linescores.
                    # Use aligned missing-value Series instead of assuming these columns exist.
                    def period_column(frame, column):
                        values = frame[column] if column in frame.columns else pd.Series(
                            float("nan"), index=frame.index, dtype="float64")
                        return pd.to_numeric(values, errors="coerce")

                    h_p1 = period_column(subset, "h_p1")
                    h_p2 = period_column(subset, "h_p2")
                    h_p3 = period_column(subset, "h_p3")
                    h_p4 = period_column(subset, "h_p4")
                    a_p1 = period_column(subset, "a_p1")
                    a_p2 = period_column(subset, "a_p2")
                    a_p3 = period_column(subset, "a_p3")
                    a_p4 = period_column(subset, "a_p4")

                    own_p1 = h_p1.where(is_home_rows, a_p1)
                    own_p2 = h_p2.where(is_home_rows, a_p2)
                    opp_p1 = a_p1.where(is_home_rows, h_p1)
                    opp_p2 = a_p2.where(is_home_rows, h_p2)
                    own_p3 = h_p3.where(is_home_rows, a_p3)
                    own_p4 = h_p4.where(is_home_rows, a_p4)
                    opp_p3 = a_p3.where(is_home_rows, h_p3)
                    opp_p4 = a_p4.where(is_home_rows, h_p4)
                    first_half = own_p1 + own_p2
                    opp_first_half = opp_p1 + opp_p2
                    period_rows.append({
                        "Team": team, "Games with period data": int(first_half.notna().sum()),
                        "1st half scored": round(first_half.mean(), 1) if first_half.notna().any() else None,
                        "1st half conceded": round(opp_first_half.mean(), 1) if opp_first_half.notna().any() else None,
                        "1st half win %": round(100*(first_half > opp_first_half).mean(), 1) if first_half.notna().any() else None,
                        "Period 1 avg": round(own_p1.mean(), 1) if own_p1.notna().any() else None,
                        "Period 2 avg": round(own_p2.mean(), 1) if own_p2.notna().any() else None,
                        "Period 3 avg": round(own_p3.mean(), 1) if own_p3.notna().any() else None,
                        "Period 4 avg": round(own_p4.mean(), 1) if own_p4.notna().any() else None
                    })
            st.dataframe(pd.DataFrame(period_rows), hide_index=True, width="stretch")
            st.caption("Period data is shown only when ESPN supplies linescores. For leagues using halves rather than four quarters, period labels may represent the source's periods; missing values are left blank.")

            st.markdown("### Team totals analysis")
            st.caption("Team totals use a separate team-points line. The match total line above applies to both teams combined.")
            team_line_default = round((float(config["total"]) / 2) * 2) / 2
            team_total_line = st.number_input(
                "Individual team points line",
                min_value=40.0, max_value=250.0,
                value=float(team_line_default), step=0.5,
                key="analysis_team_total_line"
            )
            team_total_rows = []
            for team, games in [(home_team, tg_home), (away_team, tg_away)]:
                is_home_rows = games.home == team
                scored = games.hs.where(is_home_rows, games.as_)
                conceded = games.as_.where(is_home_rows, games.hs)
                team_total_rows.append({
                    "Team": team, "Games": len(games),
                    "Team line": team_total_line,
                    "Team points over line %": round(100*(scored > team_total_line).mean(), 1) if len(scored) else None,
                    "Team points under line %": round(100*(scored < team_total_line).mean(), 1) if len(scored) else None,
                    "Team line push %": round(100*(scored == team_total_line).mean(), 1) if len(scored) else None,
                    "Avg team points": round(scored.mean(), 1) if len(scored) else None,
                    "Avg opponent points": round(conceded.mean(), 1) if len(conceded) else None
                })
            st.dataframe(pd.DataFrame(team_total_rows), hide_index=True, width="stretch")

            h2h = data[((data.home == home_team) & (data.away == away_team)) |
                       ((data.home == away_team) & (data.away == home_team))].sort_values("time", ascending=False)
            st.markdown("### Head-to-head")
            if h2h.empty:
                st.info("No direct meetings found in this date range.")
            else:
                recent_h2h = h2h.head(10).copy()
                recent_h2h["Winner"] = recent_h2h.apply(
                    lambda r: r.home if r.hs > r.as_ else r.away if r.as_ > r.hs else "Tie", axis=1)
                recent_h2h["Margin"] = (recent_h2h.hs-recent_h2h.as_).abs()
                recent_h2h["Total"] = recent_h2h.hs+recent_h2h.as_
                st.write(f"Meetings found: **{len(h2h)}** · Showing latest {len(recent_h2h)}")
                st.dataframe(recent_h2h[["date","home","hs","as_","away","Winner","Margin","Total"]],
                             hide_index=True, width="stretch")
                home_wins = int(((h2h.home == home_team) & (h2h.hs > h2h.as_)).sum() +
                                ((h2h.away == home_team) & (h2h.as_ > h2h.hs)).sum())
                away_wins = int(((h2h.home == away_team) & (h2h.hs > h2h.as_)).sum() +
                                ((h2h.away == away_team) & (h2h.as_ > h2h.hs)).sum())
                a,b,c = st.columns(3)
                a.metric(f"{home_team} H2H wins", home_wins)
                b.metric(f"{away_team} H2H wins", away_wins)
                c.metric("Average H2H total", round((h2h.hs+h2h.as_).mean(),1))
                st.markdown("#### Head-to-head trend summary")
                trend_rows = []
                for n in (5, 10):
                    sample = h2h.head(n)
                    if sample.empty:
                        continue
                    home_team_wins = int(((sample.home == home_team) & (sample.hs > sample.as_)).sum() +
                                         ((sample.away == home_team) & (sample.as_ > sample.hs)).sum())
                    away_team_wins = int(((sample.home == away_team) & (sample.hs > sample.as_)).sum() +
                                         ((sample.away == away_team) & (sample.as_ > sample.hs)).sum())
                    home_margins = margins_for(sample, home_team)
                    trend_rows.append({
                        "Sample": f"Latest {n} (available: {len(sample)})",
                        f"{home_team} wins": home_team_wins,
                        f"{away_team} wins": away_team_wins,
                        "Avg total": round((sample.hs+sample.as_).mean(), 1),
                        f"{home_team} avg margin": round(home_margins.mean(), 1)
                    })
                if trend_rows:
                    st.dataframe(pd.DataFrame(trend_rows), hide_index=True, width="stretch")

            st.markdown("### Recent form")
            f1, f2 = st.columns(2)
            for col, games, team in [(f1,tg_home,home_team),(f2,tg_away,away_team)]:
                with col:
                    st.markdown(f"**{team} — last 10**")
                    recent = games.tail(10).copy().sort_values("time", ascending=False)
                    if not recent.empty:
                        recent["Team points"] = recent.apply(lambda r: r.hs if r.home == team else r.as_, axis=1)
                        recent["Opponent points"] = recent.apply(lambda r: r.as_ if r.home == team else r.hs, axis=1)
                        recent["Result"] = recent.apply(lambda r: "W" if r["Team points"] > r["Opponent points"] else "L", axis=1)
                        st.dataframe(recent[["date","home","hs","as_","away","Team points","Opponent points","Result"]],
                                     hide_index=True, width="stretch")
                    else:
                        st.info("No recent games.")

            st.markdown("### Prediction summary")
            id_home_rows = data[data.home == home_team]
            id_away_rows = data[data.away == away_team]
            home_id = str(id_home_rows.iloc[-1].hid) if not id_home_rows.empty else (
                str(data[data.away == home_team].iloc[-1].aid) if (data.away == home_team).any() else None)
            away_id = str(id_away_rows.iloc[-1].aid) if not id_away_rows.empty else (
                str(data[data.home == away_team].iloc[-1].hid) if (data.home == away_team).any() else None)
            if home_id and away_id and len(data) >= 20:
                pred_home, pred_away, pred_total, pred_prob, _, _, _, _ = model(
                    data, home_id, away_id, False, target_date=today
                )
                pc1, pc2, pc3, pc4 = st.columns(4)
                pc1.metric("Projected score", f"{pred_home:.1f} - {pred_away:.1f}")
                pc2.metric("Projected winner", home_team if pred_prob >= 0.5 else away_team)
                pc3.metric(f"{home_team} win probability", f"{100*pred_prob:.1f}%")
                pc4.metric("Projected total", f"{pred_total:.1f}")
                st.caption("Exploratory projection using the selected historical dataset. It is not a pre-game walk-forward forecast and is not calibrated.")
            else:
                st.info("At least 20 completed games and valid team IDs are needed for the exploratory projection.")

            st.markdown("### Compare with Maçkolik odds")
            st.caption("Enter the prices shown on the Maçkolik match page. These are manual inputs; historical opening/closing prices are not inferred.")
            o1, ox, o2 = st.columns(3)
            odd_home = o1.number_input("Home odds", min_value=1.01, max_value=100.0, value=1.90, step=0.01, key="odd_h")
            odd_draw = ox.number_input("Draw odds (basketball: leave unused)", min_value=1.01, max_value=100.0, value=3.00, step=0.01, key="odd_x")
            odd_away = o2.number_input("Away odds", min_value=1.01, max_value=100.0, value=1.90, step=0.01, key="odd_a")
            inv_h, inv_a = 1/odd_home, 1/odd_away
            overround = inv_h+inv_a
            fair_h, fair_a = inv_h/overround, inv_a/overround
            x1,x2,x3 = st.columns(3)
            x1.metric("Market home probability", f"{100*fair_h:.1f}%")
            x2.metric("Market away probability", f"{100*fair_a:.1f}%")
            x3.metric("Two-way overround", f"{100*(overround-1):.1f}%")
            st.caption("Odds are converted to normalized implied probabilities. No model edge is claimed here because this analysis view does not yet generate a calibrated matchup probability.")
    else:
        st.info("Choose a date range and click **Load matchup data** to begin.")

st.caption("Model uses recent scoring, defense and venue splits. No injury or roster adjustments. Historical results do not guarantee future outcomes.")


st.caption("V10 is experimental. The 100-factor page is an availability catalogue; only verified scoreboard-derived signals are used. No injury, lineup or bookmaker-history data is assumed.")
