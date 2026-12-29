
import streamlit as st
import pandas as pd
import requests
from datetime import date, timedelta

st.set_page_config(
    page_title="Basketball Matchup Lab",
    layout="wide"
)

st.title("🏀 Basketball Matchup Lab")

league = st.sidebar.selectbox(
    "League",
    ["NBA", "NCAA Men Division I"]
)

path = "nba" if league == "NBA" else "mens-college-basketball"

base = (
    f"https://site.api.espn.com/apis/site/v2/"
    f"sports/basketball/{path}/scoreboard"
)


@st.cache_data(ttl=900, show_spinner=False)
def fetch(day, league_path):
    url = (
        f"https://site.api.espn.com/apis/site/v2/"
        f"sports/basketball/{league_path}/scoreboard"
    )

    params = {
        "dates": day.replace("-", ""),
        "limit": 500 if league_path != "nba" else 100
    }

    if league_path != "nba":
        params["groups"] = 50

    r = requests.get(url, params=params, timeout=20)
    r.raise_for_status()

    rows = []

    for e in r.json().get("events", []):
        c = e["competitions"][0]
        status = c.get("status", {}).get("type", {})

        teams = {
            x["homeAway"]: x
            for x in c["competitors"]
        }

        if not {"home", "away"} <= teams.keys():
            continue

        h, a = teams["home"], teams["away"]

        if any(
            x.get("team", {}).get("id") is None
            for x in (h, a)
        ):
            continue

        def score(x):
            try:
                return float(x.get("score"))
            except (TypeError, ValueError):
                return None

        rows.append(dict(
            id=e["id"],
            date=e["date"][:10],
            home=h["team"]["displayName"],
            away=a["team"]["displayName"],
            hid=h["team"]["id"],
            aid=a["team"]["id"],
            hs=score(h),
            as_=score(a),
            final=bool(status.get("completed")),
            status=status.get("description", ""),
            time=e["date"]
        ))

    return rows


def load(start, end):
    rows = []
    errors = []
    d = start
    bar = st.progress(0)
    n = (end - start).days + 1

    while d <= end:
        try:
            rows.extend(fetch(d.isoformat(), path))
        except Exception:
            errors.append(str(d))

        bar.progress(((d - start).days + 1) / n)
        d += timedelta(days=1)

    bar.empty()

    if errors:
        st.warning(
            "Some dates could not be loaded: "
            + ", ".join(errors)
        )

    if rows:
        return pd.DataFrame(rows).drop_duplicates("id")

    return pd.DataFrame()


def predict(history, h, a):
    # Recent win-rate model with historical shrinkage.

    def rate(t):
        sub = history[
            (history.hid == t) |
            (history.aid == t)
        ].tail(20)

        wins = (
            ((sub.hid == t) & (sub.hs > sub.as_)) |
            ((sub.aid == t) & (sub.as_ > sub.hs))
        )

        return (wins.sum() + 3) / (len(sub) + 6)

    hr = rate(h)
    ar = rate(a)

    p = (hr + (1 - ar)) / 2

    hh = history[
        ((history.hid == h) & (history.aid == a)) |
        ((history.hid == a) & (history.aid == h))
    ]

    wins = (
        ((hh.hid == h) & (hh.hs > hh.as_)) |
        ((hh.aid == h) & (hh.as_ > hh.hs))
    ).sum()

    p = (p * 12 + wins) / (12 + len(hh))

    return float(p), len(hh), int(wins)


# NEW: PROJECTED POINTS MODEL

def predict_points(history, h, a):
    if history.empty:
        return None, None, None

    # League-wide scoring averages.
    league_home = float(history.hs.mean())
    league_away = float(history.as_.mean())

    # Average scoring and defensive performance.
    def team_stats(team):
        sub = history[
            (history.hid == team) |
            (history.aid == team)
        ].tail(20)

        scored = []
        allowed = []

        for _, game in sub.iterrows():
            if game.hid == team:
                scored.append(game.hs)
                allowed.append(game.as_)
            else:
                scored.append(game.as_)
                allowed.append(game.hs)

        # Shrink small samples toward league average.
        baseline = (league_home + league_away) / 2
        weight = 5

        offense = (
            sum(scored) + weight * baseline
        ) / (len(scored) + weight)

        defense = (
            sum(allowed) + weight * baseline
        ) / (len(allowed) + weight)

        return offense, defense

    h_off, h_def = team_stats(h)
    a_off, a_def = team_stats(a)

    home_points = (
        (h_off + a_def) / 2
        + (league_home - league_away) / 2
    )

    away_points = (
        (a_off + h_def) / 2
        - (league_home - league_away) / 2
    )

    home_points = round(max(0, home_points), 1)
    away_points = round(max(0, away_points), 1)

    total = round(home_points + away_points, 1)

    return home_points, away_points, total


def total_lean(projected, line):
    difference = round(projected - line, 1)

    if difference > 0:
        lean = "OVER"
    elif difference < 0:
        lean = "UNDER"
    else:
        lean = "NO LEAN"

    return difference, lean


today = date.today()

st.caption(
    "Source: ESPN public scoreboard. "
    "Dates are UTC. Predictions are experimental "
    "and are not guaranteed outcomes."
)

mode = st.radio(
    "Workspace",
    ["Daily scan", "Backtest", "Data explorer"],
    horizontal=True
)


# DAILY SCAN

if mode == "Daily scan":

    target = st.date_input("Game date", today)

    look = st.slider(
        "History lookback (days)",
        30, 730, 180, 30
    )

    line = st.number_input(
        "Total points line (Over/Under)",
        min_value=0.0,
        max_value=400.0,
        value=220.5 if league == "NBA" else 145.5,
        step=0.5
    )

    st.caption(
        "Enter the total points line you want "
        "to compare against the projection."
    )

    if st.button("Scan games", type="primary"):

        st.session_state.pop("scan_results", None)

        with st.spinner("Loading schedule and history..."):
            hist = load(
                target - timedelta(days=look),
                target - timedelta(days=1)
            )
            games = load(target, target)

        if hist.empty or games.empty:
            st.warning("No games or history returned.")
            st.stop()

        hist = hist[
            hist.final &
            hist.hs.notna() &
            hist.as_.notna()
        ].sort_values("time")

        if hist.empty:
            st.warning("No completed historical games.")
            st.stop()

        out = []

        for _, g in games.iterrows():

            if g.final:
                continue

            p, n, w = predict(hist, g.hid, g.aid)

            hp, ap, total = predict_points(
                hist, g.hid, g.aid
            )

            out.append({
                "Home": g.home,
                "Away": g.away,
                "Home win %": round(100 * p, 1),
                "Away win %": round(100 * (1 - p), 1),
                "Projected home": hp,
                "Projected away": ap,
                "Projected total": total,
                "H2H games": n,
                "Home team H2H wins": w,
                "Edge from 50%": round(abs(p - .5) * 100, 1),
                "Status": g.status
            })

        st.session_state["scan_results"] = out
        st.session_state["scan_key"] = (league, str(target), look)

    key = (league, str(target), look)

    if st.session_state.get("scan_key") == key:

        out = st.session_state.get("scan_results", [])

        if not out:
            st.info("No upcoming games returned.")

        else:
            df = pd.DataFrame(out)

            differences = df["Projected total"].apply(
                lambda x: total_lean(x, line)
            )

            df["Total line"] = line
            df["Difference"] = differences.apply(
                lambda x: x[0]
            )
            df["Total lean"] = differences.apply(
                lambda x: x[1]
            )

            df = df.sort_values(
                "Edge from 50%",
                ascending=False
            )

            st.subheader("Matchup predictions")

            st.dataframe(
                df,
                use_container_width=True,
                hide_index=True
            )

            st.download_button(
                "Download predictions",
                df.to_csv(index=False),
                "predictions.csv",
                "text/csv"
            )

            st.subheader("Individual matchup")

            matchups = [
                f"{r['Home']} vs {r['Away']}"
                for _, r in df.iterrows()
            ]

            selected = st.selectbox(
                "Select matchup",
                range(len(matchups)),
                format_func=lambda i: matchups[i]
            )

            g = df.iloc[selected]

            st.markdown(
                f"### {g['Home']} vs {g['Away']}"
            )

            c1, c2, c3 = st.columns(3)

            c1.metric(
                "Home projected points",
                g["Projected home"]
            )

            c2.metric(
                "Away projected points",
                g["Projected away"]
            )

            c3.metric(
                "Projected total",
                g["Projected total"]
            )

            c4, c5, c6 = st.columns(3)

            c4.metric("Total line", line)

            c5.metric(
                "Difference",
                f"{g['Difference']:+.1f}"
            )

            c6.metric("Model lean", g["Total lean"])

            st.write(
                f"Home win probability: "
                f"{g['Home win %']}%"
            )

            st.write(
                f"Away win probability: "
                f"{g['Away win %']}%"
            )

            st.caption(
                "The total lean compares the projected "
                "score with the entered line. It does not "
                "represent a calibrated probability."
            )


# BACKTEST

elif mode == "Backtest":

    end = st.date_input(
        "End date",
        today - timedelta(days=1)
    )

    start = st.date_input(
        "Start date",
        end - timedelta(days=14)
    )

    warm = st.slider(
        "Warm-up history (days)",
        30, 365, 90, 30
    )

    st.caption(
        "Walk-forward test: only games on earlier "
        "dates are used. Same-day results are excluded."
    )

    if st.button("Run backtest", type="primary"):

        if start > end or (end - start).days > 90:
            st.error("Choose a valid range of at most 91 days.")
            st.stop()

        data = load(
            start - timedelta(days=warm),
            end
        )

        if data.empty:
            st.warning("No data.")
            st.stop()

        data = data[
            data.final &
            data.hs.notna() &
            data.as_.notna()
        ].sort_values("time")

        results = []

        for _, g in data.iterrows():

            if g.date < start.isoformat():
                continue

            hist = data[data.date < g.date]

            if len(hist) < 20:
                continue

            p, n, w = predict(hist, g.hid, g.aid)

            hp, ap, total = predict_points(
                hist, g.hid, g.aid
            )

            y = int(g.hs > g.as_)
            actual_total = g.hs + g.as_

            results.append({
                "date": g.date,
                "home": g.home,
                "away": g.away,
                "p_home": p,
                "home_won": y,
                "correct": int((p >= .5) == bool(y)),
                "brier": (p - y) ** 2,
                "projected_home": hp,
                "projected_away": ap,
                "projected_total": total,
                "actual_total": actual_total,
                "total_error": round(
                    total - actual_total, 1
                ),
                "absolute_error": round(
                    abs(total - actual_total), 1
                )
            })

        if results:

            df = pd.DataFrame(results)

            a, b, c, d = st.columns(4)

            a.metric("Games", len(df))
            b.metric("Win accuracy", f"{df.correct.mean():.1%}")
            c.metric("Brier score", f"{df.brier.mean():.3f}")
            d.metric(
                "Total points MAE",
                f"{df.absolute_error.mean():.2f}"
            )

            st.caption(
                "MAE is the average absolute error in "
                "projected total points. Lower is better."
            )

            st.dataframe(df, use_container_width=True)

            st.download_button(
                "Export backtest",
                df.to_csv(index=False),
                "backtest.csv",
                "text/csv"
            )

        else:
            st.warning("Insufficient completed games.")


# DATA EXPLORER

else:

    end = st.date_input(
        "End date",
        today - timedelta(days=1)
    )

    start = st.date_input(
        "Start date",
        end - timedelta(days=7)
    )

    if st.button("Load results"):

        if start > end or (end - start).days > 90:
            st.error("Choose a valid range of at most 91 days.")
            st.stop()

        df = load(start, end)

        if df.empty:
            st.info("No results.")
            st.stop()

        df["total_points"] = df["hs"] + df["as_"]

        st.dataframe(df, use_container_width=True)

        st.download_button(
            "Export CSV",
            df.to_csv(index=False),
            "games.csv",
            "text/csv"
        )

        teams = sorted(set(df.home) | set(df.away))

        t1 = st.selectbox("Team 1", teams)

        t2 = st.selectbox(
            "Team 2",
            teams,
            index=min(1, len(teams) - 1)
        )

        hh = df[
            df.final &
            (
                ((df.home == t1) & (df.away == t2)) |
                ((df.home == t2) & (df.away == t1))
            )
        ]

        st.write(
            f"{len(hh)} completed meetings "
            "in selected range"
        )

        st.dataframe(hh, use_container_width=True)


st.caption(
    "Basketball Matchup Lab. "
    "Model: recent scoring, defensive averages, "
    "shrunk win rates and head-to-head counts. "
    "No injuries, pace adjustments or live odds. "
    "Historical records do not guarantee future outcomes."
)
