import streamlit as st
import pandas as pd
import requests
import math
from datetime import date, timedelta

st.set_page_config(page_title="Basketball Matchup Lab", layout="wide")
st.title("🏀 Basketball Matchup Lab")
LEAGUES = {
    "NBA": {"path": "nba", "groups": None, "home": 2.0, "sd": 12.0, "total": 220.5},
    "NCAA Men Division I": {"path": "mens-college-basketball", "groups": 50, "home": 2.0, "sd": 11.0, "total": 145.5},
    "NCAA Women Division I": {"path": "womens-college-basketball", "groups": 50, "home": 2.0, "sd": 11.0, "total": 135.5},
    "WNBA": {"path": "wnba", "groups": None, "home": 2.0, "sd": 11.0, "total": 160.5},
    "FIBA International": {"path": "fiba", "groups": None, "home": 1.0, "sd": 12.0, "total": 150.5},
    "Australia - NBL": {"path": "nbl", "groups": None, "home": 2.0, "sd": 11.0, "total": 170.5},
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
    "Argentina Liga Nacional, Brazil NBB, and European domestic leagues. "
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
        rows.append(dict(id=e["id"], date=e["date"][:10],
            home=h["team"]["displayName"], away=a["team"]["displayName"],
            hid=str(h["team"]["id"]), aid=str(a["team"]["id"]),
            hs=score(h), as_=score(a), final=bool(status.get("completed")),
            status=status.get("description", ""), time=e["date"],
            neutral=bool(c.get("neutralSite", False))))
    return rows

def load(start, end, league_path, league_groups=None):
    rows, errors = [], []
    d = start
    bar = st.progress(0)
    n = (end-start).days+1
    while d <= end:
        try:
            rows.extend(fetch(d.isoformat(), league_path, league_groups))
        except Exception:
            errors.append(str(d))
        bar.progress(((d-start).days+1)/n)
        d += timedelta(days=1)
    bar.empty()
    if errors:
        st.warning("Could not load: " + ", ".join(errors))
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).drop_duplicates("id").sort_values("time")

def completed(df):
    return df[df.final & df.hs.notna() & df.as_.notna()].sort_values("time")

def model(history, h, a, neutral=False):
    # All inputs must be completed games strictly before the prediction date.
    lh = float(history.hs.mean())
    la = float(history.as_.mean())
    base = (lh + la)/2
    # Neutralize the historical home/away scoring gap before adding
    # the configurable home margin once.
    venue = (lh-la)/2
    def stats(team, home):
        sub = history[(history.hid == team) | (history.aid == team)].tail(20)
        games = []
        for g in sub.itertuples(index=False):
            at_home = g.hid == team
            scored, allowed = (g.hs, g.as_) if at_home else (g.as_, g.hs)
            v = 0 if g.neutral else (venue if at_home else -venue)
            games.append((at_home, scored-v, allowed+v))
        # Blend recent form and venue-specific form, shrinking to league mean.
        def estimate(subset):
            weight = 5.0
            return ((sum(x[1] for x in subset)+weight*base)/(len(subset)+weight),
                    (sum(x[2] for x in subset)+weight*base)/(len(subset)+weight))
        values = []
        for n, weight in [(5, .25), (10, .35), (20, .40)]:
            recent = games[-n:]
            all_off, all_def = estimate(recent)
            venue_games = [x for x in recent if x[0] == home]
            vo, vd = estimate(venue_games)
            values.append((weight, .7*all_off+.3*vo, .7*all_def+.3*vd))
        return sum(w*o for w,o,d in values), sum(w*d for w,o,d in values), len(games)
    ho, hd, hn = stats(h, True)
    ao, ad, an = stats(a, False)
    advantage = 0 if neutral else home_factor/2
    hp = max(0, (ho+ad)/2 + advantage)
    ap = max(0, (ao+hd)/2 - advantage)
    hp, ap = round(hp, 1), round(ap, 1)
    margin = hp-ap
    p = .5*(1+math.erf(margin/(spread_sd*math.sqrt(2))))
    return hp, ap, round(hp+ap, 1), p, hn, an

today = date.today()
st.caption("ESPN public scoreboard • UTC dates • Experimental model, not guaranteed outcomes. Some international competitions may have sparse coverage.")
mode = st.radio("Workspace", ["Daily scan", "Backtest", "Data explorer"], horizontal=True)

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
                    hp, ap, total, p, hn, an = model(hist, g.hid, g.aid, g.neutral)
                    rows.append({"Home": g.home, "Away": g.away,
                        "Home win %": round(100*p, 1), "Away win %": round(100*(1-p), 1),
                        "Projected home": hp, "Projected away": ap, "Projected total": total,
                        "Margin": round(hp-ap, 1), "Home history": hn, "Away history": an,
                        "Status": g.status, "Total line": config["total"]})
                st.session_state["scan"] = (key, rows)
    saved = st.session_state.get("scan")
    if saved and saved[0] == key:
        if not saved[1]:
            st.info("No upcoming games returned.")
        else:
            df = pd.DataFrame(saved[1])
            st.subheader("Individual total lines")
            st.caption("Replace the default lines with the actual line for each game.")
            edited = st.data_editor(df, disabled=[c for c in df.columns if c != "Total line"],
                hide_index=True, use_container_width=True, key="lines_"+str(key),
                column_config={"Total line": st.column_config.NumberColumn(min_value=0, max_value=400, step=0.5, required=True)})
            df = edited.copy()
            df["Difference"] = (df["Projected total"]-df["Total line"]).round(1)
            df["Total lean"] = df["Difference"].apply(lambda x: "OVER" if x>0 else "UNDER" if x<0 else "NO LEAN")
            st.subheader("Matchup predictions")
            st.dataframe(df, hide_index=True, use_container_width=True)
            st.download_button("Download predictions", df.to_csv(index=False), "predictions.csv", "text/csv")
            i = st.selectbox("Individual matchup", range(len(df)), format_func=lambda i: f"{df.iloc[i]['Home']} vs {df.iloc[i]['Away']}")
            g = df.iloc[i]
            c1,c2,c3 = st.columns(3)
            c1.metric("Home points", g["Projected home"])
            c2.metric("Away points", g["Projected away"])
            c3.metric("Total points", g["Projected total"])
            st.write(f"Home win: {g['Home win %']}% | Away win: {g['Away win %']}%")
            st.write(f"Total lean: {g['Total lean']} ({g['Difference']:+.1f} points)")
            st.caption("Win probabilities are approximate and uncalibrated. A total lean is not a probability.")

elif mode == "Backtest":
    end = st.date_input("End date", today-timedelta(days=1))
    start = st.date_input("Start date", end-timedelta(days=14))
    warm = st.slider("Warm-up history (days)", 30, 365, 90, 30)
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
        for g in data.itertuples(index=False):
            if g.date < start.isoformat() or g.hs == g.as_:
                continue
            hist = data[data.date < g.date]
            if len(hist) < 20:
                continue
            hp, ap, total, p, hn, an = model(hist, g.hid, g.aid, g.neutral)
            y = int(g.hs > g.as_)
            results.append(dict(date=g.date, home=g.home, away=g.away,
                p_home=p, home_won=y, correct=int((p>=.5)==bool(y)), brier=(p-y)**2,
                projected_home=hp, projected_away=ap, projected_total=total,
                actual_home=g.hs, actual_away=g.as_, actual_total=g.hs+g.as_,
                home_error=hp-g.hs, away_error=ap-g.as_, total_error=total-g.hs-g.as_,
                absolute_error=abs(total-g.hs-g.as_), home_history=hn, away_history=an))
        if not results:
            st.warning("Insufficient completed games.")
        else:
            df = pd.DataFrame(results)
            a,b,c,d = st.columns(4)
            a.metric("Games", len(df))
            b.metric("Win accuracy", f"{df.correct.mean():.1%}")
            c.metric("Brier score", f"{df.brier.mean():.3f}")
            d.metric("Total MAE", f"{df.absolute_error.mean():.2f}")
            st.write("Home points MAE:", round(df.home_error.abs().mean(), 2))
            st.write("Away points MAE:", round(df.away_error.abs().mean(), 2))
            st.write("Home scoring bias:", round(df.home_error.mean(), 2))
            st.write("Away scoring bias:", round(df.away_error.mean(), 2))
            st.write("Predicted home favorites:", f"{(df.p_home>=.5).mean():.1%}")
            st.write("Actual home wins:", f"{df.home_won.mean():.1%}")
            st.caption("Lower Brier score and MAE are better. Positive scoring bias means overprediction.")
            st.dataframe(df, use_container_width=True)
            st.download_button("Export backtest", df.to_csv(index=False), "backtest.csv", "text/csv")

else:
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
        st.dataframe(df, use_container_width=True)
        st.download_button("Export CSV", df.to_csv(index=False), "games.csv", "text/csv")
        teams = sorted(set(df.home) | set(df.away))
        t1 = st.selectbox("Team 1", teams)
        t2 = st.selectbox("Team 2", teams, index=min(1,len(teams)-1))
        hh = df[df.final & (((df.home==t1)&(df.away==t2)) | ((df.home==t2)&(df.away==t1)))]
        st.write(f"{len(hh)} completed meetings in selected range")
        st.dataframe(hh, use_container_width=True)
st.caption("Model uses recent scoring, defense and venue splits. No injury or roster adjustments. Historical results do not guarantee future outcomes.")
