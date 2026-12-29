import streamlit as st
import pandas as pd
import requests, math
from datetime import date, timedelta
from collections import defaultdict

st.set_page_config(page_title='Basketball Matchup Lab', layout='wide')
st.title('Basketball Matchup Lab')
league=st.sidebar.selectbox('League',['NBA','NCAA Men Division I'])
path='nba' if league=='NBA' else 'mens-college-basketball'
base=f'https://site.api.espn.com/apis/site/v2/sports/basketball/{path}/scoreboard'
@st.cache_data(ttl=900,show_spinner=False)
def fetch(day):
    params={'dates':day.replace('-',''),'limit':500,'groups':50} if path!='nba' else {'dates':day.replace('-',''),'limit':100}
    r=requests.get(base,params=params,timeout=20); r.raise_for_status()
    rows=[]
    for e in r.json().get('events',[]):
        c=e['competitions'][0]; status=c.get('status',{}).get('type',{})
        teams={x['homeAway']:x for x in c['competitors']}
        if not {'home','away'} <= teams.keys(): continue
        h,a=teams['home'],teams['away']
        if path!='nba' and any(x.get('team',{}).get('id') is None for x in (h,a)): continue
        def score(x):
            try: return float(x.get('score'))
            except (TypeError,ValueError): return None
        rows.append(dict(id=e['id'],date=e['date'][:10],home=h['team']['displayName'],away=a['team']['displayName'],hid=h['team']['id'],aid=a['team']['id'],hs=score(h),as_=score(a),final=bool(status.get('completed')),status=status.get('description',''),time=e['date']))
    return rows

def load(start,end):
    rows=[]; errors=[]; d=start
    bar=st.progress(0); n=(end-start).days+1
    while d<=end:
        try: rows.extend(fetch(d.isoformat()))
        except Exception as e: errors.append(str(d)+': '+str(e))
        bar.progress(((d-start).days+1)/n); d+=timedelta(days=1)
    bar.empty()
    if errors: st.warning('Some dates could not be loaded: '+', '.join(x.split(':')[0] for x in errors))
    return pd.DataFrame(rows).drop_duplicates('id') if rows else pd.DataFrame()

def predict(history,h,a):
    # Shrunk historical home/away win rates and head-to-head; all inputs precede game.
    def rate(t,home):
        sub=history[(history.hid==t)|(history.aid==t)].tail(20)
        if home: wins=((sub.hid==t)&(sub.hs>sub.as_))|((sub.aid==t)&(sub.as_>sub.hs))
        else: wins=((sub.hid==t)&(sub.hs>sub.as_))|((sub.aid==t)&(sub.as_>sub.hs))
        return (wins.sum()+3)/(len(sub)+6)
    hr,ar=rate(h,True),rate(a,False)
    p=(hr+(1-ar))/2
    hh=history[((history.hid==h)&(history.aid==a))|((history.hid==a)&(history.aid==h))]
    wins=(((hh.hid==h)&(hh.hs>hh.as_))|((hh.aid==h)&(hh.as_>hh.hs))).sum()
    p=(p*12+wins)/(12+len(hh))
    return float(p),len(hh),int(wins)

today=date.today()
st.caption('Source: ESPN public scoreboard. Availability and historical coverage vary. Dates are UTC; probabilities are experimental, not betting advice.')
mode=st.radio('Workspace',['Daily scan','Backtest','Data explorer'],horizontal=True)
if mode=='Daily scan':
    target=st.date_input('Game date',today)
    look=st.slider('History lookback (days)',30,730,180,30)
    if st.button('Scan games',type='primary'):
        with st.spinner('Loading schedule and history…'):
            hist=load(target-timedelta(days=look),target-timedelta(days=1)); games=load(target,target)
        if hist.empty or games.empty: st.warning('No games or history returned for these dates.'); st.stop()
        hist=hist[hist.final & hist.hs.notna() & hist.as_.notna()].sort_values('time')
        out=[]
        for _,g in games.iterrows():
            if g.final: continue
            p,n,w=predict(hist,g.hid,g.aid)
            out.append({'Home':g.home,'Away':g.away,'Home win %':round(100*p,1),'Away win %':round(100*(1-p),1),'H2H games':n,'Home team H2H wins':w,'Edge from 50%':round(abs(p-.5)*100,1),'Status':g.status})
        if out:
            df=pd.DataFrame(out).sort_values('Edge from 50%',ascending=False); st.dataframe(df,use_container_width=True); st.download_button('Download predictions',df.to_csv(index=False),'predictions.csv','text/csv')
        else: st.info('No upcoming games returned for this date.')
elif mode=='Backtest':
    end=st.date_input('End date',today-timedelta(days=1)); start=st.date_input('Start date',end-timedelta(days=14))
    warm=st.slider('Warm-up history (days)',30,365,90,30)
    st.caption('Walk-forward test: only games on earlier dates are used. Same-day results are excluded.')
    if st.button('Run backtest',type='primary'):
        if start>end or (end-start).days>90: st.error('Choose a valid test range of at most 91 days.'); st.stop()
        data=load(start-timedelta(days=warm),end)
        if data.empty: st.warning('No data.'); st.stop()
        data=data[data.final & data.hs.notna() & data.as_.notna()].sort_values('time'); results=[]
        for _,g in data.iterrows():
            if g.date<start.isoformat(): continue
            hist=data[data.date<g.date]
            if len(hist)<20: continue
            p,n,w=predict(hist,g.hid,g.aid); y=int(g.hs>g.as_)
            results.append({'date':g.date,'home':g.home,'away':g.away,'p_home':p,'home_won':y,'correct':int((p>=.5)==bool(y)),'brier':(p-y)**2})
        if results:
            df=pd.DataFrame(results); a,b,c=st.columns(3); a.metric('Games',len(df)); b.metric('Accuracy',f'{df.correct.mean():.1%}'); c.metric('Brier score',f'{df.brier.mean():.3f}'); st.dataframe(df); st.download_button('Export backtest',df.to_csv(index=False),'backtest.csv','text/csv')
        else: st.warning('Insufficient completed games.')
else:
    end=st.date_input('End date',today-timedelta(days=1)); start=st.date_input('Start date',end-timedelta(days=7))
    if st.button('Load results'):
        if start>end or (end-start).days>90: st.error('Choose a valid range of at most 91 days.'); st.stop()
        df=load(start,end)
        if df.empty: st.info('No results.'); st.stop()
        st.dataframe(df); st.download_button('Export CSV',df.to_csv(index=False),'games.csv','text/csv')
        teams=sorted(set(df.home)|set(df.away)); t1=st.selectbox('Team 1',teams); t2=st.selectbox('Team 2',teams,index=min(1,len(teams)-1))
        hh=df[df.final & (((df.home==t1)&(df.away==t2))|((df.home==t2)&(df.away==t1)))]
        st.write(f'{len(hh)} completed meetings in selected range'); st.dataframe(hh)
st.caption('Model: simple shrunk recent win rates and head-to-head counts; no injuries, odds, or spread model. Historical records do not guarantee future outcomes.')
