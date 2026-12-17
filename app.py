"""Interactive football forecasting research dashboard. No live feed."""
from pathlib import Path
import datetime as dt
import subprocess,sys
import numpy as np
import pandas as pd
import streamlit as st
from backtest import predict_rows, distribution

st.set_page_config(page_title="Football Forecast Lab",page_icon="⚽",layout="wide")
st.title("Football Forecast Lab")
st.caption("Research dashboard • historical data • experimental forecasts")
st.warning("Not a live data feed. Forecasts are unvalidated for real-money use. No guaranteed returns.")
root=Path(__file__).resolve().parent
data_path=root/"output/matches.csv"
@st.cache_data
def load_csv(path,stamp):
    return pd.read_csv(path,low_memory=False,parse_dates=["date"])
uploaded=st.sidebar.file_uploader("Upload matches.csv from research archive",type="csv")
if uploaded:
    d=pd.read_csv(uploaded,low_memory=False,parse_dates=["date"])
elif data_path.exists():
    d=load_csv(str(data_path),data_path.stat().st_mtime)
else:
    d=None
st.sidebar.markdown("[Download historical research archive](https://github.com/leosinghh/Predictive-Football-Model/actions/runs/50179906116)")
if st.sidebar.button("Fetch free historical data",disabled=d is not None):
    with st.spinner("Collecting historical data from public sources..."):
        result=subprocess.run([sys.executable,str(root/"collect.py"),"--refresh"],cwd=root,capture_output=True,text=True,timeout=900)
    if result.returncode==0:
        st.rerun()
    else:
        st.error("Data collection failed. Upload matches.csv instead.")
tabs=st.tabs(["Match forecast","Historical research","Dataset coverage"])
with tabs[1]:
    st.subheader("V0.3 historical evaluation")
    path=root/"reports/v03/metrics.csv"
    if path.exists(): st.dataframe(pd.read_csv(path),hide_index=True,use_container_width=True)
    st.caption("Historical evaluation period previously inspected; not a fresh holdout. The market benchmark outperformed the model.")
    path=root/"output/v03/predictions.csv"
    upload=st.file_uploader("Optional: upload V0.3 predictions.csv",type="csv",key="pred")
    if upload or path.exists():
        pred=pd.read_csv(upload if upload else path)
        league=st.selectbox("Historical league",sorted(pred.league.unique()),key="hist")
        st.dataframe(pred[pred.league==league].tail(100),hide_index=True,use_container_width=True)
    else: st.info("Run train.py to generate match-level V0.3 predictions.")
if d is None:
    with tabs[0]: st.info("Fetch historical data or upload matches.csv to enable forecasts.")
    st.stop()
required={"league","date","home","away","home_goals","away_goals"}
if not required.issubset(d.columns):
    st.error("Invalid input: required match columns missing.");st.stop()
d=d.dropna(subset=list(required)).copy()
d=d.drop_duplicates(["league","date","home","away"])
with tabs[2]:
    st.metric("Completed historical matches",f"{len(d):,}")
    st.metric("Leagues with data",d.league.nunique())
    cov=d.groupby("league").agg(matches=("date","size"),first=("date","min"),last=("date","max"))
    st.dataframe(cov,use_container_width=True)
    st.bar_chart(cov["matches"])
with tabs[0]:
    st.subheader("Pre-match forecast")
    st.caption("Uses the V0.2 statistical score model, not the V0.3 classifier. No injuries, live scores or confirmed lineups.")
    league=st.selectbox("League",sorted(d.league.unique()))
    ld=d[d.league==league].copy()
    latest=ld.date.max().date()
    st.write(f"Last recorded match: {latest}")
    recent=ld[ld.date>=ld.date.max()-pd.Timedelta(days=550)]
    clubs=sorted(set(recent.home)|set(recent.away))
    if len(clubs)<2: st.error("Insufficient teams.");st.stop()
    c1,c2=st.columns(2)
    home=c1.selectbox("Home team",clubs)
    away=c2.selectbox("Away team",[c for c in clubs if c!=home])
    day=st.date_input("Forecast date",value=max(dt.date.today(),latest+dt.timedelta(days=1)),min_value=latest+dt.timedelta(days=1))
    if st.button("Generate forecast",type="primary"):
        base=ld[["league","date","home","away","home_goals","away_goals"]]
        row=pd.DataFrame([{"league":league,"date":pd.Timestamp(day),"home":home,"away":away,"home_goals":0,"away_goals":0}])
        p=predict_rows(pd.concat([base,row],ignore_index=True)).iloc[-1]
        st.caption(f"Forecast as of {latest}; assumes no additional matches or team changes.")
        cols=st.columns(3)
        for col,k,label in zip(cols,["H","D","A"],[home,"Draw",away]):
            prob=p["p_"+k];col.metric(label,f"{prob:.1%}")
        st.subheader("Goal probabilities")
        st.dataframe(pd.DataFrame({"Outcome":["Over 2.5","Under 2.5","Both teams score"],"Probability":[p.p_O25,p.p_U25,p.p_BTTS]}).style.format({"Probability":"{:.1%}"}),hide_index=True)
        st.write(f"Expected goals: {home} {p.lambda_home:.2f} – {p.lambda_away:.2f} {away}")
        import math
        scores=[(i,j,math.exp(-p.lambda_home-p.lambda_away)*p.lambda_home**i*p.lambda_away**j/math.factorial(i)/math.factorial(j)) for i in range(11) for j in range(11)]
        top=sorted(scores,key=lambda x:x[2],reverse=True)[:8]
        st.subheader("Most probable scorelines")
        st.dataframe(pd.DataFrame([{"Score":f"{i}–{j}","Probability":v} for i,j,v in top]).style.format({"Probability":"{:.1%}"}),hide_index=True)
