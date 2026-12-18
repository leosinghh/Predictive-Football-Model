"""Football Forecast Lab: deterministic as-of forecasts from a research snapshot."""
import base64
import gzip
import json
import math
from pathlib import Path
import pandas as pd
import streamlit as st
from backtest import distribution

ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title="Football Forecast Lab", page_icon="⚽", layout="wide")

@st.cache_data
def load_snapshot(path, modified):
    return json.loads(gzip.decompress(base64.b64decode(Path(path).read_text())))

st.title("Football Forecast Lab")
path=ROOT/"data"/"forecast_snapshot.json.gz.b64"
try:
    snapshot=load_snapshot(str(path),path.stat().st_mtime)
except Exception as exc:
    st.error(f"Forecast snapshot unavailable: {exc}")
    st.stop()
leagues=snapshot["leagues"]
st.caption(f"Forecast snapshot · {snapshot['as_of']} · historical data only")
a,b,c=st.columns(3)
a.metric("Historical matches",f"{snapshot['matches']:,}")
b.metric("Leagues covered",f"{len(leagues)} / 20")
c.metric("V0.3 features",snapshot["feature_count"])
st.info("Experimental pre-match analysis. The market benchmark outperformed V0.3 in historical testing. Not a live match or odds feed.")

forecast,research,coverage=st.tabs(["Match forecast","Historical research","Dataset coverage"])
with forecast:
    default=sorted(leagues).index("Premier League") if "Premier League" in leagues else 0
    league=st.selectbox("Competition",sorted(leagues),index=default)
    entry=leagues[league]; clubs=entry["clubs"]
    left,right=st.columns(2)
    home=left.selectbox("Home team",clubs,index=clubs.index("Chelsea") if "Chelsea" in clubs else 0,key="home_"+league)
    away_choices=[x for x in clubs if x!=home]
    away=right.selectbox("Away team",away_choices,index=away_choices.index("Arsenal") if "Arsenal" in away_choices else 0,key="away_"+league)
    ph,pd_,pa,lh,la=entry["predictions"][f"{clubs.index(home)}:{clubs.index(away)}"]
    st.caption(f"Latest recorded {league} match: {entry['last']}. Select a hypothetical matchup; the app does not confirm fixtures.")
    st.subheader(f"{home}  vs  {away}")
    st.markdown("**Match outcome · calibrated V0.3**")
    h,d,a=st.columns(3)
    h.metric(home,f"{ph:.1%}")
    d.metric("Draw",f"{pd_:.1%}")
    a.metric(away,f"{pa:.1%}")
    st.bar_chart(pd.DataFrame({"Outcome":[home,"Draw",away],"Probability":[ph,pd_,pa]}).set_index("Outcome"))
    st.divider()
    st.subheader("Score and goal forecasts")
    st.caption("V0.2 Poisson baseline, separately estimated; not forced to agree with V0.3 outcome probabilities.")
    goals=distribution(lh,la)
    h,a=st.columns(2)
    h.metric(f"{home} expected goals",f"{lh:.2f}")
    a.metric(f"{away} expected goals",f"{la:.2f}")
    market=pd.DataFrame({"Outcome":["Over 2.5 goals","Under 2.5 goals","Both teams score"],"Probability":[goals["O25"],goals["U25"],goals["BTTS"]]})
    scores=[(i,j,math.exp(-lh-la)*lh**i*la**j/math.factorial(i)/math.factorial(j)) for i in range(21) for j in range(21)]
    top=sorted(scores,key=lambda x:x[2],reverse=True)[:8]
    l,r=st.columns(2)
    with l:
        st.dataframe(market.style.format({"Probability":"{:.1%}"}),hide_index=True,use_container_width=True)
    with r:
        st.dataframe(pd.DataFrame([{"Score":f"{i}–{j}","Probability":p} for i,j,p in top]).style.format({"Probability":"{:.1%}"}),hide_index=True,use_container_width=True)
with research:
    st.subheader("V0.3 historical evaluation")
    metrics=ROOT/"reports/v03/metrics.csv"
    if metrics.exists():
        frame=pd.read_csv(metrics)
        st.dataframe(frame.style.format({"log_loss":"{:.4f}","brier":"{:.4f}","accuracy":"{:.2%}"}),hide_index=True,use_container_width=True)
    st.caption("Training before 2023; calibration 2023–2024; historical evaluation 2025 onward. The evaluation period has already been examined.")
    st.write("V0.3 uses lagged rolling team statistics. Score forecasts use the simpler V0.2 model. Neither is validated as profitable.")
with coverage:
    cov=pd.DataFrame([{"League":k,"Matches":v["matches"],"First match":v["first"],"Latest match":v["last"],"Selectable clubs":len(v["clubs"])} for k,v in leagues.items()])
    st.dataframe(cov,hide_index=True,use_container_width=True)
    if "Saudi Pro League" not in leagues: st.warning("Saudi Pro League is not included: historical ingestion needs repair.")
    st.caption("Some league archives contain only results; advanced statistics vary in coverage.")
