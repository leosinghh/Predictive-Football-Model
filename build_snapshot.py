"""Build offline-ready app snapshot from audited archive; no raw match records exported."""
import argparse, json, zipfile
from collections import defaultdict
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits
from backtest import distribution

PAIRS=[('home_goals','away_goals','goals'),('HS','AS','shots'),('HST','AST','target'),('HC','AC','corners'),('HY','AY','yellow'),('HR','AR','red'),('HxG','AxG','xg'),('HTHG','HTAG','halfgoals')]

def long_table(d):
    rows=[]
    for home in [True,False]:
        x=d[['id','date','league']].copy()
        x['team']=d['home' if home else 'away']
        x['venue']=int(home)
        for h,b,k in PAIRS:
            x[k]=pd.to_numeric(d[h if home else b],errors='coerce')
            x[k+'_against']=pd.to_numeric(d[b if home else h],errors='coerce')
        rows.append(x)
    return pd.concat(rows).sort_values(['league','team','date','id'])

def build(d,as_of):
    d=d.sort_values('date').reset_index(drop=True)
    d=d[d.date<as_of].copy()
    d['id']=d.index
    t=long_table(d); keys=['league','team']
    stats=[c for c in t if c not in ['id','date','league','team','venue']]
    daily=t.groupby(keys+['date'],as_index=False)[stats].mean()
    g=daily.groupby(keys,sort=False)
    daily['rest']=g.date.diff().dt.days.clip(0,60); daily['history']=g.cumcount()
    cols=['rest','history']
    for c in stats:
        for w in [5,20]:
            name=f'{c}_{w}'
            daily[name]=g[c].transform(lambda s:s.shift().rolling(w,min_periods=2).mean())
            cols.append(name)
    t=t.merge(daily[keys+['date']+cols],on=keys+['date'],validate='many_to_one')
    X=pd.concat([t[t.venue==v].set_index('id')[cols].add_prefix(prefix).reindex(d.id) for v,prefix in [(1,'h_'),(0,'a_')]],axis=1)
    X=pd.concat([X,pd.get_dummies(d.league,prefix='league',dtype=float)],axis=1)
    y=np.where(d.home_goals>d.away_goals,2,np.where(d.home_goals==d.away_goals,1,0))
    tr=d.date<'2023-01-01'; va=(d.date>='2023-01-01')&(d.date<'2025-01-01')
    with threadpool_limits(limits=4):
        m=HistGradientBoostingClassifier(max_iter=120,max_leaf_nodes=15,learning_rate=.06,l2_regularization=5,random_state=42).fit(X[tr],y[tr])
        cal=LogisticRegression(C=1).fit(np.log(np.clip(m.predict_proba(X[va]),1e-9,1)),y[va])
    # exact original baseline state for each league/team
    team=defaultdict(lambda:np.zeros(6)); league=defaultdict(lambda:np.zeros(3))
    for r in d[['league','home','away','home_goals','away_goals']].itertuples(index=False):
        h=team[r.league,r.home]; a=team[r.league,r.away]; l=league[r.league]
        h[:3]=.97*h[:3]+[r.home_goals,r.away_goals,1]; a[3:]=.97*a[3:]+[r.away_goals,r.home_goals,1]; l[:]=.999*l+[r.home_goals,r.away_goals,1]
    feat={}
    for (lg,club),rows in daily.groupby(keys,sort=False):
        f={'rest':min(60,(as_of-rows.date.max()).days),'history':len(rows)}
        for c in stats:
            for w in [5,20]:
                v=rows[c].tail(w); f[f'{c}_{w}']=v.mean() if v.count()>=2 else np.nan
        feat[lg,club]=f
    leagues={}
    for lg,rows in d.groupby('league'):
        last=rows.date.max()
        recent=rows[rows.date>=last-pd.Timedelta(days=150)]
        clubs=sorted(set(recent.home)|set(recent.away))
        inputs=[]; scores=[]; ids=[]
        l=league[lg]; baseh=(l[0]+30*1.5)/(l[2]+30); basea=(l[1]+30*1.2)/(l[2]+30); n=10
        for i,hname in enumerate(clubs):
            for j,aname in enumerate(clubs):
                if i==j: continue
                f={**{'h_'+k:v for k,v in feat[lg,hname].items()},**{'a_'+k:v for k,v in feat[lg,aname].items()}}
                f.update({c:float(c=='league_'+lg) for c in X if c.startswith('league_')})
                inputs.append(f);ids.append((i,j))
                h=team[lg,hname]; a=team[lg,aname]
                lh=np.clip(baseh*(h[0]+n*baseh)/(h[2]+n)/baseh*(a[4]+n*baseh)/(a[5]+n)/baseh,.08,7)
                la=np.clip(basea*(a[3]+n*basea)/(a[5]+n)/basea*(h[1]+n*basea)/(h[2]+n)/basea,.08,7)
                scores.append([round(float(lh),5),round(float(la),5)])
        if not inputs: continue
        with threadpool_limits(limits=4):
            raw=m.predict_proba(pd.DataFrame(inputs).reindex(columns=X.columns))
            pr=cal.predict_proba(np.log(np.clip(raw,1e-9,1)))
        preds={f'{i}:{j}':[round(float(p[2]),6),round(float(p[1]),6),round(float(p[0]),6),*s] for (i,j),p,s in zip(ids,pr,scores)}
        leagues[lg]={'clubs':clubs,'matches':len(rows),'first':str(rows.date.min().date()),'last':str(last.date()),'predictions':preds}
    return {'as_of':str(as_of.date()),'matches':len(d),'feature_count':len(X.columns),'training_matches':int(tr.sum()),'calibration_matches':int(va.sum()),'leagues':leagues}
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('input');ap.add_argument('--as-of',required=True);ap.add_argument('--output',default='forecast_snapshot.json');a=ap.parse_args()
    source=zipfile.ZipFile(a.input).open('matches.csv') if a.input.endswith('.zip') else a.input
    df=pd.read_csv(source,low_memory=False,parse_dates=['date'])
    snap=build(df,pd.Timestamp(a.as_of));Path(a.output).write_text(json.dumps(snap,separators=(',',':'),allow_nan=False))
    print('matches',snap['matches'],'leagues',len(snap['leagues']),'pair forecasts',sum(len(x['predictions']) for x in snap['leagues'].values()))
