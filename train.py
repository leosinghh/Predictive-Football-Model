import argparse, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, accuracy_score
from threadpoolctl import threadpool_limits
import joblib

def main():
 p=argparse.ArgumentParser();p.add_argument('input');p.add_argument('--output',default='v03_results');a=p.parse_args();out=Path(a.output);out.mkdir(exist_ok=True,parents=True)
 source=zipfile.ZipFile(a.input).open('matches.csv') if a.input.endswith('.zip') else a.input
 d=pd.read_csv(source,low_memory=False,parse_dates=['date']).sort_values('date').reset_index(drop=True)
 d['id']=d.index; pairs=[('home_goals','away_goals','goals'),('HS','AS','shots'),('HST','AST','target'),('HC','AC','corners'),('HY','AY','yellow'),('HR','AR','red'),('HxG','AxG','xg'),('HTHG','HTAG','halfgoals')]
 rows=[]
 for home in [True,False]:
  x=d[['id','date','league']].copy();x['team']=d['home' if home else 'away'];x['venue']=int(home)
  for h,b,k in pairs:
   x[k]=pd.to_numeric(d[h if home else b],errors='coerce');x[k+'_against']=pd.to_numeric(d[b if home else h],errors='coerce')
  rows.append(x)
 t=pd.concat(rows).sort_values(['league','team','date','id']); keys=['league','team']; stats=[c for c in t if c not in ['id','date','league','team','venue']]
 # collapse same-day appearances before shifting to prevent leakage
 daily=t.groupby(keys+['date'],as_index=False)[stats].mean();g=daily.groupby(keys,sort=False);daily['rest']=g.date.diff().dt.days.clip(0,60);daily['history']=g.cumcount()
 cols=['rest','history']
 for c in stats:
  for w in [5,20]:
   name=f'{c}_{w}';daily[name]=g[c].transform(lambda s:s.shift().rolling(w,min_periods=2).mean());cols.append(name)
 t=t.merge(daily[keys+['date']+cols],on=keys+['date'],validate='many_to_one'); X=pd.concat([t[t.venue==v].set_index('id')[cols].add_prefix(prefix).reindex(d.id) for v,prefix in [(1,'h_'),(0,'a_')]],axis=1)
 X=pd.concat([X,pd.get_dummies(d.league,prefix='league',dtype=float)],axis=1);y=np.where(d.home_goals>d.away_goals,2,np.where(d.home_goals==d.away_goals,1,0));train=d.date<'2023-01-01';val=(d.date>='2023-01-01')&(d.date<'2025-01-01');test=d.date>='2025-01-01'
 with threadpool_limits(limits=4):
  m=HistGradientBoostingClassifier(max_iter=120,max_leaf_nodes=15,learning_rate=.06,l2_regularization=5,random_state=42);m.fit(X[train],y[train]);pv=m.predict_proba(X[val]);pt=m.predict_proba(X[test]);cal=LogisticRegression(C=1).fit(np.log(np.clip(pv,1e-9,1)),y[val]);pc=cal.predict_proba(np.log(np.clip(pt,1e-9,1)))
 r=d.loc[test,['league','date','home','away','home_goals','away_goals','B365A','B365D','B365H']].copy();r['actual']=y[test];r[['p_A','p_D','p_H']]=pc;r.to_csv(out/'predictions.csv',index=False)
 odds=r[['B365A','B365D','B365H']].apply(pd.to_numeric,errors='coerce').to_numpy();ok=np.isfinite(odds).all(axis=1)&(odds>1).all(axis=1);market=1/odds[ok];market/=market.sum(axis=1,keepdims=True)
 def metrics(name,p,y):return dict(model=name,n=len(y),log_loss=log_loss(y,p,labels=[0,1,2]),brier=np.mean(np.sum((p-np.eye(3)[y])**2,axis=1)),accuracy=accuracy_score(y,p.argmax(1)))
 res=[metrics('raw_all',pt,y[test]),metrics('calibrated_all',pc,y[test]),metrics('calibrated_matched',pc[ok],y[test][ok]),metrics('market_matched',market,y[test][ok])];pd.DataFrame(res).to_csv(out/'metrics.csv',index=False);print(pd.DataFrame(res).to_string(index=False));print('split',train.sum(),val.sum(),test.sum(),'features',X.shape[1]);joblib.dump({'model':m,'calibrator':cal,'columns':list(X.columns)},out/'model.joblib')
if __name__=='__main__':main()
