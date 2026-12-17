"""Chronological baseline; no closing prices in model features. Research simulation only."""
import argparse, math
from collections import defaultdict
from pathlib import Path
import numpy as np
import pandas as pd

MARKETS={'H':('B365H','AvgH'),'D':('B365D','AvgD'),'A':('B365A','AvgA'),'O25':('B365>2.5','Avg>2.5'),'U25':('B365<2.5','Avg<2.5')}
def distribution(h,a):
    def pm(l):
        v=[math.exp(-l)]
        for k in range(1,21): v.append(v[-1]*l/k)
        return np.array(v)/sum(v)
    m=np.outer(pm(h),pm(a)); i,j=np.indices(m.shape)
    return {'H':m[i>j].sum(),'D':m[i==j].sum(),'A':m[i<j].sum(),'O25':m[i+j>2].sum(),'U25':m[i+j<=2].sum(),'BTTS':m[(i>0)&(j>0)].sum()}

def predict_rows(df):
    # all games on the same date predicted before any result that date is used
    teams=defaultdict(lambda:np.zeros(6)); leagues=defaultdict(lambda:np.zeros(3)); rows=[]
    for date, day in df.sort_values('date').groupby('date',sort=True):
        for r in day.itertuples(index=False):
            l=leagues[r.league]; baseh=(l[0]+30*1.5)/(l[2]+30); basea=(l[1]+30*1.2)/(l[2]+30)
            h=teams[r.league,r.home]; a=teams[r.league,r.away]; n=10
            lh=np.clip(baseh*(h[0]+n*baseh)/(h[2]+n)/baseh*(a[4]+n*baseh)/(a[5]+n)/baseh,.08,7)
            la=np.clip(basea*(a[3]+n*basea)/(a[5]+n)/basea*(h[1]+n*basea)/(h[2]+n)/basea,.08,7)
            p=distribution(lh,la); d=r._asdict(); d.update({f'p_{k}':v for k,v in p.items()}); d.update(lambda_home=lh,lambda_away=la,history_home=h[2]+h[5],history_away=a[2]+a[5]); rows.append(d)
        for r in day.itertuples(index=False):
            h=teams[r.league,r.home]; a=teams[r.league,r.away]; l=leagues[r.league]
            h[:3]=.97*h[:3]+[r.home_goals,r.away_goals,1]; a[3:]=.97*a[3:]+[r.away_goals,r.home_goals,1]; l[:]=.999*l+[r.home_goals,r.away_goals,1]
    return pd.DataFrame(rows)

def evaluate(df,start,edge):
    # preserve original names containing punctuation; merge on stable match identifiers
    keys=['league','date','home','away']; pred=predict_rows(df[keys+['home_goals','away_goals']]); pred=pred.merge(df,on=keys+['home_goals','away_goals'],validate='one_to_one'); pred=pred[pred.date>=pd.Timestamp(start)].copy()
    h,a=pred.home_goals,pred.away_goals; actual=np.where(h>a,'H',np.where(h<a,'A','D')); probs=pred[['p_H','p_D','p_A']].to_numpy(); y=np.column_stack([actual==k for k in ['H','D','A']]); pred['log_loss']=-np.log(np.clip((probs*y).sum(axis=1),1e-12,1)); pred['brier']=((probs-y)**2).sum(axis=1)
    records=[]
    for market,cols in MARKETS.items():
        # use fixed single bookmaker, never best retrospective price or mixed sources
        col=cols[0]
        if col not in pred: continue
        price=pd.to_numeric(pred[col],errors='coerce'); p=pred['p_'+market]; won={'H':h>a,'D':h==a,'A':h<a,'O25':h+a>2,'U25':h+a<=2}[market]; ev=p*price-1
        valid=price.gt(1)&price.lt(1000)&price.notna()
        sub=pred.loc[valid,keys].copy(); sub['market']=market; sub['odds']=price[valid]; sub['probability']=p[valid]; sub['fair_odds']=1/p[valid]; sub['estimated_ev']=ev[valid]; sub['won']=won[valid]; sub['selected']=ev[valid]>=edge; sub['simulated_return']=np.where(won[valid],price[valid]-1,-1); records.append(sub)
    prices=pd.concat(records,ignore_index=True) if records else pd.DataFrame(columns=keys+['market','odds','probability','fair_odds','estimated_ev','won','selected','simulated_return'])
    return pred,prices

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--input',default='output/matches.csv'); ap.add_argument('--test-start',default='2025-01-01'); ap.add_argument('--edge',type=float,default=.05); ap.add_argument('--output',default='output/backtest'); args=ap.parse_args(); df=pd.read_csv(args.input,low_memory=False,parse_dates=['date']); keys=['league','date','home','away']; assert not df.duplicated(keys).any(), 'Duplicate match keys'; out=Path(args.output); out.mkdir(parents=True,exist_ok=True); pred,prices=evaluate(df,args.test_start,args.edge); pred.to_csv(out/'predictions.csv',index=False); prices.to_csv(out/'market_comparison.csv',index=False); pred.groupby('league').agg(matches=('p_H','size'),log_loss=('log_loss','mean'),brier=('brier','mean')).to_csv(out/'forecast_metrics.csv'); selected=prices[prices.selected==True]; selected.groupby(['league','market']).agg(observations=('odds','size'),mean_simulated_return=('simulated_return','mean'),mean_estimated_ev=('estimated_ev','mean')).to_csv(out/'simulation_metrics.csv'); print(f'{len(pred)} test matches; {len(prices)} observed market prices; {len(selected)} threshold observations. Historical simulation only; odds timestamps unverified.')
if __name__=='__main__': main()
