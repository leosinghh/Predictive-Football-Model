"""Free historical football data collector. Run with Python 3.10+."""
import argparse, io, json, hashlib, time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import pandas as pd
import requests
EU={'E0':'Premier League','E1':'EFL Championship','SP1':'La Liga','I1':'Serie A','D1':'Bundesliga','F1':'Ligue 1','P1':'Primeira Liga','N1':'Eredivisie','B1':'Belgian Pro League','T1':'Super Lig','SC0':'Scottish Premiership'}
WORLD={'BRA':'Brasileirao','ARG':'Argentina Primera Division','USA':'MLS','MEX':'Liga MX','JPN':'J1 League','AUT':'Austrian Bundesliga','SWZ':'Swiss Super League','DNK':'Danish Superliga'}
SA='Saudi Pro League'
ROOT=Path(__file__).resolve().parent

def sources(start,end):
    for code,league in EU.items():
        for y in range(start,end+1):
            season=f'{y%100:02}{(y+1)%100:02}'
            yield league,f'{code}_{y}',f'https://www.football-data.co.uk/mmz4281/{season}/{code}.csv','eu'
    for code,league in WORLD.items():
        yield league,code,f'https://www.football-data.co.uk/new/{code}.csv','world'
    yield SA,'SAU','https://raw.githubusercontent.com/AbdulmajeedSalmeen/saudi-pro-league-analyzer/main/data/spl_matches.csv','sa'

def normalize(df,league,kind,url):
    df=df.copy(); df.columns=df.columns.str.strip().str.lstrip('\ufeff')
    aliases={'Date':'date','HomeTeam':'home','AwayTeam':'away','FTHG':'home_goals','FTAG':'away_goals','HG':'home_goals','AG':'away_goals','Home':'home','Away':'away','home_team':'home','away_team':'away','home_goals':'home_goals','away_goals':'away_goals'}
    df=df.rename(columns={k:v for k,v in aliases.items() if k in df and k!=v})
    required=['date','home','away','home_goals','away_goals']
    if not set(required)<=set(df): raise ValueError(f'Unknown columns: {list(df.columns)}')
    if kind=='sa':
        df['date']=pd.to_datetime(df.date,format='mixed',errors='coerce')
    else: df['date']=pd.to_datetime(df.date,format='mixed',dayfirst=True,errors='coerce')
    for c in ['home_goals','away_goals']: df[c]=pd.to_numeric(df[c],errors='coerce')
    df=df.dropna(subset=required).copy()
    df=df[(df.home_goals>=0)&(df.away_goals>=0)&(df.home_goals%1==0)&(df.away_goals%1==0)]
    df['home']=df.home.astype(str).str.strip(); df['away']=df.away.astype(str).str.strip()
    df=df[(df.home!='')&(df.away!='')&(df.home!=df.away)]
    df['league']=league; df['source_url']=url
    df['result']= ['H' if h>a else 'A' if a>h else 'D' for h,a in zip(df.home_goals,df.away_goals)]
    return df

def fetch(item,refresh=False):
    league,key,url,kind=item; p=ROOT/'raw'/f'{key}.csv'; info={'league':league,'file':key,'url':url}
    try:
        if refresh or not p.exists():
            r=requests.get(url,timeout=25); r.raise_for_status(); content=r.content
        else: content=p.read_bytes()
        df=pd.read_csv(io.BytesIO(content),encoding='utf-8-sig',encoding_errors='replace',low_memory=False)
        clean=normalize(df,league,kind,url)
        if clean.empty: raise ValueError('No completed matches parsed')
        p.write_bytes(content); info.update(status='ok',rows=len(clean),sha256=hashlib.sha256(content).hexdigest())
        return clean,info
    except Exception as e:
        info.update(status='failed',error=str(e)); return None,info

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--start',type=int,default=2012); ap.add_argument('--end',type=int,default=2026); ap.add_argument('--refresh',action='store_true'); a=ap.parse_args()
    (ROOT/'raw').mkdir(exist_ok=True); (ROOT/'output').mkdir(exist_ok=True)
    jobs=list(sources(a.start,a.end)); frames=[]; audit=[]
    with ThreadPoolExecutor(max_workers=4) as pool:
        for df,info in pool.map(lambda j:fetch(j,a.refresh),jobs):
            audit.append(info); print(info['file'],info['status'],flush=True)
            if df is not None: frames.append(df)
    out=ROOT/'output'; (out/'download_audit.json').write_text(json.dumps(audit,indent=2))
    if not frames: raise SystemExit('No real data acquired. See download_audit.json')
    data=pd.concat(frames,ignore_index=True); data=data[(data.date>=pd.Timestamp(a.start,1,1))&(data.date<=pd.Timestamp.today().normalize())].copy()
    key=['league','date','home','away']; conflicts=data.groupby(key)[['home_goals','away_goals']].transform('nunique').max(axis=1)>1
    data[conflicts].to_csv(out/'conflicts.csv',index=False); data=data[~conflicts].drop_duplicates(key).sort_values('date')
    data.to_csv(out/'matches.csv',index=False)
    cov=data.groupby('league').agg(matches=('date','size'),first=('date','min'),last=('date','max')).reindex(list(EU.values())+list(WORLD.values())+[SA]); cov['matches']=cov.matches.fillna(0).astype(int); cov.to_csv(out/'coverage.csv'); print(cov)
if __name__=='__main__': main()
