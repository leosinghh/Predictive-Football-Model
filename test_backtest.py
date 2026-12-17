import unittest
import pandas as pd
from backtest import distribution,predict_rows,evaluate
class Tests(unittest.TestCase):
 def test_probabilities(self):
  p=distribution(1.5,1.2); self.assertAlmostEqual(p['H']+p['D']+p['A'],1); self.assertAlmostEqual(p['O25']+p['U25'],1)
 def test_no_same_day_leakage(self):
  d=pd.DataFrame([['X','2024-01-01','A','B',1,0],['X','2024-01-01','A','C',2,0],['X','2024-01-02','A','B',1,0]],columns=['league','date','home','away','home_goals','away_goals']); d.date=pd.to_datetime(d.date); p=predict_rows(d); d.loc[0,'home_goals']=9; q=predict_rows(d); self.assertAlmostEqual(p.p_H.iloc[1],q.p_H.iloc[1]); self.assertNotEqual(p.p_H.iloc[2],q.p_H.iloc[2]); d['B365H']=3.; a,b=evaluate(d,'2024-01-01',.05); self.assertEqual(len(b),3)
if __name__=='__main__': unittest.main()
