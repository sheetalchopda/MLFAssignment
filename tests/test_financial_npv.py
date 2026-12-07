"""NovaFin educational finance NPV scenario regression tests.
Run: python -m unittest tests.test_financial_npv from the code root.
"""
from pathlib import Path
import unittest
import pandas as pd

R=Path(__file__).resolve().parents[1]
class TestFinancialNPV(unittest.TestCase):
 def test_fraud_incremental_comparison(self):
  x=pd.read_csv(R/'Module_03_Fraud_Detection'/'Latest_Research_Results'/'fraud_npv_scenarios.csv')
  a=x[(x.Scenario=='New investigation programme versus no alerts')&(x.Equivalent_5981_event_batches_per_year==1.0)].iloc[0]
  b=x[(x.Scenario=='Upgrade from original RF to XGBoost')&(x.Equivalent_5981_event_batches_per_year==1.0)].iloc[0]
  self.assertAlmostEqual(float(a.Benefit_lakh_per_batch),2.770)
  self.assertAlmostEqual(float(b.Benefit_lakh_per_batch),0.135)
  self.assertAlmostEqual(float(a.NPV_lakh),2.452157,places=5)
  self.assertAlmostEqual(float(b.NPV_lakh),-0.045844,places=5)
 def test_credit_units(self):
  x=pd.read_csv(R/'Module_09_Integrated_Capital_Allocation'/'credit_unit_npv_examples.csv')
  self.assertAlmostEqual(x[x.Scenario=='Controlled'].NPV_lakh.iloc[0],0.7857142857142856,places=6)
  self.assertAlmostEqual(x[x.Scenario=='Adverse'].NPV_lakh.iloc[0],-2.7857142857142856,places=6)
 def test_retention_causal_uplift(self):
  x=pd.read_csv(R/'Module_09_Integrated_Capital_Allocation'/'retention_unit_npv_examples.csv')
  self.assertTrue((x.sort_values('Incremental_churn_reduction').NPV_as_fraction_of_CLV.diff().dropna()>0).all())
  self.assertGreater(x.NPV_as_fraction_of_CLV.iloc[-1],0)
if __name__=='__main__':unittest.main()
