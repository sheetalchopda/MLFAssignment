"""Reproduce the NovaFin financial NPV scenarios by running this script from any directory.
These are management assumptions for educational sensitivity, not measured deployment ROI.
"""
from pathlib import Path
import pandas as pd
root=Path(__file__).resolve().parent.parent
fraud=root/"Module_03_Fraud_Detection"/"Latest_Research_Results"
source=pd.read_csv(fraud/"m3_policy_stress.csv")
def savings(model,policy,scenario):
    q=source[(source.split=="test")&(source.model==model)&(source.policy==policy)&(source.scenario==scenario)]
    return q.saving.iloc[0]/100000.0
new=savings("XGBoost","Cost-aware threshold","Planning stress")
old=savings("ExistingRF","Original threshold","Planning stress")
adverse=savings("XGBoost","Cost-aware threshold","Adverse stress")
r=.12
factor=sum((1+r)**(-t) for t in (1,2,3))
rows=[]
for batches in (.5,1.,2.):
    for name,benefit,upfront,annual_cost in [("New investigation programme versus no alerts",new,3.,.5),
       ("Upgrade from original RF to XGBoost",new-old,.25,.05),
       ("New investigation programme, adverse costs",adverse,3.,.5)]:
        rows.append(dict(Scenario=name,Equivalent_5981_event_batches_per_year=batches,Annual_gross_benefit_lakh=benefit*batches,
        Upfront_cost_lakh=upfront,Annual_recurring_cost_lakh=annual_cost,Discount_rate=r,Years=3,
        NPV_lakh=-upfront+(benefit*batches-annual_cost)*factor))
pd.DataFrame(rows).to_csv(Path(__file__).parent/"fraud_npv_recomputed.csv",index=False)
print(pd.DataFrame(rows).to_string(index=False))
