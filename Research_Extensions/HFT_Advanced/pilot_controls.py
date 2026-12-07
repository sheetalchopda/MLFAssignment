"""Illustrative pilot sizing diagnostics, not a replay or actual order sizing advice.
A unit assumption is required: quotes INR/share, sizes shares. If unverified,
no order may be released. Cannot enforce inventory/drawdown without fills.
"""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from hft_upgrade import prepare, features, split_days
ROOT=Path(__file__).resolve().parent
PILOT=20_000_000 # 2 crore INR
ORDER_MAX=.005*PILOT
DEPTH_FRACTION=.01

def size_ceiling(price,depth,vol_bps,median_train_vol,signal):
    price=np.asarray(price,float); depth=np.asarray(depth,float); vol_bps=np.asarray(vol_bps,float); signal=np.asarray(signal)
    assert (price>0).all() and (depth>=0).all() and (vol_bps>=0).all() and median_train_vol>0
    volatility_multiplier=np.minimum(1.,median_train_vol/np.maximum(vol_bps,1e-12))
    qty=np.floor(np.minimum(ORDER_MAX*volatility_multiplier/price,DEPTH_FRACTION*depth))
    return np.where(signal!=0,qty,0).astype(int)

def run(out=ROOT/'outputs',data=ROOT/'data'):
    out=Path(out); d=prepare(pd.read_csv(Path(data)/'nova_hft_orderbook.zip')); f=features(d); split=split_days(d); tr,te=split['train'],split['test']; train_med=float(f.Volatility_bps.iloc[tr].median()); e=pd.read_csv(out/'test_event_predictions.csv'); assert np.array_equal(e.Source_Row_ID,d.Source_Row_ID.iloc[te]); sig=e.Enhanced_selected_signal.to_numpy(); dd=d.iloc[te]; price=np.where(sig>0,dd.Ask_Price_1,dd.Bid_Price_1); depth=np.where(sig>0,dd.Ask_Size_1,dd.Bid_Size_1); qty=size_ceiling(price,depth,e.Volatility_bps,train_med,sig); notional=price*qty
    # Diagnostic only under hypothetical quote units; never sum these as independent positions.
    sizing=pd.DataFrame({'Source_Row_ID':e.Source_Row_ID,'Day':e.Day,'Stock':e.Stock,'Signal':sig,'Quote_price_assumed_INR':price,'Best_side_size_assumed_shares':depth,'Volatility_bps':e.Volatility_bps,'Illustrative_max_units':qty,'Illustrative_max_notional_INR':notional,'Actual_order_allowed':False}); sizing.to_csv(out/'pilot_sizing_diagnostics.csv',index=False)
    active=sig!=0; pd.DataFrame([{'pilot_envelope_INR':PILOT,'per_order_max_INR':ORDER_MAX,'top_depth_fraction':DEPTH_FRACTION,'median_training_vol_bps':train_med,'signals':int(active.sum()),'nonzero_sizing_examples':int((qty>0).sum()),'median_notional_if_signal_INR':float(np.median(notional[active])) if active.any() else 0.,'max_notional_INR':float(notional.max()),'units_verified':False,'actual_order_allowed':False}]).to_csv(out/'pilot_sizing_summary.csv',index=False)
    controls=[('Maximum pilot gross open inventory',20000000,'INR','Require verified position and fill ledger; stop at cap'),('Maximum open gross exposure per stock',4000000,'INR','20% of pilot envelope; count all open exposures'),('Maximum new order notional',100000,'INR','0.5% of pilot; shrink for volatility and quote depth'),('Maximum displayed best-side participation',1,'%','Assumes validated share units; reject stale quotes'),('Daily net loss halt',100000,'INR','0.5% of pilot; flatten safely under supervision and suspend'),('Pilot peak-to-trough loss halt',400000,'INR','2% of pilot; suspend and independent review'),('Minimum prospective validation sample',60,'trading sessions','Event/fill audit, cost and capacity validation before pilot'),('Overnight inventory',0,'INR','No overnight carry; subject to market and risk approval')]
    pd.DataFrame(controls,columns=['proposed_control','limit','unit','application']).to_csv(out/'proposed_pilot_controls.csv',index=False)
    print(pd.read_csv(out/'pilot_sizing_summary.csv').to_string(index=False))
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--output',type=Path,default=ROOT/'outputs'); p.add_argument('--data',type=Path,default=ROOT/'data'); a=p.parse_args(); run(a.output,a.data)
