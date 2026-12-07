# NovaFin Module 7 — enhanced HFT and provisional Module 9 decision

This standalone academic research extension preserves the original HFT snapshot dataset and frozen legacy test signals. It compares classification, probability calibration and expected-return regression, selects an economic signal rule on validation days, and stress-tests frozen signals on the four previously examined test days. **No output is executable P&L, investment capacity or a live-trading instruction.**

## Run
Python 3.13.5 was used. Create an environment, then run:

```sh
python -m pip install -r requirements.txt
python hft_upgrade.py
python pilot_controls.py
python -m unittest discover -s tests -v
```

Open `Module_07_HFT_Enhanced.ipynb` from the extracted directory to reproduce the pipeline and display result tables. Open `Module_07_HFT_Study_Guide.html` and `Module_09_Provisional_Capital.html` in a browser for presentation preparation. `data/m9_hft_test_signals.csv` and `data/m11_board_allocation.csv` are frozen baseline exports from the reviewed submission. All source data are synthetic; repeated stock-minute observations do not establish sequence or fillability. Model and policy choices use validation only, but the test days have been examined in earlier iterations. No new independent validation was obtained.

## Decisions
- 10 chronological training days, 2 calibration days, 4 validation days, 4 test days; all preprocessing fit on training only.
- Classifier selection uses validation macro F1; trading-policy selection is separate and maximizes the equal-day net proxy per observed event under moderate cost stress (at least 100 signals, positive base, at least 3/4 positive stress days). No-trade is a candidate. Raw classifier probability scores, especially class-weighted scores, are not guaranteed calibrated probabilities; the selected economic policy instead uses calibrated return regression.
- Selected policy: XGBoost expected-return regression, buy/short-direction research signal only when absolute predicted move exceeds current spread + 1 bp assumed fee + 1 bp expected edge. The chosen grid setting has no separate static spread or volatility cap. Sizing diagnostic imposes a volatility/depth adjustment; no executable order is allowed.
- Base fee 1 bp, full displayed relative spread. Moderate stress: 1.25x spread + 1.5 bp fee + 0.5 bp slippage; adverse: 1.5x + 2 + 1 bp; severe: 2x + 3 + 2 bp. Costs are assumptions, not observed fills. Fixed-signal stress results cannot be compounded or scaled to capital.
- Proposed HFT envelope INR 10 crore, financed by an illustrative reduction in treasury reserve from INR 270 to 260 crore, only after Treasury confirms liquidity floor. 1 crore validation, 2 crore conditional live pilot, 7 crore scale reserve; automatic live release zero. Final Module 9 decision awaits Derivatives review. Pilot sizing assumes INR/share and shares hypothetically; units are unverified and none of the examples is an executable order. Proposed exposure and loss controls require a real inventory/fill ledger.
- Original report, presentation and full submission remain unchanged in this focused extension; later integration must update the decision tables and preserve the historical baseline.
