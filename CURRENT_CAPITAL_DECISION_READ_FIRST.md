# Current Board capital decision - official Module 9

HFT research and conditional trading has a **budgeted allocation of INR 10 crore**. This is NOT zero. It is earmarked as INR 1 crore for research, data and validation, INR 2 crore for a POSSIBLE controlled live pilot, and INR 7 crore reserved for later scaling. The conditional initial-stage cap is INR 3 crore.

The HFT budget comes from the proposed reduction of the Treasury liquidity envelope from INR 270 crore to INR 260 crore. The total Board budget remains INR 1,000 crore, across eight envelopes. The transfer itself is subject to Treasury confirming minimum liquidity requirements.

No *automatic approval for live trading* has been granted. Genuine sub-second time sequence, queue/fill evidence, latency, achievable fees, 60 future sessions, and owner/risk approvals are still required. **A zero live-release status is not a zero HFT budget.**

Authoritative capital outputs:
- `Proposed_Staged_Board_Allocation_INR_crore.csv` (whole-code submission root)
- `Module_09_Integrated_Capital_Allocation/m11_board_allocation.csv`
- `outputs/m11_board_allocation.csv` and `outputs/results.json` (`modules.11`)
- `src/run_analysis.py --modules 11` now reads the current ledger rather than a hard-coded original HFT=0.

The original zero-HFT decision is stored only for historical baseline comparisons:
- `Module_09_Integrated_Capital_Allocation/Historical_Baseline_Allocation_INR_crore.csv`
- `outputs/historical_m11_board_allocation_pre_enhancement.csv`

**Do not use historical baseline CSVs as current decisions.** No capital allocations in this educational synthetic dataset are actual operating investment authorizations.
