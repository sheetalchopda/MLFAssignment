# NovaFin module 9 — Integrated Capital Allocation

**Current evaluated decision:** INR 1,000 crore allocation, 58.1 conditional caps, no automatic release.

## Files in this folder
- `Module_09_Analysis.ipynb` is the original reviewed core module notebook.
- `Latest_Research_Results/` contains selected retrospective extension outputs where applicable.
- `Final_Study_Guide.html` explains feature eligibility, algorithms, thresholds, comparisons, financial formulas, and limitations.
- Original `Decision_and_Presentation_Guide.docx` records the *historical reviewed baseline*, not all later extensions.

## Reproducibility
- Core runner: from `GroupX_Code`, `python src/run_analysis.py --modules all`; source: `src/run_analysis.py::module11`.
- Current advanced research: from `GroupX_Code/Research_Extensions/Calculated_Risk_Modules_1_4_8`, follow that extension's `README.md` and requirements.
- The advanced work is a separate research challenger; it does **not** silently overwrite baseline artifacts.

## Governing interpretation
All monetary source amounts are synthetic INR lakh unless column-specific context clearly indicates prices/other units; board allocation is INR crore. The updated brief is `data/NovaFin_Group_Capstone_Project_CORRECTED.docx`. Previously examined test sets are not independent blind holdouts. No live risk release is authorized.

## Capital-file precedence (IMPORTANT)
- **CURRENT AND AUTHORITATIVE**: `m11_board_allocation.csv` and `Proposed_Staged_Board_Allocation_INR_crore.csv`, both assigning **INR 10 crore to HFT** and **INR 260 crore to liquidity**.
- `Historical_Baseline_Allocation_INR_crore.csv` preserves the original pre-enhancement 0-HFT / 270-liquidity baseline for comparison only.
- A zero **automatic release** is not a zero **planning allocation**. Live trades require additional validation and approval.
