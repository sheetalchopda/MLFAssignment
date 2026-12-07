# NovaFin module 4 — Customer Analytics

**Current evaluated decision:** CLV / churn audit; randomized uplift experiment, not automated scoring.

## Files in this folder
- `Module_04_Analysis.ipynb` is the original reviewed core module notebook.
- `Latest_Research_Results/` contains selected retrospective extension outputs where applicable.
- `Final_Study_Guide.html` explains feature eligibility, algorithms, thresholds, comparisons, financial formulas, and limitations.
- Original `Decision_and_Presentation_Guide.docx` records the *historical reviewed baseline*, not all later extensions.

## Reproducibility
- Core runner: from `GroupX_Code`, `python src/run_analysis.py --modules all`; source: `src/classification_modules.py::module4`.
- Current advanced research: from `GroupX_Code/Research_Extensions/Calculated_Risk_Modules_1_4_8`, follow that extension's `README.md` and requirements.
- The advanced work is a separate research challenger; it does **not** silently overwrite baseline artifacts.

## Governing interpretation
All monetary source amounts are synthetic INR lakh unless column-specific context clearly indicates prices/other units; board allocation is INR crore. The updated brief is `data/NovaFin_Group_Capstone_Project_CORRECTED.docx`. Previously examined test sets are not independent blind holdouts. No live risk release is authorized.
