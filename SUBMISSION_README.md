# NovaFin submission - GroupX placeholder

Rename GroupX to your actual group number before uploading.

The nine required submission modules are folders Module_01 through Module_09. Old project module 9 maps to submission 7 HFT; old 10 to submission 8 Derivatives; old 11 to submission 9 Integrated Capital Allocation. Supplementary_Liquidity contains separately identified original module 7 work.

FULL SOURCE: `src/` holds all application and document-generation code. `tests/` contains regression tests. `data/` contains all original datasets. Each module folder also includes its relevant original dataset (where applicable), an executable .ipynb, results, charts, model files and a decision guide.

Run `python -m pip install -r requirements.txt`, then `python src/run_analysis.py --modules all`, then `python -m unittest discover -s tests -v`.

Report and PPT are deliberately excluded from this ZIP and provided as separate upload files.

Model artifacts/outputs are generated from synthetic data. See README.md and REVISION_NOTES.md for validation caveats.


### Module 6 diversification supplement (added after original review)

`Module_06_Portfolio_Optimization` now includes a standalone HTML study guide,
additional diversification scenario code, a notebook cell, four unit tests and
actual scenario outputs. The original 9-module work and baseline results remain
unchanged. The risk limits and performance are exploratory; do not present them
as independently validated. No report or PPT is included in this code ZIP.
