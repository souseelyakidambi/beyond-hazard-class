# Beyond the Hazard Class

Code for the paper **"Beyond the Hazard Class: Measuring and Predicting Medicaid Dispensing Loss After FDA Drug Recalls"**, presented at the 2026 International Conference on Computational Science and Computational Intelligence (CSCI'26). Proceedings published by Springer Nature.

**Authors:** Souseelya Kidambi, Vasu Atmakuri

## Overview

When the FDA announces a drug recall, buyers see a hazard class (I, II or III). The class shows how dangerous a defect is, but not how much supply will be lost. This project links FDA recall notices to quarterly Medicaid dispensing for each product to:

1. **Measure** how much dispensing recalled products lose compared with matched products that were not recalled.
2. **Test** whether the hazard class or the stated failure mode explains the size of that loss.
3. **Predict** the loss from information in the recall notice and the product's market, including an interpretable Recall Fragility Score, and evaluate the predictions in a simple inventory buffer decision.

All data are public, aggregated and contain no patient identifiers.

## Repository structure

```
requirements.txt          Python dependencies
work/
  pipeline_v3.py          Full analysis pipeline: data, matched comparison, prediction models, decision model
  make_figures.py         Figures from the pipeline outputs
  make_architecture.py    Framework architecture figure
  v3/
    analysis_plan.md      Pre-specified analysis plan with change log
```

## Data

Download these public datasets into a folder named `raw/` next to `work/`:

| Source | File(s) in `raw/` |
|---|---|
| openFDA drug enforcement (recall) reports | `drug-enforcement.json` |
| openFDA NDC directory | `drug-ndc.json` |
| CMS State Drug Utilization Data, 2013 to 2025 (one CSV per year) | `sdud2013.csv` … `sdud2025.csv` |
| CMS Medicaid Drug Rebate Program product data | `drug_rebate/*.csv` |

- openFDA downloads: https://open.fda.gov/data/downloads/
- State Drug Utilization Data: https://data.medicaid.gov
- Drug Rebate Program product data: https://data.medicaid.gov

SDUD file names must start with `sdudYYYY` and end with `.csv`.

## Installation

Python 3.10 or newer.

```bash
pip install -r requirements.txt
```

## Usage

Run from inside `work/`:

```bash
cd work
python3 pipeline_v3.py --years 2013-2025 --out v3_full
```

This runs every stage in order and writes all outputs to `work/v3_full/`. To run the stages one at a time:

```bash
python3 pipeline_v3.py --stage data         # events, controls, descriptives
python3 pipeline_v3.py --stage causal       # matched-control event study, excess depth
python3 pipeline_v3.py --stage models       # prediction models, tests, recovery, decision layer
python3 pipeline_v3.py --stage robustness   # firm-grouped cross-validation check
```

Then build the figures:

```bash
python3 make_figures.py
python3 make_architecture.py
```

Random seeds are fixed. The full pipeline takes about 30 to 60 minutes on a laptop.

## Citation

If you use this code, please cite:

> Kidambi, S., Atmakuri, V.: Beyond the Hazard Class: Measuring and Predicting Medicaid Dispensing Loss After FDA Drug Recalls. In: Proceedings of the 2026 International Conference on Computational Science and Computational Intelligence (CSCI'26). Springer Nature.

## License

Released under the MIT License. See `LICENSE`.
