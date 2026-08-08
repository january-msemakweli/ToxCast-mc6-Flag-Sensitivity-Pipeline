# ToxCast mc6-flag sensitivity (invitrodb v4.3)

Pipeline to quantify how ToxCast / invitrodb v4.3 chemical hit rates and
prioritization ranks change when mc6 cautionary flags are handled under
pre-specified exclusion policies.

Archive: https://doi.org/10.5281/zenodo.21846104

Data source (not redistributed here):

- US EPA (2025). ToxCast invitrodb version 4.3.
  https://doi.org/10.23645/epacomptox.6062623.v14

## Contents

```
scripts/01_flag_sensitivity.py   Main analysis
figstyle.py                      Figure styling helpers
tables/                          Aggregate result tables
figures/                         Main multi-panel figure
derived/RESULTS.txt              Key numeric summary
requirements.txt                 Python dependencies
```

## Requirements

- Python 3.10+
- Public invitrodb v4.3 file:
  `mc5-6_winning_model_fits-flags_invitrodbv4_3_AUG2024.csv`

## Reproduce

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
pip install -r requirements.txt

# Point to the EPA summary extract (either form works):
set INVITRODB_SUMMARY_DIR=C:\path\to\summary_extract
# or:
set INVITRODB_MC56=C:\path\to\mc5-6_winning_model_fits-flags_invitrodbv4_3_AUG2024.csv

python scripts/01_flag_sensitivity.py
```

On Unix shells use `export` instead of `set`.

## Policies

| Code | Rule |
|------|------|
| P0 | Keep all actives (`hitc >= 0.9`) |
| P1 | Drop any flagged active |
| P2 | Drop severe fit flags only |
| P3 | Drop assay-design flags only |

Outputs refresh `tables/`, `figures/F1_main.*`, and `derived/RESULTS.txt`.
