#!/usr/bin/env bash
# Rebuild every number, table and figure of the paper from the stored result files.
# Experiments are not rerun (see the README for the run commands).
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-python3}
"$PY" code/make_pilot_tables.py         # pilot-study tables (supplement)
"$PY" code/make_core_assets.py          # numbers_core.tex, benchmark tables, Fig. 5
"$PY" code/make_fig_pipeline_core.py     # Fig. 2
"$PY" code/make_fig_teaser_core.py       # Fig. 1
"$PY" code/make_mssp_emps.py            # numbers_mssp.tex, EMPS and fault tables, Fig. 3
"$PY" code/make_fig_fault_mssp.py        # Fig. 4 (crane and Silverbox fault detection)
"$PY" code/make_mssp_extra.py           # numbers_mssp_extra.tex, IDIM-IV/DIDIM and equal-FAR tables
echo "wrote paper/numbers_*.tex, paper/tables/ and paper/figures/"
