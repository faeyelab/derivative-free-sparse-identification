#!/usr/bin/env bash
# Rebuild every number, table and figure of the paper from the stored result files.
# Experiments are not rerun (see the README for the run commands).
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-python3}
"$PY" code/make_pilot_tables.py         # pilot-study tables (supplement)
"$PY" code/make_core_assets.py          # numbers_core.tex, benchmark tables and figure (Supplementary S1)
"$PY" code/make_fig_pipeline_core.py     # Fig. 2
"$PY" code/make_fig_teaser_core.py       # Fig. 1
"$PY" code/make_mssp_emps.py            # numbers_mssp.tex, EMPS and fault tables, Fig. 3
"$PY" code/make_fig_fault_mssp.py        # crane and Silverbox fault figure (Supplementary S8)
"$PY" code/make_mssp_extra.py           # numbers_mssp_extra.tex, IDIM-IV/DIDIM and equal-FAR tables
"$PY" code/make_mssp_robot.py           # numbers_robot.tex, robot table, Fig. 4 (industrial robot)
"$PY" code/make_mssp_faults.py          # numbers_faults.tex, EMPS fault table, Fig. 5 (EMPS faults)
echo "wrote paper/numbers_*.tex, paper/tables/ and paper/figures/"
