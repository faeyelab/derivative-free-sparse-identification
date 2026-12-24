# Derivative-free sparse identification of mechanical systems from position measurements

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
![Python 3.12](https://img.shields.io/badge/Python-3.12-blue.svg)

Code and result files for the paper by Md Meftahul Ferdaus, Elias Ioup and Mahdi Abdelguerfi, submitted to Mechanical Systems and Signal
Processing.

<p align="center">
  <img src="assets/teaser.png" width="100%"
       alt="Cart-pole versus double pendulum: metric curvature and weak-form residual floors">
</p>

*Identification from positions alone is decided by the mass matrix. (a) A cart-pole has a flat
kinetic-energy metric, and its centre-of-mass coordinate obeys a derivative-free relation. A
double pendulum has a curved metric and admits none. (b) Gaussian curvature of the two metrics.
(c) Smallest weak-form residual with s terms on noise-free simulations. (d) The same on measured
records, for the flat coupled carts and the double pendulum with and without its
velocity-dependent Euler-Lagrange terms. (Fig. 1 of the paper.)*

The paper asks which mechanical systems admit derivative-free weak-form models identified from
position records, and when the selected model terms can be trusted. Terms are selected by
certified weak-form selection (CWS), an exact best-subset search over well-conditioned supports
whose optimum is certified. The measured studies are the EMPS industrial positioning drive
(identification, and fault detection with closed-loop fault signatures injected into the measured
records), the base axis of a KUKA KR300 industrial robot (a test of Theorem 1 on an axis whose
inertia changes with the arm pose), the Silverbox oscillator and motion-tracked laboratory
records. Simulations cover a 20-system benchmark, mechanical systems and an overhead crane.

## Reproduce the numbers, tables and figures

```
pip install -r requirements.txt
bash mssp/build.sh
```

`build.sh` reads only the stored result files and the public benchmark data (see below). It
writes `mssp/paper/numbers_*.tex`, `mssp/paper/tables/` and `mssp/paper/figures/`. The shipped
copies of these files are the ones used in the paper, so a rebuild can be checked with `git diff`.

## Layout

* `mssp/experiments_mssp/` holds the EMPS and crane studies.
  * `emps_lib.py` loads the benchmark records, implements the benchmark's IDIM-LS procedure and
    the closed-loop simulator with the PD controller. `emps_weak.py` builds the weak-form design
    with the switching signal from the turning points.
  * `emps_main.py` fits all methods on the estimation record and scores them on the cross-test
    record. `emps_noise.py` and `emps_noise_matched.py` run the position-noise study.
    `emps_extra.py` adds IDIM-IV, DIDIM and wider tuning grids. `emps_disturbance.py` estimates
    the external force pulses.
  * `emps_faults.py` is the fault study on the measured EMPS records: closed-loop fault signatures,
    the weak-form residual, derivative residuals with the same window, per-sample residuals and an
    extended Kalman filter innovation test.
  * `robot_lib.py` loads the KUKA KR300 recordings and builds the weak-form design of axis 1.
    `robot_joint1.py` runs the leave-one-recording-out test of Theorem 1.
  * `fault_detect.py` is the crane and Silverbox fault-detection study.
* `mssp/experiments_core/` holds the certified selector (`bnb.py`, `certified.py`), the conditions
  of Theorem 2 (`theory3.py`), the benchmark runner (`run_benchmark_cert.py`), the ablation
  (`ablate_cws.py`), the mechanical systems of Theorem 1 (`mech_systems.py`, symbolic checks in
  `geometry_check.py`), the blind coordinate search (`target_search.py`), the lower bound
  (`competitor_lb.py`), the motion-tracked records (`real_mech.py`, `run_lab_cert.py`) and the
  Silverbox study (`silverbox.py`, `silverbox_nu.py`, `silverbox_tuned.py`).
* `mssp/experiments_base/` holds shared helpers (weak-form design, WENDy covariance, corrected
  least squares) and supporting studies.
* `mssp/code/` holds the generators. `make_pilot_tables.py` builds the pilot-study tables,
  `make_core_assets.py` the benchmark tables and macros, `make_mssp_emps.py` and
  `make_mssp_extra.py` the EMPS and crane tables, `make_mssp_robot.py` the robot assets,
  `make_mssp_faults.py` the EMPS fault assets, and `make_fig_*.py` the other figures.
* `wfsel_core/wfsel/` is the core package: weak-form design, term library, the collapsed
  spike-and-slab sampler that serves as the pilot, the baselines and the benchmark systems.
  `wfsel_core/experiments/` holds the benchmark runners of the stored grids in
  `wfsel_core/results/`.

## Rerun the experiments

Run the scripts from the `mssp/` folder, for example `python experiments_mssp/emps_main.py`,
`python experiments_mssp/emps_noise.py`, `python experiments_mssp/emps_faults.py` (about 10 min on
16 cores), `python experiments_mssp/robot_joint1.py` (about 1 min) or
`FD_SEEDS=50 python experiments_mssp/fault_detect.py`.
They write to `mssp/results_mssp/`, `mssp/results_core/`, `mssp/results_base/` and
`wfsel_core/results/`. Sharded runs read BASE_SHARD and BASE_NSHARD. The knobs of the certified
selector are CERT_K=8, CERT_KAPPA0=1e-3 and CERT_MULT=2.0. The sampler uses PyTorch on a GPU when
one is available and NumPy otherwise.

## Measured data

The measured records are public benchmarks and are not redistributed here.

* EMPS drive (Janot, Gautier and Brunot, 2019 Workshop on Nonlinear System Identification
  Benchmarks): download `EMPS.zip` from https://www.nonlinearbenchmark.org/benchmarks/emps and
  extract it so that `mssp/data_ext/emps/EMPSFiles/DATA_EMPS.mat` and `DATA_EMPS_PULSES.mat`
  exist. The archive we used has SHA-256
  `f0e575c2aba2cb1e236516eefb17674b7e1e4a28de6bfcdc5b5ad68193ef9f59`.
* Silverbox (Wigren and Schoukens, European Control Conference 2013): file `SNLS80mV.mat` from
  https://www.nonlinearbenchmark.org/benchmarks/silverbox goes to
  `mssp/data_ext/silverbox/SilverboxFiles/`.
* KUKA KR300 R2500 industrial robot (Weigand, Goetz, Ulmen and Ruskowski, 6th Workshop on
  Nonlinear System Identification Benchmarks, 2022): download
  `Robot_Identification_Benchmark_With_Raw_Data.rar` from https://doi.org/10.26204/data/5 (also
  linked from https://www.nonlinearbenchmark.org) and extract its raw recordings so that
  `mssp/data_ext/robot/raw/raw_data/recording_*.mat` exist (12 files).
* Motion-tracked records of Schmidt and Lipson (Science, 2009) go to
  `wfsel_core/data/invar_datasets/` under the file names used in `real_mech.py`.

## Citation

```
@article{ferdaus2026derivative,
  title   = {Derivative-free sparse identification of mechanical systems from position measurements},
  author  = {Ferdaus, Md Meftahul and Ioup, Elias and Abdelguerfi, Mahdi},
  journal = {Mechanical Systems and Signal Processing},
  note    = {Under review},
  year    = {2026}
}
```

## License

MIT, see `LICENSE`.
