# experiments

RF 1 benchmarks for ATLAS: seven HGQ2 designs, each run through the hls4ml baseline and every GEMM IP
target, on Catapult and Vitis, plus three case-study sweeps. Every run is checked bit-exact:
csim == cosim == stored golden.

```
experiments/
├── run_rf1.py      run all RF 1 experiments
├── run_sweeps.py   run the case-study sweeps (see Sweeps)
├── benchmarks/     one dir per design: <d>_catapult.py, <d>_vitis.py, golden/
├── rtl-baseline/   hand-written RTL designs for the full models
├── tools/          atlas_example.py (shared runner), golden.py (golden writer), vtr_seeds.py (VTR + seeds)
└── runs/           run outputs (created on first run)
```

## Designs

| design | model |
|---|---|
| fc | Dense 64 -> 16 |
| conv1d | Conv1D 16 filters, kernel 2; input (48, 16) |
| conv2d | Conv2D 16 filters, 3x3; input (10, 10, 8) |
| mlp | 64 -> 32 -> 16 -> 8 |
| cnn | conv 3x3 x2, LeakyReLU, global avg pool, dense 8 -> 6; input (12, 12, 4) |
| attention | single-head attention, L = 12, D = 24 |
| transformer | encoder block, L = 16, D = 16, 2 heads, FFN 16 -> 32 -> 16 |

8-bit operands everywhere; clock 2 ns; RF 1 (KFold = NFold = 1 on every GEMM; tensor_slice folds M).

## Flows

| flow | script | target |
|---|---|---|
| catapult | `_catapult.py` | hls4ml baseline |
| catapult-gemm | `_catapult.py` | tensor_slice |
| catapult-cmvu, -cmvu-v2, -cmvu-v3 | `_catapult.py` | cmvu 4x8, 8x8, 16x8 |
| catapult-sop4 | `_catapult.py` | sop4 |
| vitis | `_vitis.py` | hls4ml baseline (Vivado impl) |
| vitis-gemm | `_vitis.py` | mvau (Vivado impl) |

Inter-layer FIFOs are sized from simulation by default (`--no-fifo-auto` to disable). `run_rf1.py` places
and routes each Catapult run with VTR on its fabric (the baseline on the sop4 base fabric): one full flow,
then VPR on the same netlist for placement seeds 2, 3 and 4 (`--seeds`). Results go to the project's
`results.json` (`vtr_by_arch`, `vtr_by_arch_seeds`); the reported numbers are the seed mean.

## Requirements

- Python env: the repo `.venv` (Keras 3 / HGQ2, the `hls4ml-gemm` submodule).
- Catapult HLS and Questa (`vsim`, `wlf2vcd`) on `PATH` for the Catapult flows; Vitis HLS and Vivado 2024.1 for the Vitis flows.
- VTR: set `VTR_ROOT` to a VTR checkout (with its `.venv` and `vtr_flow/`), or pass `--no-vtr`.
- If `hls_model.compile()` fails with a `GLIBCXX` error, put your HLS tool's gcc runtime first on
  `LD_LIBRARY_PATH`.

## Run

From the repo root:

```bash
.venv/bin/python experiments/run_rf1.py                                  # all 7 x 8 runs, with VTR
.venv/bin/python experiments/run_rf1.py --designs fc --flows catapult-cmvu --jobs 4
.venv/bin/python -m experiments.benchmarks.fc.fc_catapult --flow catapult-cmvu   # one run
.venv/bin/python -m experiments.benchmarks.fc.fc_catapult --help
```

Outputs: `runs/<design>/prj_<flow>/` (VTR in `vtr_<fabric>/`, `vtr_<fabric>_seed<N>/`), logs
`runs/<design>/<flow>.log`. A direct `python -m` run stops after cosim; VTR runs only from `run_rf1.py`.

## Sweeps

`run_sweeps.py <sweep>` runs one benchmark design over a set of points, with the same verification as the
RF 1 runs and, on the MVE fabrics, the same VTR flow and seeds.

| sweep | design | points | targets |
|---|---|---|---|
| mve_shape | `gemm`, M 16, K x N = 512: K 4, 8, 16, 32, 64, 128 | 6 per target | cmvu, cmvu_v2, cmvu_v3 (MVE-4, -8, -16) |
| mve_fold | `gemm`, 16 x 128 x 64, ReuseFactor 1, 2, 4, 8, every KFold x NFold split | 10 per target | cmvu, cmvu_v2, cmvu_v3 |
| dsp58_rf | `fc48`, Dense 48 -> 16, ReuseFactor 1, 2, 3, 4, 6 | 5 per target | hls4ml (Latency at RF 1, Resource above), mvau (PE 16, SIMD 48 / RF) |

`gemm` (Catapult) takes its shape from `--set M=.. --set K=.. --set N=..` and has one golden per shape;
its weights, bias and test inputs are seeded random 8-bit values. `fc48` (Vitis) reports, besides
resources and Fmax, how many DSP58s run in the dot-product mode (`dsp58_dot`, from the routed design).

```bash
.venv/bin/python experiments/run_sweeps.py mve_shape --jobs 6
.venv/bin/python experiments/run_sweeps.py mve_fold --targets cmvu --points rf4-k2n2
.venv/bin/python experiments/run_sweeps.py dsp58_rf --jobs 5
.venv/bin/python experiments/run_sweeps.py mve_fold --collect     # CSV only, from finished points
```

Outputs: `runs/sweeps/<sweep>/<target>/<point>/`, logs `<point>.log` next to it, and one
`runs/sweeps/<sweep>.csv` (latency, interval, Fmax, area or Vivado resources, throughput, efficiency).

## Goldens

`benchmarks/<d>/golden/` (`golden/<M>x<K>x<N>/` for `gemm`) holds the expected outputs, written from the HGQ2 model by `tools/golden.py`
(the only place Keras runs). A run stops if its golden is stale; refresh with
`.venv/bin/python experiments/tools/golden.py` (`--check` to report only).
