# experiments

RF 1 benchmarks for ATLAS: seven HGQ2 designs, each run through the hls4ml baseline and every GEMM IP
target, on Catapult and Vitis. Every run is checked bit-exact: csim == cosim == stored golden.

```
experiments/
├── run_rf1.py      run all RF 1 experiments
├── benchmarks/     one dir per design: <d>_catapult.py, <d>_vitis.py, golden/
├── tools/          atlas_example.py (shared runner), golden.py (golden writer)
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

See the root [`README`](../README.md) for the tool versions and setup (`make setup`, `make vtr`).

- Python env: the repo `.venv` (Keras 3 / HGQ2, `hls4ml-gemm/`).
- Catapult HLS and Questa (`vsim`, `wlf2vcd`) on `PATH` for the Catapult flows; Vitis HLS and Vivado 2024.1 for the Vitis flows.
- VTR: `VTR_ROOT` set to the VTR checkout that `make vtr` builds (`vtr/vtr-verilog-to-routing`; the make
  targets default to it), or pass `--no-vtr`.
- If `hls_model.compile()` fails with a `GLIBCXX` error, put your HLS tool's gcc runtime first on
  `LD_LIBRARY_PATH`.

## Run

From the repo root, through the make targets:

```bash
make smoke          # fc on catapult-cmvu, then the mlp/sop4 RTL baseline
make fig5           # fc, conv1d, conv2d, attention on all 8 flows (Figure 5)
make table3-hls     # mlp, cnn, transformer on all 8 flows (Table 3)
```

`JOBS=N` sets how many runs go in parallel (default 4). To select designs or flows, call the runner
directly, with `.venv` activated and `VTR_ROOT` set:

```bash
python experiments/run_rf1.py                                  # all 7 x 8 runs, with VTR
python experiments/run_rf1.py --designs fc --flows catapult-cmvu --jobs 4
python experiments/run_rf1.py --dry-run                        # list the runs only
python -m experiments.benchmarks.fc.fc_catapult --flow catapult-cmvu   # one run
python -m experiments.benchmarks.fc.fc_catapult --help
```

Outputs: `runs/<design>/prj_<flow>/` (VTR in `vtr_<fabric>/`, `vtr_<fabric>_seed<N>/`), logs
`runs/<design>/<flow>.log`. A direct `python -m` run stops after cosim; VTR runs only from `run_rf1.py`.

## Goldens

`benchmarks/<d>/golden/` holds the expected outputs, written from the HGQ2 model by `tools/golden.py`
(the only place Keras runs). A run stops if its golden is stale; refresh with
`python experiments/tools/golden.py` (`--check` to report only).
