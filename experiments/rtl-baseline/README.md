# rtl-baseline

Hand-written RTL baselines for the RF 1 runs of three models, one design per GEMM target (sop4, cmvu,
tensor_slice). Each uses the GEMM cores that gemm-ip-gen generates for its target and has the same
top-level ports as the HLS design; the dataflow top, stages, buffering, activation, softmax and glue are
written by hand. Every design is checked bit-exact against the same golden as the HLS flows
(`experiments/benchmarks/<model>/golden/`).

```
rtl-baseline/
├── run_rtl.py      simulate and place-and-route every design
├── benchmarks/     <model>/<arch>/: rtl/, tb/ (tb.v, run_sim.py), impl/run_vtr.py, README.md
├── common/         shared hard-block models: int_sop_accum_4 (sop4), cmvu_* (cmvu), tensor_slice_int8_atlas.v
├── tools/          tb_data.py (testbench vectors from the golden), metrics.py (latency from the sim VCD)
└── runs/           outputs (created on first run)
```

## Designs

| model | arch | HLS flow it is the baseline for |
|---|---|---|
| mlp, cnn, transformer | sop4 | `catapult-sop4` |
| mlp, cnn, transformer | cmvu | `catapult-cmvu` |
| mlp, cnn, transformer | tensor_slice | `catapult-gemm` |

Models as in `experiments/README.md`. Each design's `README.md` describes its structure.

## Method

- **Simulation** (`tb/run_sim.py`): 64 frames from the golden, every output beat compared bit-exact (full bus)
  in three runs: random input stalls with random output backpressure; the same plus a long output
  backpressure stretch (not on transformer/tensor_slice); a stall-free performance run. Latency, interval and batch cycles come from the
  performance run with the same VCD functions the HLS flow uses for cosim (`tools/metrics.py`).
- **VTR**: the same method as `experiments/run_rf1.py`: one full flow on the design's fabric (`vtr/`), then
  VPR only on the same netlist for placement seeds 2, 3 and 4 (`vtr_seed<N>/`). Hard blocks are mapped
  through the blackbox stubs in `common/`.

## Requirements

See the root [`README`](../../README.md) for the tool versions and setup (`make setup`, `make vtr`).

- Python env: the repo `.venv`.
- A Verilog simulator on `PATH`: Vivado `xvlog`/`xelab`/`xsim` (sop4, cmvu designs) and Icarus Verilog
  `iverilog`/`vvp` (tensor_slice designs).
- VTR: `VTR_ROOT` set to the VTR checkout that `make vtr` builds (`vtr/vtr-verilog-to-routing`; the make
  targets default to it), or pass `--no-vtr`.

## Run

From the repo root, through the make target:

```bash
make table3-rtl     # all 9 designs, simulation + VTR (Table 3); JOBS=N in parallel (default 4)
```

To select designs, call the runner directly, with `.venv` activated and `VTR_ROOT` set:

```bash
python experiments/rtl-baseline/run_rtl.py                       # all 9, simulation + VTR
python experiments/rtl-baseline/run_rtl.py --no-vtr --jobs 9     # simulation only
python experiments/rtl-baseline/run_rtl.py --models mlp --archs cmvu
python experiments/rtl-baseline/benchmarks/mlp/cmvu/tb/run_sim.py --mode perf   # one design, one run
```

Outputs: `runs/<model>/<arch>/results.json` (`verification`, `sim`, `vtr`, `vtr_seeds`), the log `run.log`,
simulation builds under `sim/`, VTR runs under `vtr/` and `vtr_seed<N>/`.
