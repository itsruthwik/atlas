# Hardblocks Without the Hard Work: A Retargetable Compilation Framework for DL-Optimized FPGAs

ATLAS compiles a Keras / HGQ2 model into an FPGA design that uses in-fabric GEMM
hardblocks — no hand-written RTL, no manual hardblock instantiation.

<p align="center">
  <img src="docs/img/atlas-flow.png" alt="ATLAS flow: Keras model to hls4ml-GEMM frontend and GEMM IP generator backend, feeding an HLS tool and implementation" width="420"/>
</p>

The frontend emits HLS C with GEMM IP calls plus a specification for every GEMM; the
backend turns those specifications into hardblock IP and scheduling metadata. Both feed
a standard HLS tool (Catapult/Vitis) and then implementation (VTR/Vivado).

The frontend and backend meet at a GEMM specification — `(M, N, K)`, precisions, interface
(`io_stream` | `io_parallel`) and input mode (weight-stationary | dual-dynamic).
The frontend is independent of the hardblock; the backend is independent of the model.

## Layout

| Path | Contents |
|---|---|
| [`hls4ml-gemm/`](hls4ml-gemm/) | hls4ml with the GEMM-IP passes, templates and writers (Catapult and Vitis backends) |
| [`gemm-ip-gen/`](gemm-ip-gen/) | GEMM core generator: Verilog cores, wrappers, C++ behavioural model, integration manifest |
| [`HGQ2/`](HGQ2/) | the HGQ2 quantization library used by the frontend |
| [`vtr/`](vtr/) | VTR architecture XMLs (one fabric per hardblock), the SDC, `run_vtr.py`, and VTR itself as a submodule (`vtr/vtr-verilog-to-routing`) |
| [`experiments/`](experiments/) | the paper's benchmarks (seven designs x eight flows) with goldens and the batch runner `run_rf1.py` ([`README`](experiments/README.md)) |

## Requirements

- Linux x86-64 (RHEL 8 or compatible), no GPU.
- CPython 3.10, 3.11 or 3.12; GCC/G++ with C++17, CMake, Bison, Flex and `git` (to build VTR).
- Siemens Catapult HLS 2026.1 with Questa (`catapult`, `vsim`, `wlf2vcd` on `PATH`) for the Catapult flows.
- AMD Vitis HLS and Vivado 2024.1 with Versal XCVE2802 device support, for the Vitis flows and for
  simulating the sop4 and cmvu RTL baselines (`xvlog`/`xelab`/`xsim`).
- Icarus Verilog 12.0 or later (`iverilog`, `vvp` on `PATH`).

The EDA tools and their licenses come from your shell. If a run fails with a `GLIBCXX` error, put the
HLS tool's gcc runtime first on `LD_LIBRARY_PATH`.

## Setup

```bash
cd atlas                # the artifact root
make setup              # Python environment in .venv
make vtr                # fetch and build VTR in vtr/vtr-verilog-to-routing
source .venv/bin/activate
export VTR_ROOT=$PWD/vtr/vtr-verilog-to-routing
```

`make setup` uses `python3`; pass `PYTHON=python3.12` to choose another interpreter (same for `make vtr`).
Third-party Python packages are pinned in [`constraints.txt`](constraints.txt).
`make vtr` needs network access to GitHub and uses all cores (`VTR_JOBS=N` to limit).

## Running the paper's experiments

Each target runs from the artifact root. Every run is checked bit-exact against a stored golden
(csim == RTL simulation == golden), then placed and routed with VTR: one full flow, then VPR on the same
netlist for placement seeds 2, 3 and 4.

```bash
make smoke          # one layer on one flow, then one RTL baseline: checks the installation
make fig5           # layer-level benchmarks (Figure 5)
make table3-hls     # full models through hls4ml and ATLAS (Table 3)
make table3-rtl     # full models as handwritten RTL (Table 3)
```

`JOBS=N` sets how many runs go in parallel (default 4; each VPR run uses up to 8 threads), e.g.
`make fig5 JOBS=8`. The targets call `experiments/run_rf1.py` and `experiments/rtl-baseline/run_rtl.py`;
run those directly to select designs or flows (`--help`, `--dry-run`).

### Outputs

| Runner | Results | Logs |
|---|---|---|
| `run_rf1.py` | `experiments/runs/<design>/prj_<flow>/results.json` | `experiments/runs/<design>/<flow>.log` |
| `run_rtl.py` | `experiments/rtl-baseline/runs/<model>/<arch>/results.json` | `run.log` next to it |

In `results.json`, the full VTR flow is under `vtr_by_arch` (`vtr` for the RTL baselines) and the
per-seed runs under `vtr_by_arch_seeds` (`vtr_seeds`); each holds the block usage (CLB, memory, DSP,
hardblock counts) and the timing summary (Fmax). Latency and interval in cycles come from RTL simulation
(`sim` for the RTL baselines). The paper reports the mean over the placement seeds.

See [`experiments/README.md`](experiments/README.md) and
[`experiments/rtl-baseline/README.md`](experiments/rtl-baseline/README.md) for the designs, the method
and the remaining options.

## License

Each component carries its own license:

| Component | License |
|---|---|
| [`gemm-ip-gen/`](gemm-ip-gen/) | Apache-2.0 ([`LICENSE`](gemm-ip-gen/LICENSE)); the FINN RTL it includes is BSD-3-Clause ([`NOTICE`](gemm-ip-gen/NOTICE)) |
| [`hls4ml-gemm/`](hls4ml-gemm/) | Apache-2.0 ([`LICENSE`](hls4ml-gemm/LICENSE)) |
| [`HGQ2/`](HGQ2/) | LGPL-3.0 ([`LICENSE`](HGQ2/LICENSE)) |
