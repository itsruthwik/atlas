# The ATLAS flow with NL-DPE in one folder

This folder runs the ATLAS flow on one example: the MLP 96 → 160 → 48 → 10 on NL-DPE crossbars of 128 × 64, with
the Catapult backend. `input/` holds all that the flow gets from you. `output/` holds the generated HLS C++ and RTL.

## Run it

```
./run.sh                  # the whole flow
./run.sh --new-inputs     # make the model and the testbench data in input/ again, then the flow
```

`run.sh` starts `run.py` with atlas's Python (`atlas/.venv`). You can also start it directly:
`../../../.venv/bin/python run.py`. `run.py` gives `input/config.yml` to ATLAS's driver in the same way as for
`tensor_slice`: `run_atlas_flow.py --config <config> --no-vtr`. The driver does these steps:

1. convert, with the NL-DPE passes
2. write
3. gemm-ip-gen, with the target `nldpe`
4. Catapult: C simulation, synthesis and the SCVerify cosim

Then `run.py` writes `output/`, prints the summary and lists each file of the run with its folder. The full output
of the run is in `out/atlas.log`.

## The folders

| path | content |
|---|---|
| `input/config.yml` | the ATLAS config: `Target: nldpe`, `Rows: 128`, `Cols: 64`, the backend, the strategy |
| `input/model.keras` | the workload: a bias-free MLP with seeded 8-bit weights |
| `input/tb_input.npy`, `input/tb_output.npy` | the 8 test inputs and the oracle's outputs for them |
| `output/hls/` | the HLS C++: `myproject.cpp`, `myproject.h`, `parameters.h`, `defines.h`, `gemm_ip_combined.h` (the dispatch), and one header for each GEMM, `gemm_<R>x<C>_<K>_<N>_w<WSET>.h`: the `ccore` class with our C++ model and the black box of the core `gemm_<R>x<C>_<K>_<N>` |
| `output/rtl/myproject_sim.v` | the complete design for simulation, in one file |
| `output/rtl/myproject_vtr.v` | the complete design for VTR, in one file: `dpe` is a black box |
| `output/rtl/weights/` | the preload files that `myproject_sim.v` reads: `w<WSET>_<v>_<h>.hex` |
| `output/summary.txt` | what ran and each check |
| `out/` | not in git: the raw project of the last run, its reports and logs |

`output/` is in git, so `run.py` writes the paths of this folder in it relative to the folder. For example, a GEMM
header names its core as `out/project/gemm_pkg/rtl_sim/<core>.v`; the run itself gives Catapult the absolute path.

## The RTL

Each of the two RTL files holds these parts, in order:

1. Catapult's library modules (`ccs_*`) and Catapult's RTL (`myproject` and its stages).
2. One core for each GEMM shape, `gemm_<R>x<C>_<K>_<N>`. A core is a wrapper around `gemm_top`; gemm-ip-gen
   makes it from R, C, K and N only. Catapult writes each GEMM's instance with three parameters:
   - `M`: the rows of one model input
   - `MODE`: 0 identity, 1 relu
   - `WSET`: the GEMM's index in the model, 0 for the first
3. `gemm_top` and `dpe` from `nl-dpe-fpl/rtl/`, byte for byte: `rtl/sim/` for the simulation file, `rtl/vtr/` for
   the VTR file.

The simulation core preloads each crossbar from `weights/w<WSET>_<v>_<h>.hex`, so run a simulator of
`myproject_sim.v` in `output/rtl/`. The VTR core has no preload. For a VTR build, use the arch
`dse/vtr/arch/nl_dpe_128x64_auto.xml`, and make sure VPR counts the crossbars of the summary.

## The checks in the summary

| line | check |
|---|---|
| `IP copies` | the copies of `gemm_top` and `dpe` in the IP package are equal to `rtl/` byte for byte |
| `csim` | the HLS C++, with our C++ model in each GEMM, gives the oracle's outputs |
| `SCVerify` | the RTL gives the C++ outputs, frame by frame: Questa simulates Catapult's RTL, the cores, `gemm_top` and `dpe_nldpe` from `rtl/sim/` |
| `Catapult` | the core instances in Catapult's RTL, with their parameters |

## Machines

- **With Catapult** (`en4230429l`): the full flow, about 5 minutes. `run.py` finds Catapult by `MGC_HOME`, by the
  install path of `en4230429l`, or by `PATH`. Questa must be on `PATH` for the cosim.
- **Without Catapult**: `run.py` prints `[ERROR] No Catapult backend found on this machine`, and the driver stops
  after gemm-ip-gen. `run.py` does not change `output/`, so `output/` always holds one complete Catapult run. It lists
  the files of this run in `out/project` (the HLS C++, the IP package) and writes the summary to `out/summary.txt`.
  The exit status is 1.

Our IP's sources are `nl-dpe-fpl/rtl/` (`gemm_top`, `dpe`) and gemm-ip-gen's `src/targets/nldpe/` (the cores, the
C++ model, the package). If a run does not write a file of an older run, `run.py` names it and does not remove it.
