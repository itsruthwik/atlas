# sop4 target — GEMM on 4-product dot-product blocks

The sop4 target turns one GEMM layer into a grid of `int_sop_accum_4` hard blocks
plus a generated wrapper, for Catapult. The block (`rtl_static/`, provenance in
`SOP4_SOURCE.txt`) is a model of the Agilex VP-DSP 9x9 sum-of-4 mode with the
accumulator / chainout-adder layer:

```
result = ax*ay + bx*by + cx*cy + dx*dy + chainin + (accumulate ? result_prev : 0)
chainout = result
```

The block is vendored verbatim and never edited here; everything below is the
wrapper's. It drives the block with L1 = 0 (operand latency 3) and
`chainin_byp = 1` (`chainin` registered only by the output register), x operands =
activations, y operands = weights, each extended to 9 bits by the layer's
signedness. `chainin` is driven only by the previous block's `chainout`: on a DSP
fabric it has no general routing, only the cascade direct, so the chain head's
`chainin` is left unconnected (tied to 0 in simulation). Only the low 32 bits of
the tail's result are used.

## Knobs

Per GEMM layer, in the ATLAS config (hls4ml's `ReuseFactor` is ignored; tensor_slice
and mvau knobs are rejected):

```python
'ATLASConfig': {
    'Model': {'Backend': 'catapult', 'Target': 'sop4'},
    'LayerName': {'fc': {'KFold': 8, 'NFold': 1}},
},
```

- K is cut into `ceil(K/4)` chunks (one block's 4 products). `KFold` is the number
  of K passes; each output lane is a chain of `ks = ceil(chunks / KFold)` blocks.
  Legal `1..ceil(K/4)`.
- N is cut into output lanes. `NFold` is the number of output groups;
  `ns = ceil(N / NFold)` lanes are built. Legal `1..N`.
- Blocks = `ks * ns`. A request that does not divide evenly legalizes to the
  nearest achievable pass count with a warning, and pads.

## Timing

A row is replayed over `kp * np` passes (`kp`, `np` the effective K / N pass
counts), one per cycle, output groups outer and K passes inner, and rows issue
back to back.

- **Weight-stationary frame interval:** `II = M * kp * np`.
- **First-result latency:** about `kp*np + 3 + (ks - 1) + 1` cycles. A chain hop
  costs one cycle (bypassed `chainin`), so block `c` is skewed by `c` cycles.
- **Runtime B** (attention `QK^T`, `attention x V`, both operands at run time):
  B is written into a two-bank register store, one whole column (column-major) or
  row (row-major) per cycle, with no stalls. The next frame's B loads while the
  current frame computes, so `II = max(M * kp * np, B load + 2)` with
  `B load = N` beats column-major or `K` beats row-major.

## Datapath

- **Lanes and chains:** every lane shares the activations. Block `c` of a lane
  takes K chunk `kp*ks + c`. Upstream blocks zero their accumulator every cycle;
  the chain tail accumulates over the K passes. The lane's bias is added to the
  tail's result in the wrapper, in the same stage as the requant.
- **Weights:** baked weights live in one ROM, `kp*np` words deep, one word per
  pass holding every lane's every block's 4 weights (`ns*ks*32` bits). It is read
  at a registered address, the form VTR's parmys maps to a clocked memory. A
  single-pass layer needs no ROM: its word is a constant. The runtime-B store has
  the same word layout, two banks of registers (`2*kp*np*ns*ks*32` bits), sized
  for attention-scale operands.
- **Output:** the block has no valid or done outputs, so the wrapper times the
  tail result with its own delay line, adds the bias, then requantizes: a floor
  shift of the int32 sum, then wrap to W (at most 32). `RND` output is reproduced by folding
  the rounding constant into the bias.
- **Clock and reset:** the block has no clock enable, so it runs on a glitch-free
  gated clock (`en` sampled on the falling edge), the cmvu pattern. Reset is
  synchronous.

## Limits

These are rejected at package time with the layer named:
- int8 operand codes (signed or unsigned)
- output width up to 32 bits (the accumulator is int32)
- output rounding `RND` or `TRN`, and overflow `WRAP` only
- stream interface only

## Tests

- `python -m targets.sop4.run_rtl_tests [--en-gaps | --backpressure]` runs Icarus
  and VCS over folds, tails and runtime B (single and multi-call).
- `python -m targets.sop4.run_catapult_tests` is the SCVerify acceptance matrix.
- `tests/test_sop4.py` covers geometry, RTL structure, packaging, the registry,
  Icarus runs and the C++ model.
