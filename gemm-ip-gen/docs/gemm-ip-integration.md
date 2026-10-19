# hls4ml-Native GEMM IP Integration

`gemm-ip-gen` generates Catapult GEMM hardblock packages for hls4ml. The public
interface is not a standalone AXI `Stream_t` wrapper. The generated wrapper
is hls4ml-native and is intended to be included through `GEMM_IP_HEADER`.

## Generated Package Format

For a package named `gemm_8x8x8`, the generator emits:

- `gemm_8x8x8_core.v`: tensor-slice GEMM RTL hardblock (structural core only,
  one source of truth for simulation and synthesis)
- `gemm_8x8x8_gemm_ip.h`: hls4ml-native C++ wrapper and blackbox binding
- `gemm_8x8x8_inst.cpp`: standalone Catapult top used for package synthesis
- `gemm_8x8x8_tb.cpp`: standalone C-simulation testbench
- `nnet_types.h`: minimal local test types for standalone package validation
- `run_catapult.tcl`: Catapult synthesis script for the standalone package

When generating multiple packages, the output root also contains:

- `gemm_ip_combined.h`: shape dispatch wrapper used by hls4ml
- `integration_manifest.json`: RTL manifest for downstream integration
- `catapult_gemm_blackboxes.tcl`: Catapult file-add helper for generated RTL cores

## Public API

Each package is generated for one of two flows. A weight-stationary package
(weights baked into the core ROM) emits the `_const_weights` variants; a
two-stream package (runtime B operand) emits `_stream_buffered_b`, `_stream` and
`_array`. All entries are templates in `namespace nnet`:

```cpp
// Weight-stationary: A rows streamed, weights resident in the core.
template <class a_beat_T, class bias_T, class res_T, typename CONFIG_T, bool HAS_BIAS = true>
void <name>_gemm_ip_stream_const_weights(
    ac_channel<a_beat_T> &a_stream,
    bias_T *biases,
    ac_channel<res_T> &res_stream
);

// Weight-stationary, array in / array out (io_parallel).
template <class a_beat_T, class bias_T, class res_T, typename CONFIG_T, bool HAS_BIAS = true>
void <name>_gemm_ip_array_const_weights(
    a_beat_T a_rows[CONFIG_T::gemm_m],
    bias_T *biases,
    res_T results[CONFIG_T::gemm_m]
);

// Two-stream: A rows streamed, N weight columns passed as an array.
template <class a_beat_T, class b_beat_T, class bias_T, class res_T, typename CONFIG_T, bool HAS_BIAS = true>
void <name>_gemm_ip_stream_buffered_b(
    ac_channel<a_beat_T> &a_stream,
    b_beat_T weight_cols[CONFIG_T::gemm_n],
    bias_T *biases,
    ac_channel<res_T> &res_stream
);

// Two-operand shims (no bias): the stream form reads the N weight columns from
// a channel, then runs the buffered-B worker above with HAS_BIAS=false.
template <class a_beat_T, class b_beat_T, class res_T, typename CONFIG_T>
void <name>_gemm_ip_stream(
    ac_channel<a_beat_T> &a_stream,
    ac_channel<b_beat_T> &b_stream,
    ac_channel<res_T> &res_stream
);

// Array in / array out — the einsum / attention interface.
template <class a_beat_T, class b_beat_T, class res_T, typename CONFIG_T>
void <name>_gemm_ip_array(
    a_beat_T a_rows[CONFIG_T::gemm_m],
    b_beat_T weight_cols[CONFIG_T::gemm_n],
    res_T results[CONFIG_T::gemm_m]
);
```

When several packages are generated together, the combined header provides the
shape-dispatching versions (`nnet::gemm_stream`, `nnet::gemm_array`,
`nnet::gemm_stream_const_weights`, `nnet::gemm_array_const_weights`,
`nnet::gemm_ip_stream_buffered_b`), plus `nnet::gemm_ip_stream_sim` — a
convenience entry that takes flat `weights[n_in * n_out]` / `biases[n_out]` in
hls4ml dense-layer form and builds the beat arrays itself.

## Stream Contract

The wrapper processes one GEMM frame per call: M rows of A against the N weight
columns, producing M result rows. (`n_frames > 1` packages feed several frames
in one call — simulation only, see `wrapper_timing_model.md`.)

Under synthesis (`__SYNTHESIS__ && BLACKBOX_FLOW`) the stream entries are
free-running single-cycle blocks, so consecutive frames overlap at the feed
period (see `wrapper_run_loop.md`); the csim path and the array entry keep the
one-frame-per-call loop.

- `a_stream` carries `M` beats, one K-wide activation/im2col row per beat.
  Each logical row is read from the source exactly **once**.
- `weight_cols` holds `N` K-wide transposed weight columns.
- `res_stream` receives `M` beats, one N-wide result row per beat.

How those beats reach the blackbox depends on the legalized ReuseFactor
(`k_spatial` parallel K chunks, `passes = ceil(k_chunks / k_spatial)`):

- *Chunked* (`k_spatial == 1`, `passes == k_chunks`): the feed makes
  `k_chunks` passes of `max(M,N)` beats. On pass 0 each A row is read and its
  later passes are pre-packed into `a_replay[passes-1][M]` for replay on
  subsequent passes. B columns are re-packed from `weight_cols` every pass.
- *Full-K* (`k_spatial == k_chunks`, `passes == 1`): a single `max(M,N)`-beat
  pass; each beat carries one A row / B column with **all** K chunks packed
  into a widened `64 * k_spatial`-bit word. No replay storage.
- Any legal ReuseFactor in between uses the same replay mechanism as
  Chunked, just with `k_spatial` K chunks packed per beat instead of one.

See `rtl_contract.md` for the exact wire-level layout.

Static checks enforce:

- `CONFIG_T::gemm_m` and `CONFIG_T::gemm_n` match the package
- `a_beat_T::size == CONFIG_T::gemm_k`
- `b_beat_T::size == CONFIG_T::gemm_k`
- `res_T::size == CONFIG_T::gemm_n`
- `CONFIG_T::transpose_weights == true`

`transpose_weights == true` is interpreted as: the producer side is responsible
for presenting blackbox-ready per-`kk` weight beats. The generated wrapper does
not do row-major-to-column-beat reshaping.

## Wrapper Structure

The generated wrapper is a single merged loop, not separate feed and drain
phases:

1. `RUN` / `RUN_ARRAY`: II=1 pipelined loop, one iteration per core cycle. Each
   iteration decodes its position within the frame (`p = step % period`), packs
   the A/B operand words when `p < total_beats`, issues exactly one
   `gemm.run()` call, and polls `out_valid`.
2. Output capture (inside `RUN`): on each `out_valid`, the core's finished
   `out_width`-bit result lanes are unpacked into the result type. Requantization
   and the baked compile-time bias both live in the core (see `rtl_contract.md`,
   "Requantization and Bias").
3. At the final logical M row, the structural core pulses `op[1]`
   (`drain_stop`) to abort the unused masked rows in the hardblock's physical
   8-row burst. `pe_reset` and `final_mat_mul_size` are tied off in the
   wrapper instantiation (the slice never acts on them); `rst` is the only
   recovery path. K- and N-fold wrappers therefore need no padded drain
   calls. Fold-M retains a flush hook that is currently zero-trip because its
   core M is tile-aligned.

Because capture is polled from step 0, rows are collected as they emerge —
including while later beats of the same frame are still being fed.
`wrapper_run_loop.md` has the cycle-by-cycle anatomy and timing diagrams;
`wrapper_timing_model.md` has the latency formulas.

The blackbox binding uses:

```cpp
ac_blackbox()
    .entity("<name>_core")
    .verilog_files("<name>_core.v")
    .outputs("c_row out_valid out_last")
    .area(2048.0)
    .delay(<clock-derived>)
    .latency(1)
    .init_delay(1)
    .start_name("en")
    .has_state(true);
```

The true tensor-slice latency is represented by the explicit wrapper call
budget, not by declaring the full hardblock latency to Catapult. Declaring the
full RTL latency makes Catapult schedule excessive pipeline depth around the
blackbox.

## Verification Expectations

For each generated package:

1. Standalone RTL simulation via iverilog passes for all DEFAULT_CASES (10 configs,
   sequential + back-to-back).
2. Standalone Catapult synthesis completes using `run_catapult.tcl`
   (`-RESET_KIND sync`, VTR-ready RTL).
3. SCVerify RTL vs C++ co-simulation passes (0 comparison errors) — the C++
   simulation model and the structural Verilog core produce identical output.
4. The Verilog core is structural only: both simulation and synthesis
   instantiate the same `tensor_slice_int8_atlas` black-box slices
   (`(* blackbox *)` on the module definition, so yosys/parmys discards the
   body for VTR). The model ships once per package root, added via
   `gemm_ip_sources.tcl`. Quantization is symmetric only.
