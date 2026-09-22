# Results — hls4ml Vitis baseline vs. HLS MVAU vs. manual RTL

**2026-09-21 18:05 MST**

Builds: gemm-ip-gen `c7fc6cb`, hls4ml-gemm `e86fefb2`, run from the
`examples_dup/<design>/<design>_vitis.py` scripts (`--flow vitis` for the baseline, `--flow vitis-gemm`
for mvau). Every HLS row is `csim == cosim == Keras` (64 frames) except the mha and transformer mvau rows, which are
`csim == cosim` but differ from Keras on 287/8192 (mha_small), 343/18432 (mha_medium) and 25/16384
(transformer_small, max |err| 2^-6) output values (open: `jojo-track/open/mha-gemm-einsum-lowering-mismatch`). Vivado OOC on
`xcve2802-vsvh1760-2MP-e-S`, 5 ns target; every row meets timing except the mha_medium and transformer_small baselines
(WNS −1.376 / −0.547 ns). Projects: `examples_dup/outputs/vitis/<design>/prj_vitis` and `prj_vitis_gemm`.

Columns: fold = mvau PE/SIMD per GEMM node with `FoldAxis: 'k'` (SIMD = K/RF, PE = N; mha designs
use `FoldAxis: 'n'`, listed in node order query · key · value · QK · aV · attention_output; transformer_small
uses `'n'` except `gemm_ffn2` on `'k'`, listed as ffn1 · ffn2 · QK_h0 · QK_h1 · aV_h0 · aV_h1 · attention_output · key · query · value), baseline
= ReuseFactor; lat = one unloaded inference, first input beat to last output beat; interval =
steady-state cycles per inference. Baseline and mvau rows are HLS post-route results; manual RTL
latency/interval are XSim cycle measurements, while resource and Fmax fields are fresh Vivado post-route
results (a dash means that a manual implementation is still running). Fmax = 1000 /
(5 − WNS); CLB_eq = SLICE/4 + 2·DSP58 + 4·BRAM tile; efficiency = MACs / (CLB_eq × lat_ns) × 1000;
thr-efficiency = MACs / (CLB_eq × interval_ns) × 1000.

| design | MACs | flow | fold PE/SIMD or RF | lat (cyc) | interval (cyc) | LUT | FF | SLICE | DSP58 | BRAM | Fmax (MHz) | CLB_eq | lat (ns) | efficiency | thr-efficiency |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| fc_32x8 | 256 | baseline | RF 2 | 7 | 5 | 1851 | 1956 | 438 | 62 | 0.5 | 232.2 | 235.5 | 30 | 36.06 | 50.48 |
| fc_32x8 | 256 | mvau | 8/16 (RF 2) | 12 | 2 | 1054 | 1874 | 192 | 48 | 0 | 255.2 | 144.0 | 47 | 37.80 | 226.82 |
| fc_32x8 | 256 | manual RTL | 8/16 (RF 2) | 10 | 2 | 851 | 1079 | 138 | 48 | 0 | 254.5 | 130.5 | 39.3 | 49.92 | 249.58 |
| fc_64x16 | 1024 | baseline | RF 4 | 9 | 9 | 3061 | 3816 | 754 | 128 | 0.5 | 204.8 | 446.5 | 44 | 52.17 | 52.17 |
| fc_64x16 | 1024 | mvau | 16/16 (RF 4) | 14 | 4 | 2396 | 4734 | 458 | 96 | 0 | 251.7 | 306.5 | 56 | 60.07 | 210.23 |
| fc_64x16 | 1024 | manual RTL | 16/16 (RF 4) | 11 | 4 | 1924 | 2667 | 285 | 96 | 0 | 251.6 | 263.2 | 43.7 | 88.98 | 244.71 |
| conv1d_small | 3968 | baseline | RF 2 | 284 | 288 | 994 | 1208 | 264 | 32 | 0.5 | 243.0 | 132.0 | 1169 | 25.72 | 25.37 |
| conv1d_small | 3968 | mvau | 8/8 (RF 2) | 74 | 62 | 890 | 1483 | 232 | 24 | 0 | 353.4 | 106.0 | 209 | 178.75 | 213.35 |
| conv1d_small | 3968 | manual RTL | 8/8 (RF 2) | 72 | 62 | 583 | 739 | 104 | 24 | 0 | 383.9 | 74.0 | 187.6 | 285.89 | 332.00 |
| conv1d_large | 24064 | baseline | RF 4 | 522 | 526 | 1942 | 2277 | 492 | 64 | 0.5 | 222.3 | 253.0 | 2348 | 40.51 | 40.20 |
| conv1d_large | 24064 | mvau | 16/8 (RF 4) | 200 | 188 | 1709 | 3212 | 426 | 48 | 0 | 294.8 | 202.5 | 678 | 175.17 | 186.35 |
| conv1d_large | 24064 | manual RTL | 16/8 (RF 4) | 198 | 188 | 1317 | 1836 | 211 | 48 | 0 | 320.3 | 148.8 | 618.2 | 261.71 | 275.63 |
| conv2d_small | 9216 | baseline | RF 2 | 791 | 795 | 1198 | 1447 | 295 | 30 | 0.5 | 215.2 | 135.8 | 3675 | 18.47 | 18.38 |
| conv2d_small | 9216 | mvau | 4/18 (RF 2) | 162 | 142 | 1181 | 2460 | 363 | 24 | 0 | 255.4 | 138.8 | 634 | 104.73 | 119.48 |
| conv2d_small | 9216 | manual RTL | 4/18 (RF 2) | 159 | 146 | 697 | 1294 | 161 | 24 | 0 | 251.8 | 88.2 | 631.5 | 165.36 | 180.08 |
| conv2d_medium | 32400 | baseline | RF 2 | 1120 | 1123 | 1465 | 2137 | 364 | 66 | 0.5 | 204.8 | 225.0 | 5470 | 26.33 | 26.25 |
| conv2d_medium | 32400 | mvau | 6/27 (RF 2) | 239 | 218 | 1715 | 3832 | 529 | 54 | 0 | 201.2 | 240.2 | 1188 | 113.56 | 124.50 |
| conv2d_medium | 32400 | manual RTL | 6/27 (RF 2) | 236 | 222 | 1130 | 2160 | 239 | 54 | 0 | 200.1 | 167.8 | 1179.3 | 163.78 | 174.11 |
| cnn_medium | 32928 | baseline | RF 2 | 997 | 978 | 3450 | 3732 | 849 | 108 | 1.5 | 214.7 | 434.2 | 4643 | 16.33 | 16.65 |
| cnn_medium | 32928 | mvau | 4/18 · 8/18 · 6/4 (RF 2) | 287 | 218 | 3586 | 6000 | 931 | 84 | 0 | 251.7 | 400.8 | 1140 | 72.06 | 94.87 |
| cnn_medium | 32928 | manual RTL | 4/18 · 8/18 · 6/4 (RF 2) | 257 | 222 | 2270 | 3545 | 499 | 84 | 0 | 251.7 | 292.8 | 1021.1 | 110.16 | 127.53 |
| mlp_medium | 2688 | baseline | RF 4 | 25 | 8 | 8644 | 6858 | 2022 | 336 | 1.5 | 204.6 | 1183.5 | 122 | 18.59 | 58.09 |
| mlp_medium | 2688 | mvau | 32/16 · 16/8 · 8/4 (RF 4) | 41 | 4 | 5365 | 9693 | 982 | 256 | 0 | 232.0 | 757.5 | 177 | 20.08 | 205.78 |
| mlp_medium | 2688 | manual RTL | 32/16 · 16/8 · 8/4 (RF 4) | 33 | 4 | 4582 | 7437 | 809 | 256 | 0 | 216.1 | 714.2 | 152.7 | 24.64 | 203.29 |
| mha_small | 10240 | baseline | RF 2 | 147 | 69 | 37416 | 36115 | 8626 | 92 | 4.5 | 200.0 | 2358.5 | 735 | 5.91 | 12.59 |
| mha_small | 10240 | mvau | 4/16 · 8/8 · 8/16 · 8/16 · 8/16 · 8/16 (RF 2) | 94 | 28 | 7602 | 15821 | 1883 | 244 | 2.5 | 218.3 | 968.8 | 431 | 24.55 | 82.43 |
| mha_small | 10240 | manual RTL | 4/16 · 8/8 · 8/16 · 8/16 · 8/16 · 8/16 (RF 2) | 81 | 16.5 | 6568 | 14672 | 1708 | 248 | 0 | 252.1 | 923.0 | 321.2 | 34.54 | 169.54 |
| transformer_small | 40960 | baseline | RF 2 | 857 | 411 | 475917 | 181999 | 64111 | 121 | 17.5 | 180.3 | 16339.8 | 4754 | 0.53 | 1.10 |
| transformer_small | 40960 | mvau | 16/16 · 16/16 · 8/8 · 8/8 · 4/16 · 4/16 · 8/16 · 8/16 · 8/16 · 8/16 (RF 2) | 198 | 60 | 17234 | 34437 | 4027 | 512 | 6.5 | 217.3 | 2056.8 | 911 | 21.86 | 72.12 |
| mha_medium | 34560 | baseline | RF 4 | 303 | 128 | 28003 | 66677 | 9211 | 255 | 22.5 | 156.8 | 2902.8 | 1932 | 6.16 | 14.59 |
| mha_medium | 34560 | mvau | 3/24 · 6/12 · 6/24 · 6/24 · 6/24 · 6/24 (RF 4) | 170 | 82 | 11752 | 28118 | 3889 | 243 | 2.5 | 200.1 | 1468.2 | 850 | 27.70 | 57.43 |
| mha_medium | 34560 | manual RTL | 3/24 · 6/12 · 6/24 · 6/24 · 6/24 · 6/24 (RF 4) | 147 | 48.5 | 11270 | 24000 | 3416 | 252 | 0 | 200.1 | 1358.0 | 734.7 | 34.64 | 104.99 |

Configuration notes:
- One ReuseFactor per design for both flows: fc_32x8 2, fc_64x16 4, conv1d_small 2, conv1d_large 4,
  conv2d_small 2, conv2d_medium 2, cnn_medium 2, mlp_medium 4, mha_small 2, mha_medium 4, transformer_small 2. fc_64x16 uses RF 4 on Vitis
  (its Catapult script uses RF 2): at RF 2 the K fold leaves a 32-wide SIMD (11-DSP58 cascade) that caps
  Fmax at 200 MHz, while RF 4 halves the DSPs and reaches 252 MHz.
- transformer_small: only `gemm_ffn2` (K = 32) folds K — its N fold would be an 11-DSP58 cascade per PE
  (two cascade segments, ~200 MHz cap); the K = 16 GEMMs gain nothing from a K fold and the two-operand
  QK/aV nodes stay on N (K = 8 would fold to SIMD 4 and waste DSP lanes). Its baseline is the 2026-09-20 run.
- conv designs pin the im2col node to ReuseFactor 1 (II = 1 shift/emit loop) in the mvau config.
- mvau glue uses flushable pipelines (gemm-ip-gen 71a8620), so frame 0's last row is not held until the
  next frame arrives; latency is measured with frames streaming back to back.
- Manual RTL rows are bit-exact under 64-frame hostile-stall XSim testing against their specified oracle;
  mha uses the frozen MVAU oracle. Latency and interval are simulation measurements; resources and Fmax
  are Vivado 2024.1 post-route OOC results on the same 5 ns constraint.
