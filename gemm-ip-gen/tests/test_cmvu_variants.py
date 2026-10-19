"""The larger cmvu blocks: cmvu_v2 (8 x 8) and cmvu_v3 (16 x 8).

They share the cmvu implementation and differ only in the block's K, so these
tests check what K changes: fold legality, latency, tile and b_in widths, the
wrapper's block parameters, the unpaired column-major runtime-B load, the VTR
stub, the registry -- and Icarus runs of the baked, runtime-B and streaming
paths on each block.
"""
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

_SRC = str(Path(__file__).resolve().parent.parent / "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)
from targets.cmvu import geometry as g  # noqa: E402
from targets.cmvu import golden as gold  # noqa: E402
from targets.cmvu import package as pkg  # noqa: E402
from targets.cmvu import rtl as cmvu_rtl  # noqa: E402

LARGE = ["cmvu_v2", "cmvu_v3"]
ALL = ["cmvu"] + LARGE


def _B(k, n, seed=3):
    return np.random.default_rng(seed).integers(-128, 128, size=(k, n))


def _kp(variant):
    return g.variant(variant)["k_phys"]


# ── variant table / geometry ─────────────────────────────────────────────────

@pytest.mark.parametrize("variant,k_phys,latency,b_in,paired", [
    ("cmvu", 4, 6, 64, True),
    ("cmvu_v2", 8, 7, 64, False),
    ("cmvu_v3", 16, 8, 128, False),
])
def test_variant_shapes(variant, k_phys, latency, b_in, paired):
    v = g.variant(variant)
    assert (v["k_phys"], v["n_phys"], v["latency"], v["b_in_bits"],
            v["paired_load"]) == (k_phys, 8, latency, b_in, paired)


def test_unknown_variant_is_error():
    with pytest.raises(ValueError, match="unknown cmvu variant"):
        g.variant("cmvu_v9")


@pytest.mark.parametrize("variant", ALL)
def test_default_variant_matches_cmvu(variant):
    geo = g.resolve_geometry(4, 64, 16, 2, 1, variant_name=variant)
    kp = _kp(variant)
    assert geo["variant"] == variant
    assert geo["k_phys"] == kp
    assert geo["k_chunks"] == 64 // kp
    assert geo["weight_tile_bits"] == kp * 64
    assert geo["multipliers"] == kp * 8 * geo["blocks"]
    assert geo["a_row_bits"] == geo["k_chunks_pad"] * kp * 8
    assert geo["first_out_latency"] == (
        g.variant(variant)["latency"] + (geo["k_spatial"] - 1)
        + (geo["n_spatial"] - 1))
    if variant == "cmvu":
        assert geo == g.resolve_geometry(4, 64, 16, 2, 1)


@pytest.mark.parametrize("variant", LARGE)
def test_kfold_range_uses_block_k(variant):
    kp = _kp(variant)
    g.resolve_geometry(1, 4 * kp, 8, 4, 1, variant_name=variant)
    with pytest.raises(ValueError, match=f"legal range 1..4 for K={4 * kp} "
                                         f"\\(granule {kp}\\)"):
        g.resolve_geometry(1, 4 * kp, 8, 5, 1, variant_name=variant)


@pytest.mark.parametrize("variant", LARGE)
def test_slot_budget_is_still_eight(variant):
    kp = _kp(variant)
    g.resolve_geometry(1, 8 * kp, 8, 8, 1, variant_name=variant)
    with pytest.raises(ValueError, match="has only 8"):
        g.resolve_geometry(1, 8 * kp, 16, 8, 2, variant_name=variant)


@pytest.mark.parametrize("variant", LARGE)
def test_unpaired_blocks_stage_every_pass_after_the_first(variant):
    kp = _kp(variant)
    geo = g.resolve_geometry(4, 2 * kp, 8, 2, 1, variant_name=variant)
    assert g.col_major_staged_tiles(geo, 0) == 1
    sched = g.runtime_b_load_schedule(2 * kp, 8, geo, False)
    # 8 column beats, then one staged tile drained in kp cycles.
    assert sched == [True] * 8 + [False] * kp


def test_paired_block_stages_nothing_at_two_passes():
    geo = g.resolve_geometry(4, 8, 8, 2, 1)
    assert g.col_major_staged_tiles(geo, 0) == 0


@pytest.mark.parametrize("variant", LARGE)
def test_row_major_drain_scales_with_block_k(variant):
    kp = _kp(variant)
    geo = g.resolve_geometry(4, kp, 16, 1, 2, variant_name=variant)
    assert geo["row_major_drain_cycles"] == kp
    sched = g.runtime_b_load_schedule(kp, 16, geo, True)
    assert sched == [True] * kp + [False] * kp


# ── wrapper RTL ──────────────────────────────────────────────────────────────

@pytest.mark.parametrize("variant", LARGE)
def test_core_sets_block_k_and_b_in_width(variant):
    kp, bw = _kp(variant), g.variant(variant)["b_in_bits"]
    core = cmvu_rtl.generate_core(2, 2 * kp, 8, 2, 1, _B(2 * kp, 8),
                                  variant=variant)
    assert (f"cmvu_mode1 #(.K({kp}), .B_IN_WIDTH({bw}), .CASCADE_EN(1'b0)) "
            "u_blk_r0_c0") in core
    assert f"A_SLICE_W = {kp * 8};" in core
    assert f"L         = {g.variant(variant)['latency']};" in core
    tile_lines = [ln for ln in core.splitlines()
                  if f"= {kp * 64}'h" in ln and "BIAS_WORD" not in ln]
    assert len(tile_lines) == 16  # 8 bank words x both init branches
    assert f".b_in({bw}'d0)" in core


def test_cmvu_core_has_no_block_k_override():
    core = cmvu_rtl.generate_core(2, 8, 8, 2, 1, _B(8, 8))
    assert ".K(" not in core and "B_IN_WIDTH" not in core
    assert core == cmvu_rtl.generate_core(2, 8, 8, 2, 1, _B(8, 8),
                                          variant="cmvu")


@pytest.mark.parametrize("variant", LARGE)
def test_runtime_b_col_major_never_pairs(variant):
    kp = _kp(variant)
    for kf in (1, 2, 3):
        core = cmvu_rtl.generate_core(4, kf * kp, 8, kf, 1, None,
                                      runtime_b=True, variant=variant)
        assert "w_dual_tile(1'b1)" not in core
        assert "KP_ODD" not in core
        if kf > 1:
            assert "wire tgt_pair = 1'b0;" in core
            assert f"reg  [{kp * 64 - 1}:0]" in core   # staged tile store


@pytest.mark.parametrize("variant", LARGE)
def test_runtime_b_row_major_buffers_block_k_rows(variant):
    kp = _kp(variant)
    core = cmvu_rtl.generate_core(4, kp, 16, 1, 2, None, runtime_b=True,
                                  b_row_major=True, variant=variant)
    assert f"buf_row{kp - 1}" in core and f"buf_row{kp}" not in core
    assert f"ld_k     = ld_kt * 32'd{kp} +" in core


# ── VTR stub / package / registry ─────────────────────────────────────────────

@pytest.mark.parametrize("variant", ALL)
def test_vtr_stub_defaults_to_variant_shape(variant):
    stub = pkg.gen_cmvu_mode1_vtr_model(variant)
    kp, bw = _kp(variant), g.variant(variant)["b_in_bits"]
    assert f"parameter int unsigned K               = {kp}," in stub
    if variant == "cmvu":
        assert "input  wire [63:0]                   b_in," in stub
        assert "B_IN_WIDTH" not in stub
        assert stub == pkg.gen_cmvu_mode1_vtr_model()
    else:
        assert f"parameter int unsigned B_IN_WIDTH      = {bw}," in stub
        assert "input  wire [B_IN_WIDTH-1:0]         b_in," in stub


@pytest.mark.parametrize("variant", LARGE)
def test_registry_variant_targets(variant):
    from gemm_ip.registry import TARGETS, load_target, supported_tools
    assert variant in TARGETS
    assert supported_tools(variant) == ("catapult",)
    t = load_target(variant)
    assert t.name == variant and t.tool == "catapult"
    assert load_target("cmvu").name == "cmvu"
    kfold = next(k for k in t.knobs if k["key"] == "kfold")
    assert f"ceil(K/{_kp(variant)})" in kfold["description"]
    geo = t.geometry((4, 4 * _kp(variant), 8), kfold=2, nfold=1)
    assert geo["k_phys"] == _kp(variant) and geo["k_passes"] == 2


@pytest.mark.parametrize("variant", LARGE)
def test_target_package_and_finalize_use_variant(tmp_path, variant):
    from gemm_ip.registry import load_target
    t = load_target(variant)
    kp = _kp(variant)
    t.package((4, 2 * kp, 8), {
        "name": "fc", "output_dir": str(tmp_path), "kfold": 2, "nfold": 1,
        "weight_matrix": _B(2 * kp, 8),
        "input_precision": "fixed<8,4>",
        "weight_precision": "fixed<8,2>",
        "output_precision": "fixed<16,8>"})
    t.finalize([], tmp_path)
    core = (tmp_path / "fc" / "fc_core.sv").read_text()
    assert f".K({kp})" in core
    stub = (tmp_path / g.CMVU_MODE1_VTR_MODEL).read_text()
    assert f"K               = {kp}," in stub
    items = t.normalize_config([{"name": "a", "m": 4, "k": 4 * kp, "n": 16,
                                 "kfold": 2, "nfold": 2}])
    assert (items[0]["k_spatial"], items[0]["k_passes"]) == (2, 2)


# ── Icarus ───────────────────────────────────────────────────────────────────

def _sim(tmp_path, core, tb, timeout=300):
    if shutil.which("iverilog") is None:
        pytest.skip("iverilog not on PATH")
    rtl_dir = g.vendored_rtl_dir()
    if rtl_dir is None:
        pytest.skip("cmvu vendored block RTL not found")
    rtl_files = [str((rtl_dir / f).resolve()) for f in g.VENDORED_SV]
    (tmp_path / "cmvu_core.v").write_text(core)
    (tmp_path / "cmvu_core_tb.v").write_text(tb)
    build = subprocess.run(
        ["iverilog", "-g2012", "-o", "simv", "-s", "cmvu_core_tb",
         "cmvu_core_tb.v", "cmvu_core.v", *rtl_files],
        cwd=tmp_path, capture_output=True, text=True, timeout=120)
    assert build.returncode == 0, build.stdout + build.stderr
    sim = subprocess.run(["vvp", "simv"], cwd=tmp_path,
                         capture_output=True, text=True, timeout=timeout)
    out = sim.stdout + sim.stderr
    assert sim.returncode == 0 and "ALL_PASS" in out and "ERROR:" not in out, out


# (m, k-multiple of the block K, n, kfold, nfold); k is scaled per variant,
# and a fractional multiple leaves a K tail.
_BAKED = [
    (4, 1, 8, 1, 1),      # one tile
    (4, 2, 16, 2, 2),     # temporal K + N
    (4, 1.5, 10, 1, 1),   # spatial 2x2 + K/N tails
    (4, 4, 16, 2, 2),     # mixed spatial + temporal
]


@pytest.mark.parametrize("variant", LARGE)
@pytest.mark.parametrize("m,km,n,kf,nf", _BAKED)
def test_baked_streaming_icarus(tmp_path, variant, m, km, n, kf, nf):
    k = int(km * _kp(variant))
    B = _B(k, n)
    bias, _ = gold.bias_codes(np.arange(n) / 4.0, 4)
    core = cmvu_rtl.generate_core(m, k, n, kf, nf, B, bias_codes=bias, shift=4,
                                  module_name="cmvu_core", result_width=16,
                                  variant=variant)
    tb = gold.generate_streaming_tb(m, k, n, kf, nf, B, bias_codes=bias,
                                    shift=4, module_name="cmvu_core", seed=21,
                                    result_width=16, variant=variant)
    _sim(tmp_path, core, tb)


# (m, k-multiple, n, kfold, nfold, row_major)
_RUNTIME_B = [
    (8, 2, 8, 2, 1, False),     # 2 K passes: one live, one staged
    (6, 1.5, 16, 2, 2, False),  # staged pass with a K tail, 2 n-groups
    (4, 4, 16, 4, 2, False),    # 4 K passes x 2 N passes: all 8 slots
    (8, 1, 16, 1, 2, True),     # row-major, N_PASSES=2 (drain)
    (6, 1.5, 10, 2, 1, True),   # row-major, K and N tails
]


@pytest.mark.parametrize("variant", LARGE)
@pytest.mark.parametrize("m,km,n,kf,nf,row_major", _RUNTIME_B)
def test_runtime_b_multi_call_icarus(tmp_path, variant, m, km, n, kf, nf,
                                     row_major):
    k = int(km * _kp(variant))
    core = cmvu_rtl.generate_core(m, k, n, kf, nf, None, shift=3,
                                  module_name="cmvu_core", runtime_b=True,
                                  b_row_major=row_major, result_width=16,
                                  variant=variant)
    tb = gold.generate_runtime_b_multi_call_tb(
        m, k, n, kf, nf, shift=3, module_name="cmvu_core", seed=17,
        result_width=16, b_row_major=row_major, n_calls=3, backpressure=True,
        variant=variant)
    _sim(tmp_path, core, tb)


@pytest.mark.parametrize("variant", LARGE)
@pytest.mark.parametrize("m,km,n,kf,nf,row_major", [
    (8, 2, 8, 2, 1, False),   # 2 slots, double buffered
    (8, 1, 16, 1, 2, True),   # row-major, 2 slots
    (6, 3, 16, 3, 2, False),  # 6 slots: one set
])
def test_runtime_b_frames_stream_icarus(tmp_path, variant, m, km, n, kf, nf,
                                        row_major):
    k = int(km * _kp(variant))
    geo = g.resolve_geometry(m, k, n, kf, nf, variant_name=variant)
    slots = geo["slots_per_block"]
    dbuf = slots + slots % 2 + slots <= g.MEM_TILES
    load = len(g.runtime_b_load_schedule(k, n, geo, row_major))
    interval = max(m * slots, load + 2) if dbuf else None
    core = cmvu_rtl.generate_core(m, k, n, kf, nf, None, shift=4,
                                  module_name="cmvu_core", runtime_b=True,
                                  b_row_major=row_major, result_width=16,
                                  variant=variant)
    tb = gold.generate_streaming_runtime_b_tb(
        m, k, n, kf, nf, shift=4, module_name="cmvu_core", seed=3,
        result_width=16, b_row_major=row_major, n_frames=5,
        frame_interval=interval, variant=variant)
    _sim(tmp_path, core, tb)
