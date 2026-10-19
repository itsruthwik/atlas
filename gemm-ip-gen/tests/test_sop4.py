"""sop4 target: geometry, wrapper RTL, package, registry/flow, Icarus and C++ runs.

The hard block (int_sop_accum_4) is vendored verbatim; these tests cover
everything around it: fold legalization, the generated grid and its timing,
the ROM / runtime-B store, the C++ model and the Target contract.
"""
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

_SRC = str(Path(__file__).resolve().parent.parent / "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)
from targets.sop4 import geometry as g  # noqa: E402
from targets.sop4 import golden as gold  # noqa: E402
from targets.sop4 import package as pkg  # noqa: E402
from targets.sop4 import rtl as sop4_rtl  # noqa: E402

_AC_INCLUDE = os.path.join(os.environ.get("MGC_HOME", ""), "shared", "include")


def _B(k, n, seed=3):
    return np.random.default_rng(seed).integers(-128, 128, size=(k, n))


# ── geometry ─────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("k,n,kf,nf,ks,kp,ns,np_", [
    (4, 1, 1, 1, 1, 1, 1, 1),
    (32, 8, 2, 1, 4, 2, 8, 1),
    (32, 8, 1, 4, 8, 1, 2, 4),
    (13, 7, 2, 3, 2, 2, 3, 3),
])
def test_grid(k, n, kf, nf, ks, kp, ns, np_):
    geo = g.resolve_geometry(4, k, n, kf, nf)
    assert (geo["k_spatial"], geo["k_passes"], geo["n_spatial"], geo["n_passes"]) \
        == (ks, kp, ns, np_)
    assert geo["blocks"] == ks * ns
    assert geo["rom_depth"] == kp * np_
    assert geo["rom_word_bits"] == ns * ks * 32
    assert geo["first_out_latency"] == 3 + ks - 1


def test_fold_ranges_and_legalization():
    with pytest.raises(ValueError, match="legal range 1..3"):
        g.resolve_geometry(1, 12, 4, 4, 1)
    with pytest.raises(ValueError, match="legal range 1..4"):
        g.resolve_geometry(1, 4, 4, 1, 5)
    with pytest.raises(ValueError, match="required"):
        g.resolve_geometry(1, 4, 4, None, 1)
    geo = g.resolve_geometry(1, 20, 5, 4, 1)          # 5 chunks at KFold 4
    assert (geo["k_spatial"], geo["k_passes"]) == (2, 3)
    assert any("legalized" in w for w in geo["warnings"])


def test_runtime_b_load_is_one_beat_per_cycle():
    geo = g.resolve_geometry(8, 16, 8, 2, 1)
    assert g.runtime_b_load_schedule(16, 8, geo, False) == [True] * 8
    assert g.runtime_b_load_schedule(16, 8, geo, True) == [True] * 16


# ── wrapper RTL (structural) ──────────────────────────────────────────────────

def test_core_grid_and_block_config():
    core = sop4_rtl.generate_core(2, 32, 8, 2, 2, _B(32, 8), shift=3)
    # 4 lanes x 4-block chains, the full chainout -> chainin only; the head's
    # chainin is unconnected for synthesis.
    assert core.count("int_sop_accum_4 u_blk_") == 16
    assert ".chainin(chain_l0_c0)," in core
    assert core.count("        .chainin(),") == 4
    # L1 = 0, chainin_byp = 1, all operands signed.
    assert "MS_STATIC = 12'hfd9" in core
    assert "w_rom [0:3]" in core and "wire [WORD_W-1:0] w_word = w_rom[wa];" in core


def test_unsigned_activations_set_sign_bits_off():
    core = sop4_rtl.generate_core(2, 4, 2, 1, 1, _B(4, 2), a_signed=False)
    ms = int(core.split("MS_STATIC = 12'h")[1][:3], 16)
    for bit in (g.MS_SIGN_AX, g.MS_SIGN_BX, g.MS_SIGN_CX, g.MS_SIGN_DX):
        assert not (ms >> bit) & 1
    for bit in (g.MS_SIGN_AY, g.MS_SIGN_BY, g.MS_SIGN_CY, g.MS_SIGN_DY):
        assert (ms >> bit) & 1
    assert (ms >> g.MS_CHAININ_BYP) & 1 and not (ms >> g.MS_L1) & 1
    assert ".ax({1'b0, bus_c0[0 +: 8]})" in core


def test_single_pass_layer_has_no_rom():
    core = sop4_rtl.generate_core(2, 8, 4, 1, 1, _B(8, 4))
    assert "w_rom" not in core and "Single-pass layer" in core


def test_rom_words_place_every_weight():
    k, n = 13, 7
    B = _B(k, n)
    geo = g.resolve_geometry(1, k, n, 2, 3)
    words = sop4_rtl.rom_words(geo, B)
    seen = np.zeros((k, n), dtype=bool)
    for gi in range(geo["n_passes"]):
        for kp in range(geo["k_passes"]):
            w = words[g.word_index(gi, kp, geo["k_passes"])]
            for lane in range(geo["n_spatial"]):
                for blk in range(geo["k_spatial"]):
                    for j in range(4):
                        kk, nn = g.b_element(geo, gi, kp, lane, blk, j)
                        v = (w >> g.word_byte_offset(geo, lane, blk, j)) & 0xFF
                        if kk < k and nn < n:
                            assert v == (int(B[kk, nn]) & 0xFF)
                            seen[kk, nn] = True
                        else:
                            assert v == 0
    assert seen.all()


def test_runtime_b_core_has_two_bank_store():
    core = sop4_rtl.generate_core(8, 16, 8, 2, 1, None, runtime_b=True)
    assert "bs0, bs1" in core and "localparam bit DBUF = 1'b1;" in core
    assert "b_beat," in core and "w_rom" not in core


# ── VTR stub / package / registry / flow ──────────────────────────────────────

def test_vtr_stub_matches_block_ports():
    stub = pkg.gen_sop4_vtr_model()
    assert "(* blackbox *)" in stub and "module int_sop_accum_4" in stub
    assert "input  wire [63:0] chainin," in stub and "input  wire [11:0] mode_sigs," in stub


def test_registry_and_knobs():
    from gemm_ip.registry import TARGETS, load_target, supported_tools
    assert "sop4" in TARGETS and supported_tools("sop4") == ("catapult",)
    t = load_target("sop4")
    assert t.name == "sop4" and {k["key"] for k in t.knobs} == {"kfold", "nfold"}


def test_target_package_and_finalize(tmp_path):
    from gemm_ip.registry import load_target
    t = load_target("sop4")
    t.package((4, 16, 6), {
        "name": "fc", "output_dir": str(tmp_path), "kfold": 2, "nfold": 2,
        "weight_matrix": _B(16, 6), "input_precision": "fixed<8,4>",
        "weight_precision": "fixed<8,2>", "output_precision": "fixed<16,8>"})
    t.finalize([], tmp_path)
    for f in ("fc_core.sv", "fc_gemm_ip.h", "fc_inst.cpp", "fc_tb.cpp",
              "run_catapult.tcl", "nnet_types.h"):
        assert (tmp_path / "fc" / f).is_file()
    assert (tmp_path / "int_sop_accum_4.sv").read_text() == \
        (g.SOP4_RTL_DIR / "int_sop_accum_4.sv").read_text()
    assert (tmp_path / g.SOP4_VTR_MODEL).is_file()
    assert "../int_sop_accum_4.sv" in (tmp_path / "fc" / "run_catapult.tcl").read_text()
    items = t.normalize_config([{"name": "a", "m": 4, "k": 16, "n": 6,
                                 "kfold": 2, "nfold": 2}])
    assert (items[0]["k_spatial"], items[0]["n_spatial"]) == (2, 3)


def test_rejects_legacy_knobs():
    from gemm_ip.registry import load_target
    with pytest.raises(ValueError, match="KFold/NFold knobs only"):
        load_target("sop4").normalize_config([{"name": "a", "m": 1, "k": 4, "n": 4,
                                               "kfold": 1, "nfold": 1,
                                               "fold_axis": "k"}])


# ── Icarus ───────────────────────────────────────────────────────────────────

def _sim(tmp_path, core, tb):
    if shutil.which("iverilog") is None:
        pytest.skip("iverilog not on PATH")
    rtl_files = [str(g.SOP4_RTL_DIR / f) for f in g.VENDORED_SV]
    (tmp_path / "sop4_core.v").write_text(core)
    (tmp_path / "sop4_core_tb.v").write_text(tb)
    b = subprocess.run(["iverilog", "-g2012", "-o", "simv", "-s", "sop4_core_tb",
                        "sop4_core_tb.v", "sop4_core.v", *rtl_files],
                       cwd=tmp_path, capture_output=True, text=True, timeout=120)
    assert b.returncode == 0, b.stdout + b.stderr
    r = subprocess.run(["vvp", "simv"], cwd=tmp_path, capture_output=True,
                       text=True, timeout=300)
    out = r.stdout + r.stderr
    assert r.returncode == 0 and "ALL_PASS" in out and "ERROR:" not in out, out


@pytest.mark.parametrize("m,k,n,kf,nf,bp", [
    (8, 8, 16, 1, 1, False),   # a new row every cycle
    (8, 32, 8, 2, 2, False),   # 4 passes per row
    (6, 13, 7, 2, 3, False),   # K and N tails
    (8, 16, 6, 2, 2, True),    # long en gaps mid-row
])
def test_streaming_rows_icarus(tmp_path, m, k, n, kf, nf, bp):
    B = _B(k, n)
    bias, _ = gold.bias_codes(np.arange(n) / 4.0, 4)
    core = sop4_rtl.generate_core(m, k, n, kf, nf, B, bias_codes=bias, shift=4,
                                  module_name="sop4_core", result_width=16)
    tb = gold.generate_streaming_tb(m, k, n, kf, nf, B, bias_codes=bias, shift=4,
                                    module_name="sop4_core", seed=21,
                                    result_width=16, backpressure=bp)
    _sim(tmp_path, core, tb)


@pytest.mark.parametrize("m,k,n,kf,nf,row_major", [
    (8, 16, 8, 2, 1, False),
    (8, 8, 16, 1, 2, True),
    (6, 13, 7, 2, 3, False),
    (6, 13, 7, 2, 3, True),
])
@pytest.mark.parametrize("bp", [False, True])
def test_runtime_b_frames_stream_icarus(tmp_path, m, k, n, kf, nf, row_major, bp):
    geo = g.resolve_geometry(m, k, n, kf, nf)
    load = len(g.runtime_b_load_schedule(k, n, geo, row_major))
    interval = max(m * geo["passes_per_row"], load + 2)
    core = sop4_rtl.generate_core(m, k, n, kf, nf, None, shift=4,
                                  module_name="sop4_core", runtime_b=True,
                                  b_row_major=row_major, result_width=16)
    tb = gold.generate_streaming_runtime_b_tb(
        m, k, n, kf, nf, shift=4, module_name="sop4_core", seed=3,
        result_width=16, b_row_major=row_major, n_frames=5, backpressure=bp,
        frame_interval=None if bp else interval)
    _sim(tmp_path, core, tb)


# ── C++ model ────────────────────────────────────────────────────────────────

def _cpp_ok(tmp_path, name, header, tb):
    if shutil.which("g++") is None or not (Path(_AC_INCLUDE) / "ac_int.h").is_file():
        pytest.skip("g++ or Catapult ac_types headers not available")
    (tmp_path / "nnet_types.h").write_text(pkg.gen_nnet_types_header())
    (tmp_path / f"{name}_gemm_ip.h").write_text(header)
    (tmp_path / f"{name}_tb.cpp").write_text(tb)
    exe = tmp_path / f"{name}_tb"
    r = subprocess.run(["g++", "-std=c++11", f"-I{_AC_INCLUDE}", f"-I{tmp_path}",
                        str(tmp_path / f"{name}_tb.cpp"), "-o", str(exe)],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    r = subprocess.run([str(exe)], capture_output=True, text=True)
    assert r.returncode == 0 and "SOP4 CSIM: PASS" in r.stdout, r.stdout + r.stderr


def test_const_weight_cpp_model(tmp_path):
    m, k, n = 4, 13, 7
    geo = g.resolve_geometry(m, k, n, 2, 3, result_width=16)
    W = _B(k, n)
    bias, _ = gold.bias_codes(np.arange(n) / 4.0, 4)
    header = pkg.gen_public_header("fc", m, k, n, W, bias, 4, geo)
    tb = pkg.gen_tb("fc", m, k, n, W, bias, 4, 16)
    _cpp_ok(tmp_path, "fc", header, tb)


@pytest.mark.parametrize("row_major", [False, True])
def test_runtime_b_cpp_model_multi_call(tmp_path, row_major):
    m, k, n = 3, 12, 9
    geo = g.resolve_geometry(m, k, n, 2, 3)
    header = pkg.gen_runtime_b_header("rb", m, k, n, None, 4, geo,
                                      b_row_major=row_major)
    tb = pkg.gen_runtime_b_multi_call_tb("rb", m, k, n, None, 4, geo, seed=13,
                                         b_row_major=row_major, n_calls=3)
    _cpp_ok(tmp_path, "rb", header, tb)
