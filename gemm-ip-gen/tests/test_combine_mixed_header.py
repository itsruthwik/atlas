"""Mixed per-layer-target designs: the whole-model header is the union of the per-target
combined headers. Every io_stream GEMM node is called by its own name
(``gemm_stream_<layer>``) and each target defines only its own layers' functions, so
no dispatch is needed and the per-target headers just need distinct include guards."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from gemm_ip.combine import unified_combined_header  # noqa: E402
from targets.v_generic import hls as ghls  # noqa: E402
from targets.mvau import package as mpkg  # noqa: E402

_LAYERS = [
    {"name": "gemm_fc1", "id": 14, "target": "mvau"},
    {"name": "gemm_fc2", "id": 15, "target": "mvau"},
    {"name": "gemm_head", "id": 16, "target": "generic"},
]


def test_unified_header_is_the_union_of_per_target_headers():
    h = unified_combined_header(_LAYERS)
    assert h.count('#include "mvau/gemm_ip_combined.h"') == 1
    assert h.count('#include "generic/gemm_ip_combined.h"') == 1
    # no per-id dispatch survives: the call sites use the node names directly
    assert "gemm_ip_dispatch" not in h and "gemm_ip_id" not in h


def test_per_target_headers_have_distinct_guards():
    generic = ghls.combined_header([])
    mvau = mpkg.gen_combined_header([])
    assert "#ifndef GEMM_IP_COMBINED_GENERIC_H_" in generic
    assert "#ifndef GEMM_IP_COMBINED_MVAU_H_" in mvau
    assert "GEMM_IP_COMBINED_H_" not in generic.replace("GEMM_IP_COMBINED_GENERIC_H_", "")
    assert "GEMM_IP_COMBINED_H_" not in mvau.replace("GEMM_IP_COMBINED_MVAU_H_", "")


def test_generic_defines_packed_entry_per_io_stream_layer():
    items = [
        {"name": "gemm_head", "gemm_ip_index": 16, "interface": "stream", "k": 16, "n": 10,
         "input_precision": "fixed<8,2>", "output_precision": "fixed<16,6>",
         "weights_in_core": True, "reuse_factor": 2, "has_bias": False},
        {"name": "gemm_qk", "gemm_ip_index": 17, "interface": "stream", "k": 8, "n": 4,
         "input_precision": "fixed<8,2>", "weight_precision": "fixed<8,2>",
         "output_precision": "fixed<16,8>", "weights_in_core": False,
         "second_operand_row_major": False, "reuse_factor": 1, "has_bias": False},
    ]
    h = ghls.combined_header(items)
    assert '#include "nnet_utils/nnet_gemm_pack.h"' in h
    assert ("inline void gemm_stream_gemm_head(hls::stream<ap_uint<nnet::gemm_packed_bits<"
            "nnet::array<ap_fixed<8,2>, 16>>::value> > &a," in h)
    assert "nnet::gemm_stream_packed_const_weights<nnet::array<ap_fixed<8,2>, 16>, nnet::array<ap_fixed<16,6>, 10>, config16>(a, p);" in h
    # two-operand, col-major B: one K-wide column per beat
    assert "nnet::gemm_stream_packed<nnet::array<ap_fixed<8,2>, 8>, nnet::array<ap_fixed<8,2>, 8>, nnet::array<ap_fixed<16,8>, 4>, config17>(a, b, p);" in h


# Catapult targets (cmvu, tensor_slice, sop4) define the shared hls4ml entry points under the
# shared guard; mixing two of them needs renamed per-target dispatchers plus a forwarding one.
_CATAPULT_SUB = """\
#ifndef GEMM_IP_COMBINED_H_
#define GEMM_IP_COMBINED_H_
namespace nnet {{
template <class data_T, class res_T, typename CONFIG_T>
void gemm_stream_const_weights(ac_channel<data_T> &data_stream, ac_channel<res_T> &res_stream) {{
    if constexpr (CONFIG_T::gemm_ip_id == {i}) {{ nnet::{n}_gemm_stream_const_weights<data_T, res_T, CONFIG_T>(data_stream, res_stream); }}
}}
template <class data0_T, class data1_T, class res_T, typename CONFIG_T>
void gemm_stream(ac_channel<data0_T> &a_stream, ac_channel<data1_T> &b_stream,
                 ac_channel<res_T> &res_stream) {{ }}
}}
#endif // GEMM_IP_COMBINED_H_
"""


def test_catapult_targets_get_renamed_dispatchers_and_a_forwarding_header():
    layers = [{"name": "gemm_proj", "id": 5, "target": "cmvu"},
              {"name": "gemm_qk", "id": 7, "target": "tensor_slice"},
              {"name": "gemm_ffn", "id": 9, "target": "cmvu"}]
    subs = {"cmvu": _CATAPULT_SUB.format(i=5, n="gemm_proj"),
            "tensor_slice": _CATAPULT_SUB.format(i=7, n="gemm_qk")}
    top = unified_combined_header(layers, subs)
    for t in ("cmvu", "tensor_slice"):
        g = f"GEMM_IP_COMBINED_{t.upper()}_H_"
        assert f"#ifndef {g}" in subs[t] and "GEMM_IP_COMBINED_H_" not in subs[t].replace(g, "")
        assert f"void {t}__gemm_stream_const_weights(" in subs[t]
        assert f"void {t}__gemm_stream(" in subs[t]
        assert "void gemm_stream(" not in subs[t]
    assert ("if constexpr (CONFIG_T::gemm_ip_id == 5 || CONFIG_T::gemm_ip_id == 9) {\n"
            "        cmvu__gemm_stream_const_weights<data_T, res_T, CONFIG_T>(data_stream, res_stream);") in top
    assert ("} else if constexpr (CONFIG_T::gemm_ip_id == 7) {\n"
            "        tensor_slice__gemm_stream<data0_T, data1_T, res_T, CONFIG_T>(a_stream, b_stream, res_stream);") in top
    # entry points no target defines are not emitted
    assert "void gemm_array(" not in top


def test_single_shared_entry_target_keeps_its_entry_points():
    # Vitis generic + mvau (run_atlas_flow passes the real sub headers): generic alone defines
    # the hls4ml entry points, on hls::stream. They must stay the real nnet:: definitions --
    # no ac_channel forwarders, no renaming -- and the whole-model header stays a union.
    subs = {"generic": ghls.combined_header([]), "mvau": mpkg.gen_combined_header([])}
    before = dict(subs)
    top = unified_combined_header(_LAYERS, subs)
    assert subs == before
    assert "void gemm_stream_const_weights(hls::stream<data_T>" in subs["generic"]
    assert "generic__" not in subs["generic"] and "generic__" not in top
    assert "ac_channel" not in top and "gemm_ip_id" not in top and "namespace nnet" not in top
    assert top.count('#include "mvau/gemm_ip_combined.h"') == 1
    assert top.count('#include "generic/gemm_ip_combined.h"') == 1


def test_single_shared_entry_target_on_the_shared_guard_gets_its_own_guard():
    layers = [{"name": "gemm_proj", "id": 5, "target": "cmvu"}]
    subs = {"cmvu": _CATAPULT_SUB.format(i=5, n="gemm_proj")}
    top = unified_combined_header(layers, subs)
    assert "#ifndef GEMM_IP_COMBINED_CMVU_H_" in subs["cmvu"]
    assert "GEMM_IP_COMBINED_H_" not in subs["cmvu"].replace("GEMM_IP_COMBINED_CMVU_H_", "")
    assert "void gemm_stream_const_weights(ac_channel<data_T>" in subs["cmvu"]
    assert "#ifndef GEMM_IP_COMBINED_H_" in top and "cmvu__" not in top
