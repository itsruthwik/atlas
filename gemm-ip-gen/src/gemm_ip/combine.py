"""Unified combined header for ATLAS mixed per-layer-target designs.

When a single model routes different GEMM layers to different targets, each target emits
its own ``gemm_ip_combined.h`` under ``pkg/<target>/`` and the whole-model header has to
serve all of them. Targets come in two styles:

* Per-node entry points (the Vitis targets, mvau / generic): every io_stream GEMM node is
  called by its own name, ``gemm_stream_<layer>``, each target defines only its own layers'
  functions, and the per-target headers carry target-specific include guards. The
  whole-model header is simply the union: one include per target.
* Shared hls4ml entry points (the Catapult targets, tensor_slice / cmvu / sop4): hls4ml calls
  ``nnet::gemm_stream_const_weights`` / ``gemm_stream`` / ``gemm_array`` /
  ``gemm_array_const_weights`` for every layer, and each target's header defines those
  four itself (dispatching on ``CONFIG_T::gemm_ip_id``) under the shared guard
  ``GEMM_IP_COMBINED_H_``. Two such headers cannot both be included: the guard drops the
  second, and the entry points would be defined twice. :func:`rename_shared_entry_points`
  gives each such header its own guard and renames its four entry points to
  ``<target>__<entry>``; the whole-model header then defines the real entry points, which
  forward each layer, by its id, to its target's renamed dispatcher.

The renaming is only needed when two or more targets of the design define the shared entry
points. With a single such target (e.g. Vitis ``generic`` next to ``mvau``, where ``generic``
is the one soft-logic definition of the hls4ml entry points) its definitions are the real
ones and the whole-model header stays a plain union.
"""
import re

#: The hls4ml GEMM entry points a Catapult target's combined header defines, with the
#: template parameters and arguments of the hls4ml declarations they implement.
SHARED_ENTRY_POINTS = {
    "gemm_stream_const_weights": (
        "class data_T, class res_T, typename CONFIG_T",
        "ac_channel<data_T> &data_stream, ac_channel<res_T> &res_stream",
        "data_T, res_T, CONFIG_T", "data_stream, res_stream"),
    "gemm_stream": (
        "class data0_T, class data1_T, class res_T, typename CONFIG_T",
        "ac_channel<data0_T> &a_stream, ac_channel<data1_T> &b_stream, "
        "ac_channel<res_T> &res_stream",
        "data0_T, data1_T, res_T, CONFIG_T", "a_stream, b_stream, res_stream"),
    "gemm_array": (
        "class a_row_T, class b_col_T, class res_row_T, typename CONFIG_T",
        "a_row_T a_rows[CONFIG_T::gemm_m], b_col_T weight_cols[CONFIG_T::gemm_n], "
        "res_row_T results[CONFIG_T::gemm_m]",
        "a_row_T, b_col_T, res_row_T, CONFIG_T", "a_rows, weight_cols, results"),
    "gemm_array_const_weights": (
        "class a_row_T, class res_row_T, typename CONFIG_T",
        "a_row_T a_rows[CONFIG_T::gemm_m], res_row_T results[CONFIG_T::gemm_m]",
        "a_row_T, res_row_T, CONFIG_T", "a_rows, results"),
}

_SHARED_GUARD = "GEMM_IP_COMBINED_H_"
_DEF = re.compile(r"\bvoid\s+(" + "|".join(SHARED_ENTRY_POINTS) + r")\s*\(")


def defines_shared_entry_points(header):
    """True if *header* defines any of the shared hls4ml entry points."""
    return bool(_DEF.search(header))


def rename_shared_entry_points(header, target):
    """*header* with its guard made target-specific and its shared entry-point
    definitions renamed ``<target>__<entry>`` (only definitions are renamed: the
    bodies call per-layer functions, never the entry points themselves)."""
    guard = f"GEMM_IP_COMBINED_{target.upper()}_H_"
    out = re.sub(rf"\b{_SHARED_GUARD}\b", guard, header)
    return _DEF.sub(lambda m: f"void {target}__{m.group(1)}(", out)


def unified_combined_header(layers, sub_headers=None):
    """The whole-model header.

    ``layers``: ordered ``[{"name": str, "id": int, "target": str, ...}]``.
    ``sub_headers``: ``{target: text}`` of each target's combined header, or None.
    Returns the header text. When two or more sub headers define the shared entry points,
    also rewrites those entries of ``sub_headers`` in place (see
    :func:`rename_shared_entry_points`); the caller writes them back. A single such header
    keeps its entry points and only gets a target-specific guard if it still uses the
    shared one (which this whole-model header takes).
    """
    targets = []
    for l in layers:
        if l["target"] not in targets:
            targets.append(l["target"])
    incs = "".join(f'#include "{t}/gemm_ip_combined.h"\n' for t in targets)
    shared = [t for t in targets
              if sub_headers is not None and defines_shared_entry_points(sub_headers.get(t, ""))]
    if len(shared) == 1:
        # one definition of the entry points: nothing to disambiguate, keep it as is
        t = shared[0]
        sub_headers[t] = re.sub(rf"\b{_SHARED_GUARD}\b", f"GEMM_IP_COMBINED_{t.upper()}_H_",
                                sub_headers[t])
    if len(shared) < 2:
        return (
            "#ifndef GEMM_IP_COMBINED_H_\n"
            "#define GEMM_IP_COMBINED_H_\n\n"
            "// Mixed per-layer targets: each io_stream GEMM node is called by its own name\n"
            "// (gemm_stream_<layer>), so the whole-model header is the union of the per-target\n"
            "// headers, each defining only its own layers' functions.\n"
            f"{incs}"
            "#endif // GEMM_IP_COMBINED_H_\n"
        )
    defined = {t: set(_DEF.findall(sub_headers[t])) for t in shared}
    for t in shared:
        sub_headers[t] = rename_shared_entry_points(sub_headers[t], t)
    ids = {t: [l["id"] for l in layers if l["target"] == t] for t in shared}
    for t, v in ids.items():
        if any(i is None for i in v):
            raise ValueError(f"mixed-target header: a {t} layer has no gemm_ip_index")
    body = []
    for entry, (tparams, args, targs, call) in SHARED_ENTRY_POINTS.items():
        arms = [t for t in shared if entry in defined[t]]
        if not arms:
            continue
        body.append(f"template <{tparams}>")
        body.append(f"void {entry}({args}) {{")
        for i, t in enumerate(arms):
            cond = " || ".join(f"CONFIG_T::gemm_ip_id == {n}" for n in ids[t])
            kw = "if constexpr" if i == 0 else "} else if constexpr"
            body.append(f"    {kw} ({cond}) {{")
            body.append(f"        {t}__{entry}<{targs}>({call});")
        body.append("    } else {")
        body.append("        static_assert(CONFIG_T::gemm_m == 0,")
        body.append(f'                      "No target of this design implements {entry} for this CONFIG_T.");')
        body.append("    }")
        body.append("}")
        body.append("")
    return (
        "#ifndef GEMM_IP_COMBINED_H_\n"
        "#define GEMM_IP_COMBINED_H_\n\n"
        "// Mixed per-layer targets. Targets with per-node entry points (gemm_stream_<layer>)\n"
        "// are a plain union; targets that define the shared hls4ml entry points have them\n"
        "// renamed <target>__<entry> in their own headers, and the entry points below forward\n"
        "// each layer, by its gemm_ip_id, to its target's dispatcher.\n"
        f"{incs}\n"
        "namespace nnet {\n\n"
        + "\n".join(body)
        + "} // namespace nnet\n\n"
        "#endif // GEMM_IP_COMBINED_H_\n"
    )
