"""sop4 geometry: fold legalization, block grid, widths, latency, ROM/store sizes.

Self-contained by design (no ``gemm_ip`` imports): the RTL, golden, and package
generators import this module with only ``src/targets/sop4`` on ``sys.path``.

The hard block is ``int_sop_accum_4`` (``rtl_static/``): four 9x9 products
summed, plus ``chainin``, plus the accumulator / preload addend, 64-bit
``result`` = ``chainout``. A K x N GEMM is folded onto a grid of these blocks:

* ``n_spatial`` output lanes; lane ``l`` of output group ``g`` computes output
  column ``n = g*n_spatial + l``. ``NFold`` is the number of output groups.
* each lane is a chain of ``k_spatial`` blocks over K, cascaded
  ``chainout -> chainin``. Block ``c`` takes the 4 contraction elements of K
  chunk ``kt = kp*k_spatial + c`` on K pass ``kp``; ``KFold`` is the number of
  K passes. The chain tail accumulates over the K passes.
* a row is replayed over ``k_passes * n_passes`` cycles (output groups outer,
  K passes inner), one pass per cycle.

The wrapper drives the block with L1 = 0 (operand latency 3) and
``chainin_byp = 1`` (``chainin`` registered only by the output register), so a
chain hop costs one cycle and block ``c`` is skewed by ``c`` cycles.
``chainin`` is driven only by the previous block's ``chainout`` (the cascade
direct; the chain head's is unconnected). Only the low 32 bits of the tail's
result are used: the accumulator is int32 (wrap), and the output is at most 32
bits.
"""

from pathlib import Path

# ── Block constants (int_sop_accum_4 as the wrapper configures it) ───────────

K_PHYS = 4          # products per block: one K chunk
N_PHYS = 1          # output lanes per block
L = 3               # operand latency with L1 = 0 (input, 2nd pipeline, output)
OPERAND_WIDTH = 9   # block multiplier operand width
IN_WIDTH = 8        # int8 activation codes (extended to 9 bits by signedness)
COEF_WIDTH = 8      # int8 weight codes
CHAIN_WIDTH = 64    # block chainin / result / chainout width
ACC_WIDTH = 32      # bits of chainin / result the wrapper connects and uses
BIAS_WIDTH = 32     # per-lane signed bias code width, accumulator scale
RESULT_WIDTH = 32   # largest effective output width W
SHIFT_WIDTH = 5
MAX_SHIFT = (1 << SHIFT_WIDTH) - 1  # requant shift range 0..31

# mode_sigs bit positions (int_sop_accum_4's control word).
MS_SIGN_AX, MS_LOADCONST, MS_ACCUMULATE, MS_SIGN_AY, MS_SIGN_BX = 0, 1, 2, 3, 4
MS_L1, MS_CHAININ_BYP, MS_SIGN_BY, MS_SIGN_CX, MS_SIGN_CY = 5, 6, 7, 8, 9
MS_SIGN_DX, MS_SIGN_DY = 10, 11

#: Vendored block RTL, copied into every package root.
VENDORED_SV = ("int_sop_accum_4.sv",)

#: VTR-facing hard-block model for int_sop_accum_4 (package.gen_sop4_vtr_model):
#: a generated ``(* blackbox *)`` port-list-only stub. Simulators never see it.
SOP4_VTR_MODEL = "int_sop_accum_4_vtr_blackbox.sv"

#: Directory holding the vendored block RTL (see rtl_static/SOP4_SOURCE.txt).
SOP4_RTL_DIR = Path(__file__).resolve().parent / "rtl_static"


def vendored_rtl_dir():
    """``SOP4_RTL_DIR`` if all of ``VENDORED_SV`` are there, else ``None``."""
    if all((SOP4_RTL_DIR / f).is_file() for f in VENDORED_SV):
        return SOP4_RTL_DIR
    return None


# ── Helpers ───────────────────────────────────────────────────────────────────


def _ceil_div(a, b):
    return (a + b - 1) // b


def _check_pos_int(value, what):
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{what} must be a positive int, got {value!r}")


# ── Per-axis fold legalization ────────────────────────────────────────────────


def _resolve_axis_fold(dim, fold, axis, granule, name=None):
    """Legalize one axis's requested temporal pass count.

    ``chunks = ceil(dim/granule)`` units (K: 4-element chunks, one block's
    products; N: output lanes) are covered by ``spatial = ceil(chunks/fold)``
    parallel units over ``passes = ceil(chunks/spatial)`` temporal passes.
    ``fold = 1`` is fully spatial; the legal range is ``1..chunks``. The knob
    is required, out-of-range values are errors, and a non-divisible request
    legalizes (e.g. chunks=5, fold=4 -> spatial=2, passes=3) with a warning.
    """
    who = f" for layer {name}" if name is not None else ""
    if fold is None:
        raise ValueError(
            f"{axis}Fold{who} is required: sop4 supports the KFold+NFold knobs "
            f"only (both must be set).")
    if isinstance(fold, bool) or not isinstance(fold, int):
        raise ValueError(f"{axis}Fold{who} must be an int, got {fold!r}")
    chunks = _ceil_div(dim, granule)
    if fold < 1 or fold > chunks:
        raise ValueError(
            f"{axis}Fold{who} is invalid: legal range 1..{chunks} for "
            f"{axis}={dim} (granule {granule}), got {fold}.")
    spatial = _ceil_div(chunks, fold)
    passes = _ceil_div(chunks, spatial)
    warnings = []
    if passes != fold:
        warnings.append(
            f"WARNING: {axis}Fold={fold}{who} legalized to {passes} temporal "
            f"pass{'es' if passes != 1 else ''} (spatial={spatial} of {chunks} "
            f"{axis} units).")
    return {
        "chunks": chunks,
        "chunks_pad": passes * spatial,
        "spatial": spatial,
        "passes": passes,
        "fold_requested": fold,
        "fold_effective": passes,
        "warnings": warnings,
    }


def resolve_geometry(m, k, n, kfold, nfold, name=None, result_width=None):
    """Resolve the sop4 tiling plan for shape ``(m, k, n)``.

    ``m`` is the stream length (never folded), ``k``/``n`` the logical
    contraction/output sizes, ``kfold``/``nfold`` the temporal pass counts
    (required; legal ``1..ceil(K/4)`` / ``1..N``).
    """
    _check_pos_int(m, "m")
    _check_pos_int(k, "k")
    _check_pos_int(n, "n")

    fk = _resolve_axis_fold(k, kfold, "K", K_PHYS, name)
    fn = _resolve_axis_fold(n, nfold, "N", N_PHYS, name)
    ks, ns = fk["spatial"], fn["spatial"]
    kp_n, np_n = fk["passes"], fn["passes"]

    rw = RESULT_WIDTH if result_width is None else int(result_width)
    if not (1 <= rw <= RESULT_WIDTH):
        raise ValueError(
            f"{'layer ' + str(name) + ': ' if name else ''}result_width must be "
            f"1..{RESULT_WIDTH}, got {rw}")

    # One ROM / B-store word per pass: every lane's every block's 4 weights.
    word_bits = ns * ks * K_PHYS * COEF_WIDTH
    return {
        "m": int(m),
        "k": int(k),
        "n": int(n),

        "kfold_requested": fk["fold_requested"],
        "kfold_effective": fk["fold_effective"],
        "k_spatial": ks,              # blocks per chain
        "k_passes": kp_n,
        "k_chunks": fk["chunks"],
        "k_chunks_pad": fk["chunks_pad"],

        "nfold_requested": fn["fold_requested"],
        "nfold_effective": fn["fold_effective"],
        "n_spatial": ns,              # output lanes
        "n_passes": np_n,
        "n_chunks": fn["chunks"],     # = n (one lane per output)
        "n_chunks_pad": fn["chunks_pad"],

        "blocks": ks * ns,
        "multipliers": K_PHYS * ks * ns,
        "passes_per_row": kp_n * np_n,

        # Public stream widths, LSB-first, unpadded at the interface.
        "a_port_bits": int(k) * IN_WIDTH,
        "a_row_bits": fk["chunks_pad"] * K_PHYS * IN_WIDTH,
        "res_port_bits": int(n) * rw,
        "res_row_bits": fn["chunks_pad"] * rw,
        "result_width": rw,

        # Weight ROM / runtime-B store: one word per pass (addr = g*k_passes + kp),
        # lane-major, then block, then the block's 4 products.
        "rom_depth": kp_n * np_n,
        "rom_word_bits": word_bits,
        "b_store_bits": 2 * kp_n * np_n * word_bits,   # runtime B: two banks

        # Block config and wrapper timing: block c is skewed c cycles; the tail
        # result is valid L cycles after the tail's operands.
        "block_latency": L,
        "first_out_latency": L + (ks - 1),
        "warnings": fk["warnings"] + fn["warnings"],
    }


def word_index(n_group, k_pass, k_passes):
    """ROM / B-store word of pass ``(n_group, k_pass)``: schedule order."""
    return n_group * k_passes + k_pass


def word_byte_offset(geo, lane, block, prod):
    """Bit offset of byte ``(lane, block, prod)`` inside one ROM / store word."""
    return ((lane * geo["k_spatial"] + block) * K_PHYS + prod) * COEF_WIDTH


def b_element(geo, n_group, k_pass, lane, block, prod):
    """The (k, n) element of B a word byte carries (may be padding)."""
    k = (k_pass * geo["k_spatial"] + block) * K_PHYS + prod
    n = n_group * geo["n_spatial"] + lane
    return k, n


# ── Runtime-B load schedule ───────────────────────────────────────────────────


def runtime_b_load_schedule(k, n, geo, b_row_major):
    """Per-cycle beat pattern of the runtime-B load FSM: True where it consumes
    an external B beat. The store is registers written a whole column (or row)
    per cycle, so every real beat is consumed back to back with no stall and
    no self-clocked padding (padding entries are never written and stay zero):
    N beats column-major, K beats row-major."""
    return [True] * (int(k) if b_row_major else int(n))


def runtime_b_beat_waits(k, n, geo, b_row_major):
    """Idle cycles after each real B beat before the next one: always 0."""
    return [0] * len(runtime_b_load_schedule(k, n, geo, b_row_major))
