#!/usr/bin/env python3
"""sop4 RTL-level pre-filter regression.

Generates the wrapper + self-checking TB for a spread of shapes/folds and runs
them under Icarus (and VCS when available), against the vendored
int_sop_accum_4 block. A cheap pre-filter: the acceptance gate is the
Catapult SCVerify matrix.

    python -m targets.sop4.run_rtl_tests
    python -m targets.sop4.run_rtl_tests --cases 4x8x8x2x1 --seeds 1 7
    python -m targets.sop4.run_rtl_tests --keep --en-gaps
"""
import argparse
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

from . import geometry as _geom
from . import golden as _golden
from . import rtl as _rtl

GEN_DIR = Path(__file__).resolve().parent / "tb" / "generated"

# (m, k, n, kfold, nfold, shift, bias, width, rnd). ``width`` is the effective
# result width W; ``rnd`` folds the round-half-up constant into the bias.
DEFAULT_CASES = [
    (4, 4, 1, 1, 1, 0, False, 32, True),   # one block
    (4, 8, 4, 2, 1, 3, True, 32, True),    # temporal K (tail accumulates)
    (4, 8, 4, 1, 1, 3, True, 32, True),    # 2-block chain
    (4, 16, 6, 2, 3, 5, True, 8, True),    # temporal K+N, narrow W
    (4, 6, 5, 2, 2, 4, True, 12, True),    # K and N tails, uneven N fold
    (4, 32, 8, 8, 1, 2, True, 32, True),   # K fully temporal
    (4, 32, 8, 1, 8, 2, True, 32, True),   # N fully temporal, 8-block chain
    (4, 24, 7, 3, 2, 4, True, 32, True),   # mixed, non-divisible N
    (4, 13, 3, 2, 1, 3, False, 32, True),  # K tail inside a block
    (4, 8, 4, 2, 1, 3, True, 32, False),   # TRN: bias, no round const
]
DEFAULT_SEEDS = [1, 7]

# Runtime-B cases: (m, k, n, kfold, nfold, shift, bias, width, rnd, layout).
# ``layout`` is "col" (hls4ml column-major b_beat, one B column per beat) or
# "row" (row-major, one B row per beat).
RUNTIME_B_CASES = [
    (8, 16, 8, 2, 1, 3, True, 32, True, "col"),   # mha_small QK^T
    (8, 8, 16, 1, 2, 0, True, 32, True, "row"),   # mha_small attention x V
    (8, 6, 10, 1, 1, 4, True, 32, True, "col"),   # tails, fully spatial
    (8, 6, 10, 2, 3, 4, True, 32, True, "row"),   # tails, folded
    (4, 32, 12, 4, 3, 2, True, 32, False, "col"), # 4 K passes x 3 groups
    (3, 32, 10, 8, 2, 5, False, 32, True, "row"), # K fully temporal
]


def _run(cmd, cwd):
    try:
        p = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True,
                           timeout=600)
        return p.returncode, (p.stdout or "") + (p.stderr or "")
    except subprocess.TimeoutExpired:
        return 124, "TIMEOUT"


def _sim_ok(out, rc):
    """The TB printed ALL_PASS, the simulator exited cleanly, and no error
    was reported."""
    errors = re.search(r"^\s*(ERROR:|Error\b)", out, re.M)
    return "ALL_PASS" in out and rc == 0 and not errors


def _tail(text, n=8):
    lines = [ln for ln in text.splitlines() if ln.strip() and "sorry" not in ln]
    return "\n".join(lines[-n:])


def _parse_case(text):
    """Parse ``MxKxNxKFoldxNFold`` (optionally ``:shift``, ``:bias``, ``:wN``, ``:trn``)."""
    body, _, rest = text.partition(":")
    parts = body.lower().split("x")
    if len(parts) != 5:
        raise argparse.ArgumentTypeError(
            f"case {text!r}: expected MxKxNxKFoldxNFold")
    m, k, n, kf, nf = (int(p) for p in parts)
    shift, bias, width, rnd = 0, False, _geom.RESULT_WIDTH, True
    for tok in (rest.split(":") if rest else []):
        if tok in ("bias", "b"):
            bias = True
        elif tok == "trn":
            rnd = False
        elif tok.startswith("w"):
            width = int(tok[1:])
        elif tok:
            shift = int(tok)
    return (m, k, n, kf, nf, shift, bias, width, rnd)


def _bias(rng, n, shift, bias, rnd):
    if bias:
        codes, warns = _golden.bias_codes(rng.integers(-64, 65, size=n) / 4.0,
                                          shift, rnd=rnd)
    elif rnd:
        # No static bias, but RND output still needs the rounding constant.
        codes, warns = _golden.bias_codes(np.zeros(n), shift, rnd=True)
    else:
        return None
    for w in warns:
        print("   ", w)
    return codes


def _simulate(tag, core, tb, rtl_files, have_vcs):
    """Write and run one case; return the number of failures (0..2)."""
    d = GEN_DIR / tag
    shutil.rmtree(d, ignore_errors=True)
    d.mkdir(parents=True)
    (d / "sop4_core.v").write_text(core)
    (d / "sop4_core_tb.v").write_text(tb)
    fails = 0
    rc, out = _run(["iverilog", "-g2012", "-o", "simv_icarus", "-s", "sop4_core_tb",
                    "sop4_core_tb.v", "sop4_core.v", *rtl_files], d)
    if rc != 0:
        print(f"  {tag} ICARUS BUILD FAIL\n{_tail(out)}")
        fails += 1
    else:
        rc, out = _run(["vvp", "simv_icarus"], d)
        if not _sim_ok(out, rc):
            print(f"  {tag} ICARUS FAIL\n{_tail(out)}")
            fails += 1
    if have_vcs:
        rc, out = _run(["vcs", "-full64", "-sverilog", "-timescale=1ns/1ps",
                        "-o", "simv_vcs", "-Mdir=csrc", "sop4_core_tb.v",
                        "sop4_core.v", *rtl_files], d)
        if rc != 0:
            print(f"  {tag} VCS BUILD FAIL\n{_tail(out)}")
            fails += 1
        else:
            rc, out = _run(["./simv_vcs"], d)
            if not _sim_ok(out, rc):
                print(f"  {tag} VCS FAIL\n{_tail(out)}")
                fails += 1
    return fails


def run(cases=None, seeds=None, keep=False, use_vcs=True, en_gaps=False,
        backpressure=False):
    if en_gaps and backpressure:
        raise ValueError("--en-gaps and --backpressure are mutually exclusive")
    rtl_dir = _geom.vendored_rtl_dir()
    if rtl_dir is None:
        raise FileNotFoundError(
            f"sop4 vendored block RTL not found; expected "
            f"{', '.join(_geom.VENDORED_SV)} under {_geom.SOP4_RTL_DIR}.")
    rtl_files = [str((rtl_dir / f).resolve()) for f in _geom.VENDORED_SV]

    cases = list(cases) if cases else list(DEFAULT_CASES)
    seeds = list(seeds) if seeds else list(DEFAULT_SEEDS)
    if GEN_DIR.exists() and not keep:
        shutil.rmtree(GEN_DIR, ignore_errors=True)
    GEN_DIR.mkdir(parents=True, exist_ok=True)
    have_vcs = use_vcs and shutil.which("vcs") is not None
    mode = ("_engap" if en_gaps else "") + ("_bp" if backpressure else "")
    failures = total = 0

    for (m, k, n, kf, nf, shift, bias, width, rnd) in cases:
        for seed in seeds:
            total += 1
            tag = (f"m{m}_k{k}_n{n}_kf{kf}_nf{nf}_s{shift}"
                   f"_{'b' if bias else 'nb'}_{'rnd' if rnd else 'trn'}"
                   f"_w{width}_seed{seed}{mode}")
            rng = np.random.default_rng(seed)
            W = rng.integers(-128, 128, size=(k, n))
            codes = _bias(rng, n, shift, bias, rnd)
            core = _rtl.generate_core(m, k, n, kf, nf, W, bias_codes=codes,
                                      shift=shift, module_name="sop4_core",
                                      name=tag, result_width=width)
            tb = _golden.generate_tb(m, k, n, kf, nf, W, bias_codes=codes,
                                     shift=shift, module_name="sop4_core",
                                     seed=seed + 100, name=tag, result_width=width,
                                     en_gaps=en_gaps, backpressure=backpressure)
            failures += bool(_simulate(tag, core, tb, rtl_files, have_vcs))

    # Runtime B, single call and multi-call: hls4ml streams a new B ahead of
    # every call's A rows, and the wrapper is persistent hardware, so a load
    # FSM that only re-arms at reset passes a single-call TB but not these.
    for (m, k, n, kf, nf, shift, bias, width, rnd, layout) in RUNTIME_B_CASES:
        row_major = layout == "row"
        for seed in seeds:
            rng = np.random.default_rng(seed)
            W = rng.integers(-128, 128, size=(k, n))
            codes = _bias(rng, n, shift, bias, rnd)
            core = _rtl.generate_core(m, k, n, kf, nf, None, bias_codes=codes,
                                      shift=shift, module_name="sop4_core",
                                      runtime_b=True, result_width=width,
                                      b_row_major=row_major)
            base = (f"{layout}_m{m}_k{k}_n{n}_kf{kf}_nf{nf}_s{shift}"
                    f"_{'b' if bias else 'nb'}_{'rnd' if rnd else 'trn'}"
                    f"_w{width}_seed{seed}{mode}")
            tbs = {
                f"rb_{base}": _golden.generate_runtime_b_tb(
                    m, k, n, kf, nf, W, bias_codes=codes, shift=shift,
                    module_name="sop4_core", seed=seed + 100, result_width=width,
                    en_gaps=en_gaps, b_row_major=row_major,
                    backpressure=backpressure),
                f"rbmc_{base}": _golden.generate_runtime_b_multi_call_tb(
                    m, k, n, kf, nf, bias_codes=codes, shift=shift,
                    module_name="sop4_core", seed=seed + 200, result_width=width,
                    en_gaps=en_gaps, b_row_major=row_major, n_calls=3,
                    backpressure=backpressure),
            }
            for tag, tb in tbs.items():
                total += 1
                failures += bool(_simulate(tag, core, tb, rtl_files, have_vcs))

    if not keep:
        shutil.rmtree(GEN_DIR, ignore_errors=True)
    tools = "iverilog+vcs" if have_vcs else "iverilog"
    print(f"\nSOP4 RTL ({tools}): {total - failures}/{total} pass")
    return 1 if failures else 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", nargs="+", type=_parse_case,
                        help="MxKxNxKFoldxNFold[:shift][:bias] cases")
    parser.add_argument("--seeds", nargs="+", type=int, default=None)
    parser.add_argument("--keep", action="store_true",
                        help="keep tb/generated/* for inspection")
    parser.add_argument("--no-vcs", action="store_true",
                        help="skip the VCS pass even if vcs is on PATH")
    parser.add_argument("--en-gaps", action="store_true",
                        help="drive en with randomized gaps (clock-gating regression)")
    parser.add_argument("--backpressure", action="store_true",
                        help="drive en with long disabled bursts (mutually "
                             "exclusive with --en-gaps)")
    args = parser.parse_args(argv)
    return run(cases=args.cases, seeds=args.seeds, keep=args.keep,
               use_vcs=not args.no_vcs, en_gaps=args.en_gaps,
               backpressure=args.backpressure)


if __name__ == "__main__":
    sys.exit(main())
