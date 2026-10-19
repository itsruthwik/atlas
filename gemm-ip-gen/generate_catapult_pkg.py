#!/usr/bin/env python3
"""Thin entry point that delegates to ``gemm_ip.cli``.

The hardblock is selected with ``--target`` (default: generic). A legacy
``--backend [catapult]`` argument is accepted and dropped.
"""
import sys
sys.path.insert(0, "src")
from gemm_ip.cli import main  # noqa: E402

if __name__ == "__main__":
    # Drop a legacy `--backend`/`-b` flag (and its value) and any bare `catapult`
    # token; the --target CLI has no such options.
    argv, out, skip = sys.argv[1:], [], False
    for a in argv:
        if skip:
            skip = False
            continue
        if a in ("--backend", "-b"):
            skip = True
            continue
        if a == "catapult":
            continue
        out.append(a)
    sys.argv = [sys.argv[0]] + out
    main()
