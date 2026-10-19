"""Thin re-export shim: re-exports ``gemm_ip.golden_gemm`` (tool-neutral, shared
with c_generic) under the sibling name ``golden`` that this target's
``flow.py`` and ``package.py`` import.
"""

from gemm_ip.golden_gemm import *  # noqa: F401,F403
from gemm_ip.golden_gemm import tb_cpp  # noqa: F401
