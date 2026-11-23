"""NL-DPE passes inside atlas's convert (docs/atlas_support.md, stage 1).

For each GEMM: its [M, K, N], its tiling over K and N on R x C crossbars, its mode (a ReLU fuses when K <= R), and
8-bit output codes. run_atlas_flow calls configure() for the target nldpe: it reads R x C from the target's knobs
(ATLASConfig.Model: Target: nldpe, Rows: 128, Cols: 64) and sets the hls4ml config's Flows: our flow runs right
after the Catapult flow's `catapult:optimize` (the Gemm nodes exist, the final types are not set), then the
backend's default flow goes on as usual.
"""
import copy
from itertools import groupby

from hls4ml.backends import get_backend
from hls4ml.model.flow import get_flow, register_flow
from hls4ml.model.layers import Activation
from hls4ml.model.optimizer import ModelOptimizerPass, register_pass
from hls4ml.model.types import FixedPrecisionType, IntegerPrecisionType

FLOW = 'catapult:nldpe'
INT8 = FixedPrecisionType(8, 8, True)   # truncates and wraps: the low byte, as a crossbar drains it


def configure(hls_config, atlas_config):
    """A copy of hls_config that runs our flow for ATLASConfig.Model = {Target: nldpe, Rows: R, Cols: C}."""
    model = (atlas_config or {}).get('Model') or {}
    target = model.get('Target') or (atlas_config or {}).get('Target')
    if target != 'nldpe':
        raise ValueError(f"ATLASConfig.Model.Target must be nldpe, not {target!r}")
    rows, cols = model.get('Rows'), model.get('Cols')
    if not all(isinstance(v, int) and not isinstance(v, bool) and v >= 1 for v in (rows, cols)):
        raise ValueError(f"the target nldpe needs the crossbar size, ATLASConfig.Model.Rows and Cols, as integers "
                         f"of at least 1: Rows {rows!r}, Cols {cols!r}")
    layers = [lc for lc in (atlas_config.get('LayerName') or {}).values() if isinstance(lc, dict)]
    if any(lc.get('Target') not in (None, 'nldpe') or 'Rows' in lc or 'Cols' in lc for lc in layers):
        raise ValueError('one model runs on one target and one crossbar size: ATLASConfig.LayerName must not set '
                         'another Target, Rows or Cols')
    if any('Mode' in d for d in layers + [model]):
        raise ValueError("ATLASConfig must not set Mode: a GEMM's mode comes from the graph (the fusion pass)")
    if 'Flows' in (hls_config or {}) or 'NLDPE' in ((hls_config or {}).get('Model') or {}):
        raise ValueError('HLSConfig.Flows and HLSConfig.Model.NLDPE are set by the NL-DPE flow: remove them')
    config = copy.deepcopy(hls_config or {})
    config.setdefault('Model', {})['NLDPE'] = {'Rows': rows, 'Cols': cols}
    config['Flows'] = [_register(), get_backend('catapult').get_default_flow()]
    return config


def tiles(n, size):
    """The ranges [lo, hi) that cut n into tiles of at most `size`: ceil(n / size) of them, the last one partial."""
    if n < 1 or size < 1:
        raise ValueError(f'a dimension and a tile size must each be at least 1: {n}, {size}')
    return [(lo, min(lo + size, n)) for lo in range(0, n, size)]


def fits_int8(precision):
    """True if every value of the type is a signed 8-bit code once its binary point is ignored."""
    return (isinstance(precision, (FixedPrecisionType, IntegerPrecisionType))
            and precision.width <= (8 if precision.signed else 7))


def is_relu(node):
    return isinstance(node, Activation) and node.get_attr('activation') == 'relu'


def set_mode(node, mode):
    """A GEMM's mode, on the node and in the annotation the writer puts in gemm_config.json for our IP target."""
    node.set_attr('nldpe_mode', mode)
    node.set_attr('gemm_ip_annotation', {'nldpe_mode': mode})


def annotate(model):
    """Give each GEMM its [M, K, N], its tiles and the mode identity; reject what NL-DPE cannot run."""
    size = model.config.config['HLSConfig'].get('Model', {}).get('NLDPE')
    if not size:
        raise ValueError(f"the flow {FLOW} needs the crossbar size: run through run_atlas_flow with "
                         "ATLASConfig.Model = {Target: nldpe, Rows: R, Cols: C}")
    problems = []
    for node in model.graph.values():
        if node.class_name != 'Gemm':
            continue
        if not node.get_attr('weights_in_core'):
            problems.append(f'{node.name}: a GEMM of two moving operands (DIMM) is not supported yet')
            continue
        if node.get_attr('has_bias'):
            problems.append(f'{node.name}: it has a bias; build the layer with use_bias=False')
        for what, var in (('weights', node.get_weights('weight')), ('input', node.get_input_variable())):
            if not fits_int8(var.type.precision):
                problems.append(f'{node.name}: its {what} are {var.type.precision}; they must fit a signed 8-bit code')
        m, k, n = int(node.get_attr('gemm_m') or 1), int(node.get_attr('n_in')), int(node.get_attr('n_out'))
        node.set_attr('nldpe_mkn', [m, k, n])
        node.set_attr('nldpe_k_tiles', tiles(k, size['Rows']))
        node.set_attr('nldpe_n_tiles', tiles(n, size['Cols']))
        set_mode(node, 'identity')
        node.set_attr('nldpe_fused', None)
    if problems:
        raise ValueError('NL-DPE cannot run this model:\n  ' + '\n  '.join(problems))
    return True


def fuse(model):
    """Fold a ReLU into the GEMM before it when K <= R (one row tile) and the ReLU is the GEMM's only reader."""
    for act in [n for n in model.graph.values() if is_relu(n)]:
        gemm = act.get_input_node()
        if gemm is None or gemm.get_attr('nldpe_mode') != 'identity':
            continue
        readers = [n for n in model.graph.values() if gemm.outputs[0] in n.inputs]
        if readers != [act] or gemm.outputs[0] in model.outputs or len(gemm.get_attr('nldpe_k_tiles')) != 1:
            continue
        set_mode(gemm, 'relu')
        gemm.set_attr('nldpe_fused', act.name)
        model.remove_node(act)
    return True


def set_types(model):
    """A GEMM's output, and a soft-logic ReLU's after it, is one signed 8-bit code."""
    for node in model.graph.values():
        src = node.get_input_node() if is_relu(node) else node
        if src is not None and src.get_attr('nldpe_mkn'):
            node.get_output_variable().type.precision = INT8
    return True


def show(model):
    """Print what each node is mapped to, so the conversion says it in its own output."""
    size = model.config.config['HLSConfig']['Model']['NLDPE']
    print(f"=== NL-DPE annotation: {size['Rows']} x {size['Cols']} crossbars ===")
    fmt = '  {:<10} {:<20} {:<11} {:<15} {:<6} {:<18} {:<26} {}'
    print(fmt.format('node', 'class', 'on', '[M, K, N]', 'tiles', 'rows per row tile', 'columns per column tile', 'mode'))
    gemms = crossbars = 0
    for node in model.graph.values():
        mkn = node.get_attr('nldpe_mkn')
        if not mkn:
            on = 'input' if node.class_name == 'Input' else 'soft logic'
            print(fmt.format(node.name, node.class_name, on, '', '', '', '', '').rstrip())
            continue
        kt, nt = node.get_attr('nldpe_k_tiles'), node.get_attr('nldpe_n_tiles')
        fused = node.get_attr('nldpe_fused')
        print(fmt.format(node.name, node.class_name, 'NL-DPE', str(mkn), f'{len(kt)} x {len(nt)}', _sizes(kt), _sizes(nt),
                         node.get_attr('nldpe_mode') + (f' ({fused} fused)' if fused else '')))
        gemms, crossbars = gemms + 1, crossbars + len(kt) * len(nt)
    soft = [n.name for n in model.graph.values() if is_relu(n)]
    print(f"  {gemms} GEMMs on NL-DPE, {crossbars} crossbars; ReLUs in soft logic: {', '.join(soft) or 'none'}")
    return True


def _sizes(ranges):
    """The tile sizes, equal ones grouped: [(0, 64), (64, 128), (128, 160)] -> '2 x 64, 32'."""
    groups = [(s, len(list(g))) for s, g in groupby(hi - lo for lo, hi in ranges)]
    return ', '.join(f'{c} x {s}' if c > 1 else str(s) for s, c in groups)


_registered = False


def _register():
    """Register our passes and our flow with hls4ml once; return the flow's name."""
    global _registered
    if not _registered:
        requires = get_flow(get_backend('catapult').get_default_flow()).requires
        names = [register_pass(f'nldpe_{f.__name__}', ModelOptimizerPass(f'nldpe_{f.__name__}', f), backend='catapult')
                 for f in (annotate, fuse, set_types, show)]
        register_flow('nldpe', names, requires=requires[:requires.index('catapult:optimize') + 1], backend='catapult')
        _registered = True
    return FLOW
