"""sop4 RTL generation: generated wrapper around vendored ``int_sop_accum_4`` blocks.

One core file per GEMM layer, used by every simulator:

* Public stream: one K-wide activation row per M row in (``a_row``/``in_valid``
  with an ``in_ready`` accept), one N-wide result row out (``res_row``/
  ``out_valid``). The wrapper buffers the row and replays it over
  ``N_GROUPS`` output groups x ``K_PASSES`` K passes, one pass per cycle, so
  rows issue every ``K_PASSES * N_GROUPS`` cycles back to back.
* Grid: ``N_SPATIAL`` output lanes x ``K_SPATIAL`` blocks per lane. Every
  lane shares the activations; block ``c`` of a lane takes K chunk
  ``kp*K_SPATIAL + c`` (4 activations x 4 weights) on pass ``kp``.
* Chain: ``chainout -> chainin`` along a lane with ``chainin_byp = 1`` (the
  cascade is registered only by the output register), so a hop costs one
  cycle and block ``c``'s operands are skewed by ``c`` cycles. Upstream blocks
  zero their accumulator every cycle; the tail accumulates over the K passes
  (``accumulate`` on every pass but the first). ``chainin`` is driven only by
  the previous block's full ``chainout``: on a DSP fabric it has no general
  routing, only the cascade direct, so it can carry neither constants nor soft
  logic. The head's ``chainin`` is left unconnected for synthesis (VTR) and
  tied to 0 in simulation. Only the low 32 bits of the tail's result are
  used, so the accumulator is int32 (wrap), as hls4ml's 32-bit accumulators
  are, and the lane's bias is added to it in the capture stage.
* Weights: baked weights live in one ROM, one word per pass (every lane's
  every block's 4 weights), read at a registered address (VTR's parmys only
  infers a clocked RAM from a register-fed address); a single-pass layer
  needs no ROM. Runtime B instead fills a two-bank register store from the
  ``b_beat`` stream, one whole B column (or row) per cycle.
* The block has no valid or done outputs: the wrapper times the tail result
  with its own delay line (``L + K_SPATIAL - 1`` cycles after the last pass),
  then requantizes (floor shift, wrap to W) into the result buffer.
* Reset is synchronous, active-high. The block has no clock enable, so it is
  clocked by a glitch-free gated clock (``en`` sampled on the falling edge),
  the same gate the cmvu wrapper uses.
"""
import numpy as np

try:
    from . import geometry as _geometry
    from . import golden as _golden
except ImportError:  # standalone/script import
    import geometry as _geometry
    import golden as _golden


def _const_mux(add, name, width, sel, n_vals, expr):
    """Declare `name` as a mux over the runtime counter `sel` (values 0..n_vals-1), each arm a
    constant-offset slice from expr(v). A single value needs no mux."""
    if n_vals == 1:
        add(f"    wire [{width}-1:0] {name} = {expr(0)};")
        return
    add(f"    reg  [{width}-1:0] {name};")
    add("    always_comb begin")
    add(f"        case ({sel})")
    for v in range(n_vals):
        add(f"            {v}: {name} = {expr(v)};")
    add(f"            default: {name} = '0;")
    add("        endcase")
    add("    end")


def _sync_reg(add, reg, width, d, q):
    """One en-gated, sync-reset pipeline register ``d -> q``."""
    add(f"    reg [{width}-1:0] {reg};")
    add("    always_ff @(posedge clk) begin")
    add(f"        if (rst)     {reg} <= '0;")
    add(f"        else if (en) {reg} <= {d};")
    add("    end")
    add(f"    assign {q} = {reg};")


def _delay(add, name, width, d, depth):
    """``name`` = ``d`` delayed ``depth`` en-gated cycles (``depth`` may be 0)."""
    if depth == 0:
        add(f"    wire [{width}-1:0] {name} = {d};")
        return
    add(f"    wire [{width}-1:0] {name}_s [0:{depth}];")
    add(f"    assign {name}_s[0] = {d};")
    for i in range(depth):
        _sync_reg(add, f"u_{name}_d{i}", width, f"{name}_s[{i}]", f"{name}_s[{i + 1}]")
    add(f"    wire [{width}-1:0] {name} = {name}_s[{depth}];")


# ── Baked weights ─────────────────────────────────────────────────────────────


def rom_words(geo, weight_matrix):
    """The weight ROM: one int per pass word, in schedule order
    (``geometry.word_index``), padding zero."""
    B = np.asarray(weight_matrix, dtype=np.int64)
    k, n = geo["k"], geo["n"]
    if B.shape != (k, n):
        raise ValueError(f"weight matrix shape {B.shape} != (k={k}, n={n})")
    words = []
    for g in range(geo["n_passes"]):
        for kp in range(geo["k_passes"]):
            w = 0
            for lane in range(geo["n_spatial"]):
                for blk in range(geo["k_spatial"]):
                    for j in range(_geometry.K_PHYS):
                        kk, nn = _geometry.b_element(geo, g, kp, lane, blk, j)
                        if kk < k and nn < n:
                            w |= (int(B[kk, nn]) & 0xFF) << _geometry.word_byte_offset(
                                geo, lane, blk, j)
            words.append(w)
    return words


# ── Generated wrapper ─────────────────────────────────────────────────────────


def generate_core(m, k, n, kfold, nfold, weight_matrix, bias_codes=None, shift=0,
                  a_signed=True, b_signed=True, module_name="sop4_core",
                  name=None, runtime_b=False, result_width=None,
                  b_row_major=False):
    """Emit the generated sop4 core Verilog for shape/config.

    ``weight_matrix`` is (K, N) integer codes (ignored with ``runtime_b``);
    ``bias_codes`` one signed int32 code per output lane at accumulator scale,
    rounding constant already folded in (or None); ``shift`` the requant shift.

    ``runtime_b=True`` exposes a ``b_beat``/``b_valid`` stream instead of the
    ROM. ``b_row_major=False`` is hls4ml's column-major format (beat ``n`` is
    column ``n`` of B, row ``k`` at bits ``[8k +: 8]``, N beats);
    ``b_row_major=True`` is row-major (beat ``k`` is row ``k``, column ``n`` at
    bits ``[8n +: 8]``, K beats). Either way a beat is written in the cycle
    after it is taken, every element at once, so the load takes exactly one
    cycle per real beat (``geometry.runtime_b_load_schedule``).
    """
    geo = _geometry.resolve_geometry(m, k, n, kfold, nfold, name,
                                     result_width=result_width)
    if not (0 <= int(shift) <= _geometry.MAX_SHIFT):
        raise ValueError(f"shift must be 0..{_geometry.MAX_SHIFT}, got {shift}")

    ks, ns = geo["k_spatial"], geo["n_spatial"]
    kp_n, np_n = geo["k_passes"], geo["n_passes"]
    rw = geo["result_width"]
    words = geo["rom_depth"]
    word_w = geo["rom_word_bits"]
    slice_w = _geometry.K_PHYS * _geometry.IN_WIDTH        # 32: one block's operands
    a_bits, a_port_bits = geo["a_row_bits"], geo["a_port_bits"]
    res_port_bits = geo["res_port_bits"]
    res_buf_bits = geo["n_chunks_pad"] * rw
    lat = geo["first_out_latency"]                          # L + (ks - 1)
    acc_w = _geometry.ACC_WIDTH

    kp_w = max(1, (kp_n - 1).bit_length())
    np_w = max(1, (np_n - 1).bit_length())
    wa_w = max(1, (words - 1).bit_length())

    if bias_codes is None:
        bias_val = 0
    else:
        bias_val = _golden.pack_res_row(
            _golden.pad_row(bias_codes, geo["n_chunks_pad"]),
            width=_geometry.BIAS_WIDTH)
    bias_bits = geo["n_chunks_pad"] * _geometry.BIAS_WIDTH

    # Static block configuration: x operands are activations, y operands
    # weights; L1 = 0; chainin bypassed; no preload. accumulate is set live.
    g = _geometry
    ms_static = (1 << g.MS_CHAININ_BYP)
    for bit in (g.MS_SIGN_AX, g.MS_SIGN_BX, g.MS_SIGN_CX, g.MS_SIGN_DX):
        ms_static |= int(bool(a_signed)) << bit
    for bit in (g.MS_SIGN_AY, g.MS_SIGN_BY, g.MS_SIGN_CY, g.MS_SIGN_DY):
        ms_static |= int(bool(b_signed)) << bit

    ln = []
    add = ln.append
    add("// Generated by gemm-ip-gen sop4 target -- do not edit.")
    add(f"// M={m} K={k} N={n} KFold={kfold} NFold={nfold} shift={int(shift)}")
    add(f"// grid: {ns} lanes x {ks} chained blocks ({geo['blocks']} blocks); "
        f"k_passes={kp_n}, n_groups={np_n}, rows every {kp_n * np_n} cycles")
    add(f"module {module_name} (")
    add("    input  wire                        clk,")
    add("    input  wire                        rst,")
    add("    input  wire                        en,  // blackbox start (idle/clock-gate hint)")
    add("    input  wire                        in_valid,")
    add("    output wire                        in_ready,")
    add(f"    input  wire [{a_port_bits}-1:0] a_row,  // unpadded: element k at [8k +: 8]")
    if runtime_b and not b_row_major:
        add(f"    input  wire [{k * 8}-1:0]           b_beat,  // column-major: B[:,n], row k at bits [8k +: 8]")
        add("    input  wire                        b_valid,")
    elif runtime_b:
        add(f"    input  wire [{n * 8}-1:0]           b_beat,  // row-major: B[k,:], col n at bits [8n +: 8]")
        add("    input  wire                        b_valid,")
    add("    output wire                        out_valid,")
    add(f"    output wire [{res_port_bits}-1:0] res_row  // unpadded: lane n at [W*n +: W]")
    add(");")
    add("")
    add(f"    localparam int unsigned K_PASSES  = {kp_n};")
    add(f"    localparam int unsigned N_GROUPS  = {np_n};")
    add(f"    localparam int unsigned K_SPATIAL = {ks};")
    add(f"    localparam int unsigned N_SPATIAL = {ns};")
    add(f"    localparam int unsigned OUT_W     = {rw};")
    add(f"    localparam int unsigned WORD_W    = {word_w};")
    add(f"    localparam [4:0]        SHIFT_AMT = 5'd{int(shift)};")
    add(f"    localparam [11:0]       MS_STATIC = 12'h{ms_static:03x};  "
        f"// L1=0, chainin_byp=1, signedness")
    add(f"    localparam [{bias_bits}-1:0] BIAS_WORD = {bias_bits}'h"
        f"{_golden.hex_literal(bias_val, bias_bits // 8)};")
    add("")
    add("    reg                       busy;")
    add(f"    reg  [{kp_w}-1:0]         kp;")
    add(f"    reg  [{np_w}-1:0]         np;")
    add("    // Word address of the current pass, np*K_PASSES + kp: a plain register")
    add("    // (the ROM's read address must be register-fed for VTR's parmys).")
    add(f"    reg  [{wa_w}-1:0]         wa;")
    add(f"    reg  [{a_bits}-1:0] a_row_buf;")
    add(f"    reg  [{res_buf_bits}-1:0] res_buf;")
    add("    reg                       out_valid_r;")
    add("")
    add("    wire valid = busy;")
    add("    // Last pass of the current row; the next row is taken on this edge.")
    add("    wire row_last = busy && (kp == K_PASSES - 1) && (np == N_GROUPS - 1);")
    add("    // The block has no clock enable: clock it from a glitch-free gated")
    add("    // clock (en sampled on the falling edge, so it is stable for the")
    add("    // whole high phase), open during rst so the blocks see reset edges.")
    add("    reg en_n;")
    add("    always @(negedge clk) begin")
    add("        if (rst) en_n <= 1'b0;")
    add("        else     en_n <= en;")
    add("    end")
    add("    wire gclk = clk & (en_n | rst);")

    if runtime_b:
        m_w = max(1, (int(m) - 1).bit_length())
        n_beats = int(k) if b_row_major else int(n)
        nb_w = max(1, (n_beats - 1).bit_length())
        add(f"    localparam int unsigned M_ROWS = {int(m)};")
        add("    // B is reloaded for every frame. The store has two banks (sets):")
        add("    // the next frame's B loads into the idle one while the current")
        add("    // frame computes from the other. A set is full from the edge its")
        add("    // last write lands until the frame's last row issues its last pass.")
        add("    localparam bit DBUF = 1'b1;")
        add("    reg                       rd_set;   // set the current frame reads")
        add("    reg                       wr_set;   // set the load FSM fills")
        add("    reg  [1:0]                set_full;")
        add("    reg                       loading_d;")
        add("    wire                      arm;      // start loading wr_set")
        add("    wire                      rb_ready; // next row's set is full")
        add("    // Rows accepted so far in this frame (mod M); the frame's last row")
        add("    // is in flight once it wraps back to 0.")
        add(f"    reg  [{m_w}-1:0]          acc_count;")
        add("    wire frame_end = row_last && (acc_count == '0);")
        add("    always_ff @(posedge clk) begin")
        add("        if (rst) begin")
        add("            acc_count <= '0;")
        add("        end else if (en && in_valid && in_ready) begin")
        add("            acc_count <= (acc_count == M_ROWS - 1) ? '0 : "
            "acc_count + 1'b1;")
        add("        end")
        add("    end")
        add("")
        add(f"    // B store: two banks of {words} words x {word_w} bits (one word per")
        add("    // pass, laid out like the baked ROM). Padding entries are never")
        add("    // written and stay zero from reset.")
        add(f"    reg  [{words * word_w}-1:0] bs0, bs1;")
        add("    reg                       loading;")
        add(f"    reg  [{nb_w}-1:0]          ld_idx;   // real beat index")
        add("    // Register each beat with its target (the write lands the next")
        add("    // edge), so the store samples a stable (beat, target) pair.")
        add("    reg                       b_valid_r;")
        add(f"    reg  [{(n if b_row_major else k) * 8}-1:0] b_beat_r;")
        add("    wire ld_active = loading && b_valid;")
        if not b_row_major:
            lw = max(1, (ns - 1).bit_length())
            add("    // Column n = g*N_SPATIAL + l: lane l of output group g.")
            add(f"    reg  [{lw}-1:0]          ld_l, tgt_l;")
            add(f"    reg  [{np_w}-1:0]          ld_g, tgt_g;")
            step = ("                    if (ld_l != N_SPATIAL - 1) ld_l <= ld_l + 1'b1;\n"
                    "                    else begin ld_l <= '0; ld_g <= ld_g + 1'b1; end")
            tgt = "                    tgt_l <= ld_l; tgt_g <= ld_g;"
            clr = "ld_l <= '0; ld_g <= '0;"
        else:
            cw = max(1, (ks - 1).bit_length())
            add("    // Row k = (kp*K_SPATIAL + c)*4 + j: product j of block c, pass kp.")
            add(f"    reg  [1:0]                ld_j, tgt_j;")
            add(f"    reg  [{cw}-1:0]          ld_c, tgt_c;")
            add(f"    reg  [{kp_w}-1:0]          ld_kp, tgt_kp;")
            step = ("                    if (ld_j != 2'd3) ld_j <= ld_j + 1'b1;\n"
                    "                    else begin\n"
                    "                        ld_j <= '0;\n"
                    "                        if (ld_c != K_SPATIAL - 1) ld_c <= ld_c + 1'b1;\n"
                    "                        else begin ld_c <= '0; ld_kp <= ld_kp + 1'b1; end\n"
                    "                    end")
            tgt = "                    tgt_j <= ld_j; tgt_c <= ld_c; tgt_kp <= ld_kp;"
            clr = "ld_j <= '0; ld_c <= '0; ld_kp <= '0;"
        add("    always_ff @(posedge clk) begin")
        add("        if (rst) begin")
        add(f"            loading <= 1'b1; b_valid_r <= 1'b0; ld_idx <= '0; {clr}")
        add("        end else if (en) begin")
        add("            if (arm) begin")
        add(f"                loading <= 1'b1; b_valid_r <= 1'b0; ld_idx <= '0; {clr}")
        add("            end else begin")
        add("                b_valid_r <= ld_active;")
        add("                if (ld_active) begin")
        add("                    b_beat_r <= b_beat;")
        add(tgt)
        add(f"                    if (ld_idx == {nb_w}'d{n_beats - 1}) loading <= 1'b0;")
        add("                    ld_idx <= ld_idx + 1'b1;")
        add(step)
        add("                end")
        add("            end")
        add("        end")
        add("    end")
        add("    // Store write: every element of the registered beat at once. Each")
        add("    // store slot is written at a constant offset under a decoded target")
        add("    // match, so a store bit costs one enable mux. (A part-select at a")
        add("    // runtime offset makes synthesis build a full-store-width mux per")
        add("    // element written.)")
        add("    always_ff @(posedge clk) begin")
        add("        if (rst) begin")
        add("            bs0 <= '0; bs1 <= '0;")
        add("        end else if (en && b_valid_r) begin")
        kk = _geometry.K_PHYS

        def put(off, src):
            add(f"                if (wr_set) bs1[{off} +: 8] <= {src}; "
                f"else bs0[{off} +: 8] <= {src};")

        if not b_row_major:
            # a beat is one column n = g*N_SPATIAL + l: all its K elements
            for gi in range(np_n):
                for lane in range(ns):
                    if gi * ns + lane >= n:
                        continue
                    add(f"            if (tgt_g == {np_w}'d{gi} && tgt_l == {lw}'d{lane}) begin")
                    for kp in range(kp_n):
                        for c in range(ks):
                            for j in range(kk):
                                kidx = (kp * ks + c) * kk + j
                                if kidx >= k:
                                    continue
                                off = ((gi * kp_n + kp) * word_w + (lane * ks + c) * 32
                                       + j * 8)
                                put(off, f"b_beat_r[{kidx * 8} +: 8]")
                    add("            end")
        else:
            # a beat is one row k = (kp*K_SPATIAL + c)*4 + j: all its N elements
            for kp in range(kp_n):
                for c in range(ks):
                    for j in range(kk):
                        if (kp * ks + c) * kk + j >= k:
                            continue
                        add(f"            if (tgt_kp == {kp_w}'d{kp} && tgt_c == {cw}'d{c}"
                            f" && tgt_j == 2'd{j}) begin")
                        for gi in range(np_n):
                            for lane in range(ns):
                                nidx = gi * ns + lane
                                if nidx >= n:
                                    continue
                                off = ((gi * kp_n + kp) * word_w + (lane * ks + c) * 32
                                       + j * 8)
                                put(off, f"b_beat_r[{nidx * 8} +: 8]")
                        add("            end")
        add("        end")
        add("    end")
        add("    // Arm the load FSM when its set is empty. loading_d keeps it off")
        add("    // for the cycle the last write lands (set_full not yet set).")
        add("    assign arm = !loading && !loading_d && !set_full[wr_set];")
        add("    always_ff @(posedge clk) begin")
        add("        if (rst) begin")
        add("            rd_set <= 1'b0; wr_set <= 1'b0; set_full <= 2'b00;")
        add("            loading_d <= 1'b0;")
        add("        end else if (en) begin")
        add("            loading_d <= loading;")
        add("            // Load finished: the last write lands on this edge.")
        add("            if (loading_d && !loading) begin")
        add("                set_full[wr_set] <= 1'b1;")
        add("                if (DBUF) wr_set <= ~wr_set;")
        add("            end")
        add("            // The frame's last row issues its last pass: release its set.")
        add("            if (busy && frame_end) begin")
        add("                set_full[rd_set] <= 1'b0;")
        add("                if (DBUF) rd_set <= ~rd_set;")
        add("            end")
        add("        end")
        add("    end")
        add("    // The next row reads rd_set, or at a frame boundary the other set.")
        add("    wire next_set_full = (busy && frame_end)")
        add("        ? (DBUF && set_full[~rd_set]) : set_full[rd_set];")
        add("    assign rb_ready = (~busy | row_last) & next_set_full;")
        add("    assign in_ready = rb_ready;")
        add("    // This pass's weight word from the set the current frame reads.")
        add("    wire [WORD_W-1:0] w_word = rd_set ? bs1[wa * WORD_W +: WORD_W]")
        add("                                      : bs0[wa * WORD_W +: WORD_W];")
    else:
        add("    assign in_ready = ~busy | row_last;")
        wv = rom_words(geo, weight_matrix)
        hexw = (word_w + 3) // 4
        if words == 1:
            add("    // Single-pass layer: the one weight word is a constant.")
            add(f"    wire [WORD_W-1:0] w_word = {word_w}'h{wv[0]:0{hexw}x};")
        else:
            add(f"    // Weight ROM: {words} words, one per pass, read at the registered")
            add("    // pass address wa (combinational read of a register-fed address).")
            add(f"    reg  [WORD_W-1:0] w_rom [0:{words - 1}];")
            add("    initial begin")
            for i, v in enumerate(wv):
                add(f"        w_rom[{i}] = {word_w}'h{v:0{hexw}x};")
            add("    end")
            add("    wire [WORD_W-1:0] w_word = w_rom[wa];")
    add("")
    add("    wire last_pulse  = busy && (kp == K_PASSES - 1);")
    add("")
    add("    // Per-block entry buses, skewed by the block's chain position c:")
    add("    // {accumulate, every lane's 4 weights, the 4 activations}.")
    bus_w = 1 + ns * slice_w + slice_w
    add(f"    localparam int unsigned BUS_W = {bus_w};")
    for c in range(ks):
        _const_mux(add, f"a_slice_c{c}", str(slice_w), "kp", kp_n,
                   lambda v, c=c: f"a_row_buf[{(v * ks + c) * slice_w} +: {slice_w}]")
        wparts = ", ".join(
            f"w_word[{_geometry.word_byte_offset(geo, lane, c, 0)} +: {slice_w}]"
            for lane in reversed(range(ns)))
        add(f"    wire [{ns * slice_w}-1:0] w_slice_c{c} = {{{wparts}}};")
        add(f"    wire [BUS_W-1:0] entry_c{c} = "
            f"{{busy && (kp != '0), w_slice_c{c}, a_slice_c{c}}};")
        _delay(add, f"bus_c{c}", "BUS_W", f"entry_c{c}", c)
    add("")
    add("    // Block grid: lane l is a chain of K_SPATIAL blocks, chainout ->")
    add("    // chainin (the cascade direct only: chainin has no general routing).")
    add("    // The head's chainin is unconnected for synthesis, 0 in simulation.")
    def ext(bus, lo, sgn):
        """Byte ``bus[lo +: 8]`` extended to the block's 9-bit operand."""
        top = f"{bus}[{lo + 7}]" if sgn else "1'b0"
        return f"{{{top}, {bus}[{lo} +: 8]}}"
    names = ("a", "b", "c", "d")
    for lane in range(ns):
        for c in range(ks):
            bus = f"bus_c{c}"
            inst = f"u_blk_l{lane}_c{c}"
            add(f"    wire [63:0] chain_l{lane}_c{c};")
            if c == ks - 1:
                add(f"    wire [63:0] res_l{lane};")
            acc = f"{bus}[BUS_W-1]" if c == ks - 1 else "1'b0"
            add(f"    wire [11:0] ms_l{lane}_c{c} = MS_STATIC | "
                f"{{9'd0, {acc}, 2'd0}};  // [2] accumulate")
            cin = None if c == 0 else f"chain_l{lane}_c{c - 1}"
            add(f"    int_sop_accum_4 {inst} (")
            add(f"        .reset(rst), .clk(gclk), .mode_sigs(ms_l{lane}_c{c}),")
            for j, nm in enumerate(names):
                ax = ext(bus, j * 8, a_signed)
                wy = ext(bus, slice_w + lane * slice_w + j * 8, b_signed)
                add(f"        .{nm}x({ax}), .{nm}y({wy}),")
            if cin is None:
                add("`ifdef SYNTHESIS")
                add("        .chainin(),")
                add("`else")
                add("        .chainin(64'd0),")
                add("`endif")
            else:
                add(f"        .chainin({cin}),")
            if c == ks - 1:
                add(f"        .result(res_l{lane}), .chainout(chain_l{lane}_c{c})")
            else:
                add(f"        .result(), .chainout(chain_l{lane}_c{c})")
            add("    );")
    add("")
    add(f"    // The tail result for a row's group lands {lat} cycles after the")
    add("    // group's last pass issues (block c skewed c cycles, operand latency L).")
    _delay(add, "done_t", "1", "last_pulse", lat)
    _delay(add, "grp_t", str(np_w), "busy ? np : '0", lat)
    add("")
    add("    // Accept one row, then replay every (n_group, k_pass) pair back to")
    add("    // back; the next row is taken on the last pass (in_ready).")
    add("    always_ff @(posedge clk) begin")
    add("        if (rst) begin")
    add("            busy <= 1'b0; kp <= '0; np <= '0; wa <= '0;")
    add("            a_row_buf <= '0; out_valid_r <= 1'b0; res_buf <= '0;")
    add("        end else if (en) begin")
    add("            out_valid_r <= 1'b0;")
    add("            if (in_valid && in_ready) begin")
    if a_port_bits < a_bits:
        add(f"                a_row_buf <= {{{a_bits - a_port_bits}'d0, a_row}};")
    else:
        add("                a_row_buf <= a_row;")
    add("                kp <= '0; np <= '0; wa <= '0; busy <= 1'b1;")
    add("            end else if (busy) begin")
    add("                wa <= wa + 1'b1;")
    add("                if (kp == K_PASSES - 1) begin")
    add("                    kp <= '0;")
    add("                    if (np == N_GROUPS - 1) begin")
    add("                        np <= '0; busy <= 1'b0; wa <= '0;")
    add("                    end else begin")
    add("                        np <= np + 1'b1;")
    add("                    end")
    add("                end else begin")
    add("                    kp <= kp + 1'b1;")
    add("                end")
    add("            end")
    add("            if (done_t) begin")
    add("                // Bias, then requant: floor shift of the int32 sum, wrap to OUT_W.")
    add("                case (grp_t)")
    for gi in range(np_n):
        add(f"                    {gi}: begin")
        for lane in range(ns):
            idx = gi * ns + lane
            bias = f"BIAS_WORD[{idx * 32} +: 32]"
            add(f"                        res_buf[{idx * rw} +: OUT_W] <= "
                f"OUT_W'($signed(res_l{lane}[31:0] + {bias}) >>> SHIFT_AMT);")
        add("                    end")
    add("                    default: ;")
    add("                endcase")
    add("                if (grp_t == N_GROUPS - 1) out_valid_r <= 1'b1;")
    add("            end")
    add("        end")
    add("    end")
    add("")
    add("    assign out_valid = out_valid_r;")
    add(f"    // Only the first {n} (real) lanes reach the port.")
    add(f"    assign res_row = res_buf[{res_port_bits}-1:0];")
    add("endmodule")
    return "\n".join(ln) + "\n"
