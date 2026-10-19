`timescale 1ns/1ps
// GEMM stages of the transformer encoder block for the CMVU target.  Each stage has a one-word input
// buffer per input, the stage control, a result register, and a one-word output buffer in front of the
// next FIFO.  A stage freezes as a whole (`wen` low) when its result register holds a beat that the
// output buffer cannot take; that is also how the CMVU cores, which have no output backpressure, are
// stalled (through their `en` input).

// ---------------------------------------------------------------------------
// CMVU const-weight GEMM stage (query / key / value / attention_output).  The core takes one A row
// per in_ready (KFold 1: one row per cycle) and answers with out_valid / res_row.
//   * input buffer (mha_inbuf): one prefetched A row
//   * a_q = operand register: the core sees the current row on the cycle it is accepted and the held
//     copy otherwise
//   * res_v / res_d = the result register and its valid
//   * the stage stalls (wen low) while the result register holds a beat the output cannot take; core_en
//     = wen & ms stalls the core with it; `ms` (warm-up done) is low for one cycle after reset
// OUTBUF = 1: the result goes through a one-word output buffer into a FIFO;
// OUTBUF = 0: the result register drives the port directly (last stage).
// ---------------------------------------------------------------------------
module mha_gemm_cm #(
    parameter integer AW     = 192,
    parameter integer RW     = 192,
    parameter integer OUTBUF = 1
) (
    input  wire          clk,
    input  wire          rst,
    input  wire          a_vld,
    input  wire [AW-1:0] a_dat,
    output wire          a_rdy,
    output wire          r_vld,
    output wire [RW-1:0] r_dat,
    input  wire          r_rdy,
    // core
    input  wire          c_in_ready,
    input  wire          c_out_valid,
    input  wire [RW-1:0] c_res,
    output wire          core_en,
    output wire          c_in_valid,
    output wire [AW-1:0] c_a_row
);
    wire          ib_filled, ob_filled;
    wire [AW-1:0] ib_dat;
    reg           res_v, ms;
    reg           res_vn;          // ~res_v, a duplicate register that drives only the combinational core enable
    wire          ob_filled_n;     // unused
    reg  [RW-1:0] res_d;
    reg  [AW-1:0] a_q;

    wire wen = (OUTBUF != 0) ? (~res_v | ~ob_filled) : (~res_v | r_rdy);
    // Core enable (= wen & ms).  With an output buffer it is the registered cen_q: next cycle's value,
    // computed from this cycle's state (next res_v, next output-buffer filled, next ms), so the core's
    // `en` net starts at a flip-flop instead of the stall logic.  The last stage has no output buffer and
    // its wen depends on the port's r_rdy in the same cycle, so there core_en is combinational:
    // (res_vn | r_rdy) & ms.
    reg  cen_q;
    wire ms_nx     = ms | wen;
    wire res_v_nx  = (wen & ms) ? c_out_valid : res_v;
    wire obf_nx    = ob_filled ? ~r_rdy : (res_v & ~r_rdy);
    assign core_en    = (OUTBUF != 0) ? cen_q : ((res_vn | r_rdy) & ms);
    assign c_in_valid = ib_filled & c_in_ready & core_en;
    assign c_a_row    = c_in_valid ? ib_dat : a_q;

    mha_inbuf #(.W(AW)) u_ib (.clk(clk), .rst(rst), .vld(a_vld), .dat(a_dat), .rdy(a_rdy),
                              .take(c_in_valid), .filled(ib_filled), .buf_dat(ib_dat));

    always @(posedge clk) begin
        if (rst) begin
            ms <= 1'b0; res_v <= 1'b0; res_vn <= 1'b1; a_q <= {AW{1'b0}}; cen_q <= 1'b0;
        end else begin
            if (wen) ms <= 1'b1;
            cen_q <= (~res_v_nx | ~obf_nx) & ms_nx;
            if (core_en) begin
                a_q    <= c_a_row;
                res_v  <= c_out_valid;
                res_vn <= ~c_out_valid;
            end
        end
        if (core_en && c_out_valid) res_d <= c_res;
    end
    // synthesis translate_off
    always @(posedge clk) if (!rst && OUTBUF != 0 && cen_q !== (wen & ms))
        $error("%m: registered core_en %b != wen & ms %b", cen_q, wen & ms);
    // synthesis translate_on

    generate
        if (OUTBUF != 0) begin : g_ob
            mha_outbuf #(.W(RW)) u_ob (.clk(clk), .rst(rst), .ivld(res_v), .idat(res_d),
                                       .vld(r_vld), .dat(r_dat), .rdy(r_rdy), .filled(ob_filled),
                                       .filled_n(ob_filled_n));
        end else begin : g_nob
            assign ob_filled   = 1'b0;
            assign ob_filled_n = 1'b1;
            assign r_vld     = res_v;
            assign r_dat     = res_d;
        end
    endgenerate
endmodule

// ---------------------------------------------------------------------------
// CMVU two-operand GEMM stage (QK_h*, aV_h*): as mha_gemm_cm plus the B operand stream, which has its
// own input buffer and a b_q operand register.  B beats go to the core through b_beat / b_valid with
// no ready; mha_bfeed follows the core's load control cycle-exactly (it tracks the core's B-load
// state machine) and decides when a B beat is taken from the B input buffer.  There is always an
// output buffer, so core_en is the registered cen_q.
// ---------------------------------------------------------------------------
module mha_gemm_cmb #(
    parameter integer AW   = 192,
    parameter integer BW   = 192,
    parameter integer RW   = 240,
    parameter integer NLD  = 16,
    parameter integer NREAL = 12,
    parameter integer M    = 12,
    parameter integer KP   = 2
) (
    input  wire          clk,
    input  wire          rst,
    input  wire          a_vld,
    input  wire [AW-1:0] a_dat,
    output wire          a_rdy,
    input  wire          b_vld,
    input  wire [BW-1:0] b_dat,
    output wire          b_rdy,
    output wire          r_vld,
    output wire [RW-1:0] r_dat,
    input  wire          r_rdy,
    // core
    input  wire          c_in_ready,
    input  wire          c_out_valid,
    input  wire [RW-1:0] c_res,
    output wire          core_en,
    output wire          c_in_valid,
    output wire [AW-1:0] c_a_row,
    output wire [BW-1:0] c_b_beat,
    output wire          c_b_valid
);
    wire          ia_filled, ibb_filled, ob_filled;
    wire [AW-1:0] ia_dat;
    wire [BW-1:0] ibb_dat;
    reg           res_v, ms;
    reg           res_vn;          // ~res_v (unused here)
    wire          ob_filled_n;     // unused
    reg  [RW-1:0] res_d;
    reg  [AW-1:0] a_q;
    reg  [BW-1:0] b_q;
    wire          b_pop;

    wire wen = ~res_v | ~ob_filled;
    // core enable (= wen & ms), registered as in mha_gemm_cm: cen_q is next cycle's value
    reg  cen_q;
    wire ms_nx     = ms | wen;
    wire res_v_nx  = (wen & ms) ? c_out_valid : res_v;
    wire obf_nx    = ob_filled ? ~r_rdy : (res_v & ~r_rdy);
    assign core_en    = cen_q;
    assign c_in_valid = ia_filled & c_in_ready & core_en;
    assign c_a_row    = c_in_valid ? ia_dat : a_q;
    assign c_b_beat   = c_b_valid ? ibb_dat : b_q;

    mha_inbuf #(.W(AW)) u_ia (.clk(clk), .rst(rst), .vld(a_vld), .dat(a_dat), .rdy(a_rdy),
                              .take(c_in_valid), .filled(ia_filled), .buf_dat(ia_dat));
    mha_inbuf #(.W(BW)) u_ib (.clk(clk), .rst(rst), .vld(b_vld), .dat(b_dat), .rdy(b_rdy),
                              .take(b_pop), .filled(ibb_filled), .buf_dat(ibb_dat));
    mha_bfeed #(.NLD(NLD), .NREAL(NREAL), .M(M), .KP(KP)) u_bf (.clk(clk), .rst(rst), .en(core_en),
        .in_fire(c_in_valid), .src_valid(ibb_filled), .b_valid(c_b_valid), .src_pop(b_pop));

    always @(posedge clk) begin
        if (rst) begin
            ms <= 1'b0; res_v <= 1'b0; res_vn <= 1'b1; a_q <= {AW{1'b0}}; b_q <= {BW{1'b0}};
            cen_q <= 1'b0;
        end else begin
            if (wen) ms <= 1'b1;
            cen_q <= (~res_v_nx | ~obf_nx) & ms_nx;
            if (core_en) begin
                a_q    <= c_a_row;
                b_q    <= c_b_beat;
                res_v  <= c_out_valid;
                res_vn <= ~c_out_valid;
            end
        end
        if (core_en && c_out_valid) res_d <= c_res;
    end

    // synthesis translate_off
    always @(posedge clk) if (!rst && cen_q !== (wen & ms))
        $error("%m: registered core_en %b != wen & ms %b", cen_q, wen & ms);
    // synthesis translate_on

    mha_outbuf #(.W(RW)) u_ob (.clk(clk), .rst(rst), .ivld(res_v), .idat(res_d),
                               .vld(r_vld), .dat(r_dat), .rdy(r_rdy), .filled(ob_filled),
                               .filled_n(ob_filled_n));
endmodule

// ---------------------------------------------------------------------------------------------
// B-operand feeder for a runtime-B CMVU core (QK_h*, aV_h*).  Follows the core's load control:
// NLD load slots per frame, the first NREAL of which want a real B beat (the rest step on their
// own), double-buffered weight sets, M rows per frame, KP passes per row. Frozen by `en`.
// ---------------------------------------------------------------------------------------------
module mha_bfeed #(
    parameter integer NLD   = 16,
    parameter integer NREAL = 12,
    parameter integer M     = 12,
    parameter integer KP    = 2
) (
    input  wire clk,
    input  wire rst,
    input  wire en,           // core stall: the feeder state freezes with the core
    input  wire in_fire,      // an A row is presented to the core this cycle (core in_ready & en)
    input  wire src_valid,    // a B beat is available from the source FIFO
    output wire b_valid,      // to the core
    output wire src_pop       // pop the source FIFO
);
    reg        loading, loading_d, busy, rd_set, wr_set;
    reg [1:0]  set_full;
    reg [4:0]  ld_idx;
    reg [3:0]  pass;
    reg [4:0]  acc;

    wire full_rd    = set_full[rd_set];
    wire full_other = set_full[~rd_set];
    wire full_wr    = set_full[wr_set];
    wire row_last   = busy && (pass == KP - 1);
    wire frame_end  = row_last && (acc == 0);
    wire arm        = !loading && !loading_d && !full_wr;
    wire lv         = (ld_idx < NREAL);
    wire take       = loading && lv && src_valid;
    wire ld_step    = loading && (!lv || src_valid);
    assign b_valid  = take & en;
    assign src_pop  = take & en;

    reg loading_next;
    always @(posedge clk) begin
        if (rst) begin
            loading <= 1'b1; loading_d <= 1'b0; busy <= 1'b0; rd_set <= 1'b0; wr_set <= 1'b0;
            set_full <= 2'b00; ld_idx <= 5'd0; pass <= 4'd0; acc <= 5'd0;
        end else if (en) begin
            loading_next = loading;
            if (loading) begin
                if (ld_step) begin
                    if (ld_idx == NLD - 1) begin loading_next = 1'b0; ld_idx <= 5'd0; end
                    else ld_idx <= ld_idx + 1'b1;
                end
            end else if (arm) begin
                loading_next = 1'b1; ld_idx <= 5'd0;
            end
            // set bookkeeping: the last write lands, then (same edge) the frame's last pass
            // releases its set; release wins if both touch the same set.
            if (loading_d && !loading && busy && frame_end && (wr_set == rd_set)) begin
                set_full[wr_set] <= 1'b0;
                wr_set <= ~wr_set; rd_set <= ~rd_set;
            end else begin
                if (loading_d && !loading) begin
                    set_full[wr_set] <= 1'b1;
                    wr_set <= ~wr_set;
                end
                if (busy && frame_end) begin
                    set_full[rd_set] <= 1'b0;
                    rd_set <= ~rd_set;
                end
            end
            loading_d <= loading;
            loading   <= loading_next;
            if (in_fire) begin
                busy <= 1'b1; pass <= 4'd0;
                acc  <= (acc == M - 1) ? 5'd0 : acc + 1'b1;
            end else if (busy) begin
                if (pass == KP - 1) begin pass <= 4'd0; busy <= 1'b0; end
                else pass <= pass + 1'b1;
            end
        end
    end
endmodule

