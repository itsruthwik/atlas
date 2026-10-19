`timescale 1ns/1ps
// Dataflow stages of the transformer encoder block for the SOP4 target.  Each stage has a one-word input
// buffer per input channel, the stage control, a result register, and a one-word output buffer per output
// channel in front of the next FIFO.  A stage freezes as a whole (`wen` low) when its result register
// holds a beat that an output buffer cannot take; that is also how the SOP4 cores, which have no output
// backpressure, are stalled (through their `en` input).  The softmax stage is a 16-lane, 17-register
// loop pipeline.

// ---------------------------------------------------------------------------
// Clone stage (one input to N copies): the port row is read (state 1) and then written to every
// copy's output buffer (state 2); 1 row per 2 cycles.  The input is the top-level port, so there is no
// input buffer.  `done` marks copies already accepted while others still wait.
// ---------------------------------------------------------------------------
module tf_clone #(
    parameter integer W = 128,
    parameter integer N = 4
) (
    input  wire           clk,
    input  wire           rst,
    input  wire [W-1:0]   in_dat,
    input  wire           in_vld,
    output wire           in_rdy,
    output wire [N*W-1:0] c_dat,
    output wire [N-1:0]   c_vld,
    input  wire [N-1:0]   c_rdy
);
    reg  [1:0]   st;            // 0 reset state, 1 read, 2 write
    reg          sw_in;         // read enable for the current cycle (state 1)
    reg          sw_out;        // write pending (state 2)
    reg  [W-1:0] idat;
    reg  [N-1:0] done;
    wire [N-1:0] ofilled;
    wire [N-1:0] ivld = {N{sw_out}} & ~done;
    wire [N-1:0] acc  = ivld & ~ofilled;               // accepted by the output buffer this cycle
    wire [N-1:0] wen_k = {N{~sw_out}} | acc | done;
    wire         wen  = (~sw_in | in_vld) & (&wen_k);
    assign in_rdy = sw_in;

    always @(posedge clk) begin
        if (rst) begin
            st     <= 2'd0;
            sw_in  <= 1'b0;
            sw_out <= 1'b0;
        end else if (wen) begin
            st     <= (st == 2'd1) ? 2'd2 : 2'd1;
            sw_in  <= (st != 2'd1);
            sw_out <= (st == 2'd1);
        end
        if (rst) done <= {N{1'b0}};
        else     done <= (done | acc) & ~{N{sw_out & wen}};
        if (wen && st == 2'd1) idat <= in_dat;
    end

    genvar g;
    generate
        for (g = 0; g < N; g = g + 1) begin : g_o
            tf_outbuf #(.W(W)) u_o (.clk(clk), .rst(rst), .ivld(ivld[g]), .idat(idat), .vld(c_vld[g]),
                                    .dat(c_dat[g*W +: W]), .rdy(c_rdy[g]), .filled(ofilled[g]));
        end
    endgenerate
endmodule

// ---------------------------------------------------------------------------
// Split stage (one row into 2 heads): input buffer -> result register -> one output buffer per head
// (head h = lanes h*W .. h*W+W-1 of the row).  The row leaves when both heads have taken it.
// ---------------------------------------------------------------------------
module tf_split #(
    parameter integer W = 64           // one head
) (
    input  wire           clk,
    input  wire           rst,
    input  wire           a_vld,
    input  wire [2*W-1:0] a_dat,
    output wire           a_rdy,
    output wire [2*W-1:0] r_dat,       // {h1, h0}
    output wire [1:0]     r_vld,
    input  wire [1:0]     r_rdy
);
    wire           ib_filled;
    wire [2*W-1:0] ib_dat;
    wire [1:0]     ofilled;
    reg            res_v;
    reg  [2*W-1:0] res_d;
    reg  [1:0]     done;
    wire [1:0]     ivld = {2{res_v}} & ~done;
    wire [1:0]     acc  = ivld & ~ofilled;
    wire           wen  = ~res_v | (&(acc | done));

    tf_inbuf #(.W(2*W)) u_ib (.clk(clk), .rst(rst), .vld(a_vld), .dat(a_dat), .rdy(a_rdy),
                              .take(ib_filled & wen), .filled(ib_filled), .buf_dat(ib_dat));
    always @(posedge clk) begin
        if (rst) begin
            res_v <= 1'b0;
            done  <= 2'b00;
        end else begin
            if (wen) res_v <= ib_filled;
            done <= wen ? 2'b00 : (done | acc);
        end
        if (wen && ib_filled) res_d <= ib_dat;
    end
    tf_outbuf #(.W(W)) u_o0 (.clk(clk), .rst(rst), .ivld(ivld[0]), .idat(res_d[0 +: W]), .vld(r_vld[0]),
                             .dat(r_dat[0 +: W]), .rdy(r_rdy[0]), .filled(ofilled[0]));
    tf_outbuf #(.W(W)) u_o1 (.clk(clk), .rst(rst), .ivld(ivld[1]), .idat(res_d[W +: W]), .vld(r_vld[1]),
                             .dat(r_dat[W +: W]), .rdy(r_rdy[1]), .filled(ofilled[1]));
endmodule

// ---------------------------------------------------------------------------
// Two-input row stage: one input buffer per input, both words taken together, OP selects the
// function, result register, output buffer.
//   OP 0: lane concatenation (r = {b, a})
//   OP 1: residual add (16 lanes, fixed<8,1> + fixed<8,1> -> fixed<8,2,RND,WRAP>: (a + b + 1) >> 1)
// ---------------------------------------------------------------------------
module tf_join #(
    parameter integer WA = 64,
    parameter integer WB = 64,
    parameter integer RW = 128,
    parameter integer OP = 0
) (
    input  wire          clk,
    input  wire          rst,
    input  wire          a_vld,
    input  wire [WA-1:0] a_dat,
    output wire          a_rdy,
    input  wire          b_vld,
    input  wire [WB-1:0] b_dat,
    output wire          b_rdy,
    output wire          r_vld,
    output wire [RW-1:0] r_dat,
    input  wire          r_rdy
);
    wire          ia_filled, ib_filled, ob_filled, ob_filled_n;
    wire [WA-1:0] ia_dat;
    wire [WB-1:0] ib_dat;
    reg           res_v;
    reg  [RW-1:0] res_d;
    wire          wen  = ~res_v | ~ob_filled;
    wire          both = ia_filled & ib_filled;

    tf_inbuf #(.W(WA)) u_ia (.clk(clk), .rst(rst), .vld(a_vld), .dat(a_dat), .rdy(a_rdy),
                             .take(both & wen), .filled(ia_filled), .buf_dat(ia_dat));
    tf_inbuf #(.W(WB)) u_ib (.clk(clk), .rst(rst), .vld(b_vld), .dat(b_dat), .rdy(b_rdy),
                             .take(both & wen), .filled(ib_filled), .buf_dat(ib_dat));

    wire [RW-1:0] f;
    genvar g;
    generate
        if (OP == 0) begin : g_merge
            assign f = {ib_dat, ia_dat};
        end else begin : g_add
            for (g = 0; g < RW / 8; g = g + 1) begin : g_l
                wire [8:0] s = {ia_dat[8*g+7], ia_dat[8*g +: 8]} + {ib_dat[8*g+7], ib_dat[8*g +: 8]} + 9'd1;
                assign f[8*g +: 8] = s[8:1];
            end
        end
    endgenerate

    always @(posedge clk) begin
        if (rst) res_v <= 1'b0;
        else if (wen) res_v <= both;
        if (wen && both) res_d <= f;
    end
    tf_outbuf #(.W(RW)) u_ob (.clk(clk), .rst(rst), .ivld(res_v), .idat(res_d),
                              .vld(r_vld), .dat(r_dat), .rdy(r_rdy), .filled(ob_filled),
                              .filled_n(ob_filled_n));
endmodule

// ---------------------------------------------------------------------------
// Element-wise row stage (free-running II 1 blocks): input buffer -> result register -> output buffer.
//   OP 0: ReLU, 32 lanes of fixed<9,3>
//   OP 1: FFN1 output quantizer, 32 lanes fixed<9,3> -> fixed<8,3,RND,WRAP>, or ufixed<7,2,RND,WRAP> on the
//         UMASK lanes (the lane types of the model's quantizers), stored into 8 bits
//   OP 2: FFN2 input quantizer, 32 lanes fixed<8,3> -> fixed<8,3>, or ufixed<7,2> on the UMASK lanes
//         (same scale, so the low 7 bits are kept)
// ---------------------------------------------------------------------------
module tf_map #(
    parameter integer AW = 288,
    parameter integer RW = 288,
    parameter integer OP = 0,
    parameter [31:0]  UMASK = 32'hDFFF_E7EC
) (
    input  wire          clk,
    input  wire          rst,
    input  wire          a_vld,
    input  wire [AW-1:0] a_dat,
    output wire          a_rdy,
    output wire          r_vld,
    output wire [RW-1:0] r_dat,
    input  wire          r_rdy
);
    wire          ib_filled, ob_filled, ob_filled_n;
    wire [AW-1:0] ib_dat;
    reg           res_v;
    reg  [RW-1:0] res_d;
    wire          wen = ~res_v | ~ob_filled;

    tf_inbuf #(.W(AW)) u_ib (.clk(clk), .rst(rst), .vld(a_vld), .dat(a_dat), .rdy(a_rdy),
                             .take(ib_filled & wen), .filled(ib_filled), .buf_dat(ib_dat));

    wire [RW-1:0] f;
    genvar g;
    generate
        for (g = 0; g < 32; g = g + 1) begin : g_l
            if (OP == 0) begin : g_relu
                wire [8:0] x = ib_dat[9*g +: 9];
                assign f[9*g +: 9] = x[8] ? 9'd0 : x;
            end else if (OP == 1) begin : g_oq
                wire [8:0] x = ib_dat[9*g +: 9];
                wire [9:0] r = {x[8], x} + 10'd1;            // (x + 1) >> 1, 6 -> 5 frac bits
                assign f[8*g +: 8] = UMASK[g] ? {1'b0, r[7:1]} : r[8:1];
            end else begin : g_iq
                wire [7:0] x = ib_dat[8*g +: 8];
                assign f[8*g +: 8] = UMASK[g] ? {1'b0, x[6:0]} : x;
            end
        end
    endgenerate

    always @(posedge clk) begin
        if (rst) res_v <= 1'b0;
        else if (wen) res_v <= ib_filled;
        if (wen && ib_filled) res_d <= f;
    end
    tf_outbuf #(.W(RW)) u_ob (.clk(clk), .rst(rst), .ivld(res_v), .idat(res_d),
                              .vld(r_vld), .dat(r_dat), .rdy(r_rdy), .filled(ob_filled),
                              .filled_n(ob_filled_n));
endmodule

// ---------------------------------------------------------------------------
// SOP4 const-weight GEMM stage (query / key / value / attention_output / ffn1 / ffn2).  The core takes one
// A row per in_ready (RF 1: every cycle) and answers with out_valid / res_row.
//   * input buffer (tf_inbuf): one prefetched A row
//   * a_q = operand register: the core sees the current row on the cycle it is accepted and the held
//     copy otherwise
//   * res_v / res_d = the result register and its valid
//   * the stage stalls (wen low) while the result register holds a beat the output cannot take; core_en
//     = wen & ms stalls the core with it; `ms` (warm-up done) is low for one cycle after reset
// OUTBUF = 1: the result goes through a one-word output buffer into a FIFO;
// OUTBUF = 0: the result register drives the port directly (last stage).
// ---------------------------------------------------------------------------
module tf_gemm_cw #(
    parameter integer AW     = 128,
    parameter integer RW     = 128,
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
    // core_en is wen & ms.  With an output buffer it is the registered cen_q: the value wen & ms will have
    // next cycle, computed from this cycle's state, so the core's `en` net starts at a flip-flop.  The
    // last stage has no output buffer and its wen depends on the port's r_rdy in the same cycle, so there
    // core_en is combinational: (res_vn | r_rdy) & ms.
    reg  cen_q;
    wire ms_nx     = ms | wen;
    wire res_v_nx  = (wen & ms) ? c_out_valid : res_v;
    wire obf_nx    = ob_filled ? ~r_rdy : (res_v & ~r_rdy);
    assign core_en    = (OUTBUF != 0) ? cen_q : ((res_vn | r_rdy) & ms);
    assign c_in_valid = ib_filled & c_in_ready & core_en;
    assign c_a_row    = c_in_valid ? ib_dat : a_q;

    tf_inbuf #(.W(AW)) u_ib (.clk(clk), .rst(rst), .vld(a_vld), .dat(a_dat), .rdy(a_rdy),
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
            tf_outbuf #(.W(RW)) u_ob (.clk(clk), .rst(rst), .ivld(res_v), .idat(res_d),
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
// SOP4 two-operand GEMM stage (QK_h*, aV_h*): as tf_gemm_cw plus the B operand stream, which has its own
// input buffer and a b_q operand register.  B beats go to the core through b_beat / b_valid with no
// ready; tf_bfeed follows the core's load control cycle-exactly (it tracks the core's B-load state
// machine) and decides when a B beat is taken from the B buffer.  There is always an output buffer, so
// core_en is the registered cen_q (next cycle's wen & ms, as in tf_gemm_cw).
// ---------------------------------------------------------------------------
module tf_gemm_ab #(
    parameter integer AW = 64,
    parameter integer BW = 64,
    parameter integer RW = 240,
    parameter integer NB = 16,         // B beats per frame
    parameter integer M  = 16          // A rows per frame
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
    // cen_q = next cycle's wen & ms, computed from this cycle's state, so the core's `en` net starts at a
    // flip-flop.
    reg  cen_q;
    wire ms_nx     = ms | wen;
    wire res_v_nx  = (wen & ms) ? c_out_valid : res_v;
    wire obf_nx    = ob_filled ? ~r_rdy : (res_v & ~r_rdy);
    assign core_en    = cen_q;
    assign c_in_valid = ia_filled & c_in_ready & core_en;
    assign c_a_row    = c_in_valid ? ia_dat : a_q;
    assign c_b_beat   = c_b_valid ? ibb_dat : b_q;

    tf_inbuf #(.W(AW)) u_ia (.clk(clk), .rst(rst), .vld(a_vld), .dat(a_dat), .rdy(a_rdy),
                             .take(c_in_valid), .filled(ia_filled), .buf_dat(ia_dat));
    tf_inbuf #(.W(BW)) u_ib (.clk(clk), .rst(rst), .vld(b_vld), .dat(b_dat), .rdy(b_rdy),
                             .take(b_pop), .filled(ibb_filled), .buf_dat(ibb_dat));
    tf_bfeed #(.NLD(NB), .M(M)) u_bf (.clk(clk), .rst(rst), .en(core_en), .in_fire(c_in_valid),
        .src_valid(ibb_filled), .b_valid(c_b_valid), .src_pop(b_pop));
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
    tf_outbuf #(.W(RW)) u_ob (.clk(clk), .rst(rst), .ivld(res_v), .idat(res_d),
                              .vld(r_vld), .dat(r_dat), .rdy(r_rdy), .filled(ob_filled),
                              .filled_n(ob_filled_n));
endmodule

// ---------------------------------------------------------------------------------------------
// B-operand feeder for a runtime-B SOP4 core: follows the core's load control (NLD real B beats per
// frame, double-buffered weight sets, M rows per frame, one pass per row at KFold = NFold = 1).
// Frozen by `en`, like the core.
// ---------------------------------------------------------------------------------------------
module tf_bfeed #(
    parameter integer NLD = 16,
    parameter integer M   = 16
) (
    input  wire clk,
    input  wire rst,
    input  wire en,           // core stall: the feeder state freezes with the core
    input  wire in_fire,      // an A row is presented to the core this cycle (core in_ready & en)
    input  wire src_valid,    // a B beat is available in the B input buffer
    output wire b_valid,      // to the core
    output wire src_pop       // consume the B input buffer
);
    reg        loading, loading_d, busy, rd_set, wr_set;
    reg [1:0]  set_full;
    reg [4:0]  ld_idx;
    reg [4:0]  acc;
    wire frame_end = busy && (acc == 0);
    wire arm       = !loading && !loading_d && !set_full[wr_set];
    wire take      = loading && src_valid;
    assign b_valid = take & en;
    assign src_pop = take & en;
    always @(posedge clk) begin
        if (rst) begin
            loading <= 1'b1; loading_d <= 1'b0; busy <= 1'b0; rd_set <= 1'b0; wr_set <= 1'b0;
            set_full <= 2'b00; ld_idx <= 5'd0; acc <= 5'd0;
        end else if (en) begin
            if (arm) begin
                loading <= 1'b1; ld_idx <= 5'd0;
            end else if (take) begin
                if (ld_idx == NLD - 1) loading <= 1'b0;
                ld_idx <= ld_idx + 1'b1;
            end
            // set bookkeeping: the last write lands, then (same edge) the frame's last row releases its
            // set; the release wins when both touch the same set (the core's statement order).
            if (loading_d && !loading && frame_end && (wr_set == rd_set)) begin
                set_full[wr_set] <= 1'b0;
                wr_set <= ~wr_set; rd_set <= ~rd_set;
            end else begin
                if (loading_d && !loading) begin
                    set_full[wr_set] <= 1'b1;
                    wr_set <= ~wr_set;
                end
                if (frame_end) begin
                    set_full[rd_set] <= 1'b0;
                    rd_set <= ~rd_set;
                end
            end
            loading_d <= loading;
            if (in_fire) begin
                busy <= 1'b1;
                acc  <= (acc == M - 1) ? 5'd0 : acc + 1'b1;
            end else begin
                busy <= 1'b0;
            end
        end
    end
endmodule

// ---------------------------------------------------------------------------
// Softmax stage: input buffer -> loop pipeline -> result register -> output buffer.
//   * a counted loop of 16 row reads (`oswt` high, `t` counts) over a 17-register pipeline; `stg` is the
//     valid chain of registers R1..R16 and `res_v` the valid of R17, the result register;
//   * the loop only returns to the one-cycle `main` state once the pipeline is empty, so the next image
//     starts 1 + 16 + 17 = 34 cycles after the previous one (the 34-cycle image period);
//   * a pending read with an empty input buffer blocks the whole stage, as does a result the output
//     buffer cannot take.
// ---------------------------------------------------------------------------
module tf_softmax_stage (
    input  wire         clk,
    input  wire         rst,
    input  wire         a_vld,
    input  wire [239:0] a_dat,
    output wire         a_rdy,
    output wire         r_vld,
    output wire [127:0] r_dat,
    input  wire         r_rdy
);
    wire         ib_filled, ob_filled;
    wire [239:0] ib_dat;
    wire [127:0] res_d;
    reg          res_v;
    reg          loop;                  // 0: main (one cycle), 1: row loop
    reg          oswt;                  // a row read is pending in this cycle
    reg  [3:0]   t;
    reg  [15:0]  stg;                   // valid bits of R1..R16
    wire wen_out = ~res_v | ~ob_filled;
    wire wen     = wen_out & (~oswt | ib_filled);       // stage enable
    wire rd      = oswt & loop;
    wire tr0     = ~(oswt | (|stg));

    tf_inbuf #(.W(240)) u_ib (.clk(clk), .rst(rst), .vld(a_vld), .dat(a_dat), .rdy(a_rdy),
                              .take(rd & wen), .filled(ib_filled), .buf_dat(ib_dat));
    tf_softmax16 u_sm (.clk(clk), .en(wen), .in_row(ib_dat), .out_row(res_d));
    tf_outbuf #(.W(128)) u_ob (.clk(clk), .rst(rst), .ivld(res_v), .idat(res_d),
                               .vld(r_vld), .dat(r_dat), .rdy(r_rdy), .filled(ob_filled));
    always @(posedge clk) begin
        if (rst) begin
            loop <= 1'b0; oswt <= 1'b0; t <= 4'd0; stg <= 16'd0; res_v <= 1'b0;
        end else if (wen) begin
            loop  <= ~loop | ~tr0;
            oswt  <= loop ? (oswt & (t != 4'd15)) : 1'b1;
            if (oswt | ~loop) t <= loop ? t + 4'd1 : 4'd0;
            stg   <= {stg[14:0], rd};
            res_v <= stg[15];
        end
    end
endmodule

// ---------------------------------------------------------------------------------------------
// Softmax over 16 lanes of fixed<15,6> (9 fractional bits), stable table form, bit-exact to
// the model's stable table softmax (inp_norm and inv_inp are the intermediate quantizer types):
//   d_j   = xmax - x_j >= 0 into inp_norm ufixed<10,7,RND,WRAP> (3 frac): idx_j = ((d_j + 32) >> 6) & 1023
//   e_j   = exp_table[idx_j]                 (ufixed<10,1>, 9 frac, 1024 entries)
//   sum   = sum e_j (accum ufixed<22,5>, exact), into inv_inp ufixed<11,5,RND,WRAP> (6 frac):
//           code = ((sum + 4) >> 3) & 2047
//   inv   = inv_table[code]                  (ufixed<10,1>, 2048 entries)
//   out_j = (e_j * inv + 2048) >> 12, wrapped to fixed<8,2> (8 bits, 6 frac)
// Seventeen register stages R1..R17 after the input buffer:
//   R1..R4 row max (one comparator level each), R5 exp index, R6 exp ROM output,
//   R7..R9 sum (3 adder levels; R9 holds the rounded inverse-table index), R10 inverse ROM output,
//   R11 delay, R12 and R13 multiplier input registers, R14 product, R15 rounded high byte (the 8-bit
//   truncation is the wrap), R16 delay, R17 result.
// Every register freezes with `en` (stage stall).
// ---------------------------------------------------------------------------------------------
module tf_softmax16 (
    input  wire         clk,
    input  wire         en,
    input  wire [239:0] in_row,
    output reg  [127:0] out_row        // result register R17
);
    // max(a, b) as a subtract (carry-chain friendly): df = b - a; if df is negative a is larger, pick a,
    // otherwise pick b
    function signed [14:0] smax(input signed [14:0] a, input signed [14:0] b);
        reg signed [15:0] df;
        begin
            df = {b[14], b} - {a[14], a};
            smax = df[15] ? a : b;
        end
    endfunction
    genvar j;

    // R1..R4: row max, one comparator level per register (16 -> 8 -> 4 -> 2 -> 1), x travels along
    reg [239:0] x1_r, x2_r, x3_r, x4_r;
    reg signed [14:0] a1_r [0:7];
    reg signed [14:0] a2_r [0:3];
    reg signed [14:0] a3_r [0:1];
    reg signed [14:0] xmax_r;
    generate
        for (j = 0; j < 8; j = j + 1) begin : g_m1
            always @(posedge clk) if (en) a1_r[j] <= smax(in_row[30*j +: 15], in_row[30*j+15 +: 15]);
        end
        for (j = 0; j < 4; j = j + 1) begin : g_m2
            always @(posedge clk) if (en) a2_r[j] <= smax(a1_r[2*j], a1_r[2*j+1]);
        end
        for (j = 0; j < 2; j = j + 1) begin : g_m3
            always @(posedge clk) if (en) a3_r[j] <= smax(a2_r[2*j], a2_r[2*j+1]);
        end
    endgenerate
    always @(posedge clk) if (en) begin
        xmax_r <= smax(a3_r[0], a3_r[1]);
        x1_r <= in_row; x2_r <= x1_r; x3_r <= x2_r; x4_r <= x3_r;
    end

    // R5: exp index, idx = ((xmax - x + 32) >> 6) & 1023
    wire [159:0] idx_w;
    generate
        for (j = 0; j < 16; j = j + 1) begin : g_idx
            wire [15:0] d  = {xmax_r[14], xmax_r} - {x4_r[15*j+14], x4_r[15*j +: 15]};   // >= 0
            wire [15:0] dr = d + 16'd32;
            assign idx_w[10*j +: 10] = dr[15:6];
        end
    endgenerate
    reg [159:0] idx_r;
    always @(posedge clk) if (en) idx_r <= idx_w;

    // R6: exp ROM output
    wire [159:0] ex_w;
    generate
        for (j = 0; j < 16; j = j + 1) begin : g_exp
            tf_smx_exp_rom u_exp (.a(idx_r[10*j +: 10]), .d(ex_w[10*j +: 10]));
        end
    endgenerate
    reg [159:0] ex6_r;
    always @(posedge clk) if (en) ex6_r <= ex_w;

    // R7..R9: sum (16 -> 4 -> 2 -> 1), rounded into the inverse-table index
    reg [11:0] s7_r [0:3];
    reg [12:0] s8_r [0:1];
    reg [10:0] sidx_r;
    generate
        for (j = 0; j < 4; j = j + 1) begin : g_s7
            always @(posedge clk) if (en)
                s7_r[j] <= ex6_r[40*j +: 10] + ex6_r[40*j+10 +: 10] + ex6_r[40*j+20 +: 10] + ex6_r[40*j+30 +: 10];
        end
    endgenerate
    wire [13:0] s9_w = s8_r[0] + s8_r[1] + 14'd4;
    reg [159:0] ex7_r, ex8_r, ex9_r, ex10_r, ex11_r, ex12_r;
    always @(posedge clk) if (en) begin
        s8_r[0] <= s7_r[0] + s7_r[1];
        s8_r[1] <= s7_r[2] + s7_r[3];
        sidx_r  <= s9_w[13:3];
        ex7_r <= ex6_r; ex8_r <= ex7_r; ex9_r <= ex8_r; ex10_r <= ex9_r; ex11_r <= ex10_r; ex12_r <= ex11_r;
    end

    // R10: inverse ROM output; R11: delay register
    wire [9:0] inv_w;
    tf_smx_inv_rom u_inv (.a(sidx_r), .d(inv_w));
    reg [9:0] inv10_r, inv11_r;
    always @(posedge clk) if (en) begin
        inv10_r <= inv_w;
        inv11_r <= inv10_r;
    end

    // R12 (inverse copy per lane), R13 (exp value and inverse): multiplier input registers; R14: product;
    // R15: (product + 2048) >> 12 truncated to 8 bits; R16: delay register; R17: result
    reg [9:0]   mb12_r [0:15];
    reg [159:0] ma13_r;
    reg [9:0]   mb13_r [0:15];
    reg [319:0] z14_r;
    reg [127:0] o15_r, o16_r;
    generate
        for (j = 0; j < 16; j = j + 1) begin : g_mul
            wire [19:0] p = ma13_r[10*j +: 10] * mb13_r[j];
            always @(posedge clk) if (en) begin
                mb12_r[j] <= inv11_r;
                mb13_r[j] <= mb12_r[j];
                z14_r[20*j +: 20] <= p;
            end
            wire [19:0] z  = z14_r[20*j +: 20];
            wire [19:0] zr = z + 20'd2048;
            always @(posedge clk) if (en) o15_r[8*j +: 8] <= zr[19:12];
        end
    endgenerate
    always @(posedge clk) if (en) begin
        ma13_r  <= ex12_r;
        o16_r   <= o15_r;
        out_row <= o16_r;
    end
endmodule
