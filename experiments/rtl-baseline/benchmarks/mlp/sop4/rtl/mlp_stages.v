`timescale 1ns/1ps
// Dataflow stages of the mlp SOP4 design.  A GEMM stage is an input buffer (one word prefetched from the
// upstream FIFO), the stage control, an operand-row register, a result register, and an output buffer in
// front of the next FIFO.  A stage freezes as a whole (`wen` low) when its result register holds a beat that
// the output buffer cannot take; that is also how the cores, which have no output backpressure, are stalled
// (through their `en` input).

// ---------------------------------------------------------------------------
// Const-weight GEMM stage (SOP4 core; mlp2 / mlp3).  KFold 1: the core takes one A row per in_ready
// and answers with out_valid / res_row.
//   * input buffer (mlp_inbuf): one word prefetched from the upstream FIFO
//   * a_q: operand-row register; the core sees the incoming row on the cycle it is accepted, the held
//     copy otherwise
//   * res_v / res_d: result register + valid
//   * the stage stalls (wen low) while the result register holds a beat the output cannot take; core_en
//     = wen & ms stalls the core with it; `ms` is one warm-up cycle after reset
// OUTBUF = 1: the result goes through a one-word output buffer (transparent while empty) into the next FIFO;
// OUTBUF = 0: the result register drives the output port (last stage).
// ---------------------------------------------------------------------------
module mlp_gemm_cm #(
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
    reg  [RW-1:0] res_d;
    reg  [AW-1:0] a_q;

    wire wen = (OUTBUF != 0) ? (~res_v | ~ob_filled) : (~res_v | r_rdy);
    assign core_en    = wen & ms;
    assign c_in_valid = ib_filled & c_in_ready & core_en;
    assign c_a_row    = c_in_valid ? ib_dat : a_q;

    mlp_inbuf #(.W(AW)) u_ib (.clk(clk), .rst(rst), .vld(a_vld), .dat(a_dat), .rdy(a_rdy),
                              .take(c_in_valid), .filled(ib_filled), .buf_dat(ib_dat));

    always @(posedge clk) begin
        if (rst) begin
            ms <= 1'b0; res_v <= 1'b0; a_q <= {AW{1'b0}};
        end else begin
            if (wen) ms <= 1'b1;
            if (core_en) begin
                a_q   <= c_a_row;
                res_v <= c_out_valid;
            end
        end
        if (core_en && c_out_valid) res_d <= c_res;
    end

    generate
        if (OUTBUF != 0) begin : g_ob
            mlp_outbuf #(.W(RW)) u_ob (.clk(clk), .rst(rst), .ivld(res_v), .idat(res_d),
                                       .vld(r_vld), .dat(r_dat), .rdy(r_rdy), .filled(ob_filled));
        end else begin : g_nob
            assign ob_filled = 1'b0;
            assign r_vld     = res_v;
            assign r_dat     = res_d;
        end
    endgenerate
endmodule

// ---------------------------------------------------------------------------
// First const-weight GEMM stage (mlp1): its A stream is the top-level port, read directly (valid / data
// straight from the port, no input buffer).  Otherwise as mlp_gemm_cm: operand-row register, result register
// + valid, output buffer; the stage stalls (`wen` low) while the result register holds a beat the output
// buffer cannot take, and stalls the core with it.  A row is admitted only on a cycle the core takes it
// (in_ready) and the stage is not frozen, so the port ready is core in_ready & wen.  There is no warm-up
// cycle: the stage is free-running from reset.
// ---------------------------------------------------------------------------
module mlp_gemm_port #(
    parameter integer AW = 512,
    parameter integer RW = 352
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
    wire          ob_filled;
    reg           res_v;
    reg  [RW-1:0] res_d;
    reg  [AW-1:0] a_q;

    assign core_en    = ~res_v | ~ob_filled;
    assign a_rdy      = c_in_ready & core_en;
    assign c_in_valid = a_vld & a_rdy;
    assign c_a_row    = c_in_valid ? a_dat : a_q;

    always @(posedge clk) begin
        if (rst) begin
            res_v <= 1'b0; a_q <= {AW{1'b0}};
        end else if (core_en) begin
            a_q   <= c_a_row;
            res_v <= c_out_valid;
        end
        if (core_en && c_out_valid) res_d <= c_res;
    end

    mlp_outbuf #(.W(RW)) u_ob (.clk(clk), .rst(rst), .ivld(res_v), .idat(res_d),
                               .vld(r_vld), .dat(r_dat), .rdy(r_rdy), .filled(ob_filled));
endmodule

// ---------------------------------------------------------------------------
// ReLU + requant stage (mlp_relu_stage).  Each row goes through a three-phase sequence (st / oi / oo):
//   idle   : no read pending (oi = 0)
//   oi = 1 : read the row from the input buffer (waits for it) and compute relu / round into the
//            result register
//   oo = 1 : the result register is written to the output buffer, then back to idle
// `wen` freezes the sequence, the pending read and the pending write together: the read needs a filled
// input buffer, the write an output buffer that is not holding a word.  `done` marks the write as already
// accepted while the read keeps the stage frozen.
// Per lane: relu (0 < x), keep the low 9 bits, round the last fractional bit: r[8:1] + r[0], 8 bits.
// ---------------------------------------------------------------------------
module mlp_relu_stage #(
    parameter integer NL = 32,
    parameter integer IW = 11
) (
    input  wire             clk,
    input  wire             rst,
    input  wire             a_vld,
    input  wire [NL*IW-1:0] a_dat,
    output wire             a_rdy,
    output wire             r_vld,
    output wire [NL*8-1:0]  r_dat,
    input  wire             r_rdy
);
    wire             ib_filled, ob_filled;
    wire [NL*IW-1:0] ib_dat;
    reg              st, oi, oo, done;
    reg  [NL*8-1:0]  res_d;

    wire ivld   = oo & ~done;
    wire acc    = ivld & ~ob_filled;
    wire wen_in = ~oi | ib_filled;
    wire wen_o  = ~oo | acc | done;
    wire wen    = wen_in & wen_o;

    wire [NL*8-1:0] relu;
    genvar g;
    generate
        for (g = 0; g < NL; g = g + 1) begin : g_l
            wire [IW-1:0] x = ib_dat[g*IW +: IW];
            wire          p = ~x[IW-1] & (|x);
            wire [8:0]    r = p ? x[8:0] : 9'd0;
            assign relu[g*8 +: 8] = r[8:1] + {7'd0, r[0]};
        end
    endgenerate

    mlp_inbuf #(.W(NL*IW)) u_ib (.clk(clk), .rst(rst), .vld(a_vld), .dat(a_dat), .rdy(a_rdy),
                                 .take(oi & wen), .filled(ib_filled), .buf_dat(ib_dat));
    always @(posedge clk) begin
        if (rst) begin
            st <= 1'b0; oi <= 1'b0; oo <= 1'b0;
        end else if (wen) begin
            st <= ~st | oi;
            oi <= ~st;
            oo <= oi;
        end
        if (rst) done <= 1'b0;
        else     done <= (done | acc) & ~(oo & wen);
        if (wen && oi) res_d <= relu;
    end
    mlp_outbuf #(.W(NL*8)) u_ob (.clk(clk), .rst(rst), .ivld(ivld), .idat(res_d),
                                 .vld(r_vld), .dat(r_dat), .rdy(r_rdy), .filled(ob_filled));
endmodule

