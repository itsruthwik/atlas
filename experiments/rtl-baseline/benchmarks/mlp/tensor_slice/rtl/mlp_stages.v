`timescale 1ns/1ps
// Dataflow stages of the mlp Tensor Slice design.  A GEMM stage is an input buffer (one word prefetched from
// the upstream FIFO, except for the port-fed stage), the stage control, a result register, and an output
// buffer in front of the next FIFO.  A stage freezes as a whole (`wen` low) when its result register holds
// a beat that the output buffer cannot take; that is also how the cores, which have no output backpressure,
// are stalled (through `en`).

// ---------------------------------------------------------------------------
// Tensor-slice const-weight GEMM stage.  One image (M = 1) is one core frame of NB gapless beats (NB =
// INPUT_BEATS of the core), counted by `c`.  The A row is presented on beat 0 only (the core keeps it) and
// the other beats carry a zero row with in_valid high.  Beat 0 needs a row from the input stream: without
// one the stage presents an idle beat (in_valid low) and retries, the counter holds.  The core emits one C
// pulse of CW bits per N group (NG per image, in order); groups 0..NG-2 are held in c_buf, the last one
// completes the result row, which is written to the result register.
//   * PORT = 1: the A stream is the top-level port, read directly (valid / data straight from the port,
//     ready = a row is needed and the stage is not frozen); PORT = 0: an input buffer (mlp_inbuf) sits
//     between the upstream FIFO and the stage.
//   * `ms` is one warm-up cycle after reset, `msg` a one-cycle-delayed copy of it that gates the core's
//     out_valid.
//   * wen = ~res_v | ~ob_filled (OUTBUF = 0: ~res_v | r_rdy, the result register drives the port) freezes
//     the stage and, through core_en = wen & ms, the core.
// ---------------------------------------------------------------------------
module mlp_gemm_ts #(
    parameter integer AW     = 512,    // A row bits (core a_rows)
    parameter integer CW     = 88,     // core c_row bits per N group
    parameter integer NG     = 4,      // N groups per row
    parameter integer NB     = 32,     // core beats per frame
    parameter integer PORT   = 1,
    parameter integer OUTBUF = 1
) (
    input  wire              clk,
    input  wire              rst,
    input  wire              a_vld,
    input  wire [AW-1:0]     a_dat,
    output wire              a_rdy,
    output wire              r_vld,
    output wire [NG*CW-1:0]  r_dat,
    input  wire              r_rdy,
    // core
    output wire [AW-1:0]     core_a,
    output wire              core_in_valid,
    output wire              core_en,
    input  wire [CW-1:0]     core_c,
    input  wire              core_ov
);
    localparam integer GW = (NG > 1) ? $clog2(NG) : 1;

    wire          ib_filled, ob_filled;
    wire [AW-1:0] ib_dat;
    reg           res_v;
    reg  [NG*CW-1:0] res_d;
    reg           ms, msg;
    reg  [5:0]    c;
    reg  [GW-1:0] o_g;
    reg  [(NG > 1 ? (NG-1)*CW : 1)-1:0] c_buf;

    wire wen    = (OUTBUF != 0) ? (~res_v | ~ob_filled) : (~res_v | r_rdy);
    wire a_need = ms & (c == 6'd0);
    wire a_have = (PORT != 0) ? a_vld : ib_filled;
    wire [AW-1:0] a_row = (PORT != 0) ? a_dat : ib_dat;
    wire take   = a_need & a_have;
    wire fed    = ~a_need | a_have;
    wire wrap   = ms & fed & (c == NB - 1);

    assign core_a        = take ? a_row : {AW{1'b0}};
    assign core_in_valid = fed;
    assign core_en       = wen & ms;

    generate
        if (PORT != 0) begin : g_port
            assign a_rdy = a_need & wen;
            assign ib_filled = 1'b0;
            assign ib_dat    = {AW{1'b0}};
        end else begin : g_ib
            mlp_inbuf #(.W(AW)) u_ib (.clk(clk), .rst(rst), .vld(a_vld), .dat(a_dat), .rdy(a_rdy),
                                      .take(take & wen), .filled(ib_filled), .buf_dat(ib_dat));
        end
    endgenerate

    wire ov     = core_ov & msg;
    wire last_g = (o_g == NG - 1);
    wire need_w = ov & last_g;

    integer gi;
    always @(posedge clk) begin
        if (rst) begin
            ms    <= 1'b0;
            msg   <= 1'b0;
            c     <= 6'd0;
            res_v <= 1'b0;
            o_g   <= {GW{1'b0}};
        end else if (wen) begin
            ms    <= 1'b1;
            msg   <= ms;
            c     <= (~ms | wrap) ? 6'd0 : (fed ? c + 6'd1 : c);
            res_v <= need_w;
            if (ov) o_g <= last_g ? {GW{1'b0}} : o_g + 1'b1;
        end
        if (wen && ov && !last_g) begin
            for (gi = 0; gi < NG - 1; gi = gi + 1)
                if (o_g == gi) c_buf[gi*CW +: CW] <= core_c;
        end
        if (wen && need_w) res_d <= (NG > 1) ? {core_c, c_buf} : core_c;
    end

    generate
        if (OUTBUF != 0) begin : g_ob
            mlp_outbuf #(.W(NG*CW)) u_ob (.clk(clk), .rst(rst), .ivld(res_v), .idat(res_d),
                                          .vld(r_vld), .dat(r_dat), .rdy(r_rdy), .filled(ob_filled));
        end else begin : g_nob
            assign ob_filled = 1'b0;
            assign r_vld     = res_v;
            assign r_dat     = res_d;
        end
    endgenerate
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

