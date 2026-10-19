`timescale 1ns/1ps
// Dataflow stages of the cnn designs.  Each stage is an input buffer (one prefetched word; the first
// stage reads the port directly), the stage control, a result register, and an output buffer in front
// of the next FIFO (the last stage's result register drives the output port).  A stage freezes as a
// whole (`wen` low) when its result register holds a beat that the output buffer cannot take; the
// GEMM cores, which have no output backpressure, are stalled the same way through their `en` input.

// ---------------------------------------------------------------------------
// im2col stage (3x3 valid, stride 1, 4 channels): every pixel beat updates two line buffers and the
// 3x3 window; once the window is complete each beat forms one 288-bit K-row
// (k = (kh*3+kw)*4+c at [8k +: 8]) into the result register.  INBUF = 0: the pixel comes straight
// from the port (ready = stage enable); INBUF = 1: through an input buffer.
// ---------------------------------------------------------------------------
module cnn_im2col #(
    parameter integer IN_H  = 12,
    parameter integer IN_W  = 12,
    parameter integer INBUF = 0
) (
    input  wire         clk,
    input  wire         rst,
    input  wire         a_vld,
    input  wire [31:0]  a_dat,
    output wire         a_rdy,
    output wire         r_vld,
    output wire [287:0] r_dat,
    input  wire         r_rdy
);
    wire         ob_filled;
    reg          res_v;
    reg  [287:0] res_d;
    wire         wen = ~res_v | ~ob_filled;

    wire        pv, take;
    wire [31:0] pd;
    generate
        if (INBUF != 0) begin : g_ib
            wire        ib_filled;
            wire [31:0] ib_dat;
            assign take = ib_filled & wen;
            assign pv   = ib_filled;
            assign pd   = ib_dat;
            cnn_inbuf #(.W(32)) u_ib (.clk(clk), .rst(rst), .vld(a_vld), .dat(a_dat), .rdy(a_rdy),
                                      .take(take), .filled(ib_filled), .buf_dat(ib_dat));
        end else begin : g_nib
            assign take = a_vld & wen;
            assign pv   = a_vld;
            assign pd   = a_dat;
            assign a_rdy = wen;
        end
    endgenerate

    localparam integer KH = 3, KW = 3;
    reg [31:0] lb_0 [0:IN_W-1];   // 2-row delay
    reg [31:0] lb_1 [0:IN_W-1];   // 1-row delay
    reg [31:0] win  [0:KH-1][0:KW-1];
    reg [3:0]  px, py;

    wire window_full = (py >= KH-1) && (px >= KW-1);
    wire [31:0] n_00 = win[0][1], n_01 = win[0][2], n_02 = lb_0[0];
    wire [31:0] n_10 = win[1][1], n_11 = win[1][2], n_12 = lb_1[0];
    wire [31:0] n_20 = win[2][1], n_21 = win[2][2], n_22 = pd;
    wire [287:0] row_word = {n_22, n_21, n_20, n_12, n_11, n_10, n_02, n_01, n_00};

    always @(posedge clk) begin
        if (rst) begin
            px <= 4'd0; py <= 4'd0;
        end else if (take) begin
            if (px + 1 == IN_W) begin
                px <= 4'd0; py <= (py + 1 == IN_H) ? 4'd0 : py + 4'd1;
            end else begin
                px <= px + 4'd1;
            end
        end
        if (take) begin
            win[0][0] <= n_00; win[0][1] <= n_01; win[0][2] <= n_02;
            win[1][0] <= n_10; win[1][1] <= n_11; win[1][2] <= n_12;
            win[2][0] <= n_20; win[2][1] <= n_21; win[2][2] <= n_22;
            lb_1[IN_W-1] <= pd;
            lb_0[IN_W-1] <= lb_1[0];
        end
    end
    genvar gw;
    generate
        for (gw = 0; gw < IN_W - 1; gw = gw + 1) begin : lb_shift
            always @(posedge clk) begin
                if (take) begin
                    lb_1[gw] <= lb_1[gw+1];
                    lb_0[gw] <= lb_0[gw+1];
                end
            end
        end
    endgenerate

    always @(posedge clk) begin
        if (rst) res_v <= 1'b0;
        else if (wen) res_v <= take & window_full;
        if (wen && take && window_full) res_d <= row_word;
    end

    cnn_outbuf #(.W(288)) u_ob (.clk(clk), .rst(rst), .ivld(res_v), .idat(res_d),
                                .vld(r_vld), .dat(r_dat), .rdy(r_rdy), .filled(ob_filled));
endmodule

// ---------------------------------------------------------------------------
// Element-wise stage: input buffer -> transform -> result register -> output buffer (OUTBUF = 1) or
// -> port (OUTBUF = 0).
//   MODE 1: LeakyReLU alpha 1/16 on 4 x 8-bit lanes: x > 0 ? x : sext4((x >>> 4) + x[3])
//   MODE 2: dense_oq on 6 x 15-bit lanes: (x >>> 1) + x[0]; lanes 0, 1 and 3 wrap to 14 bits and
//           sign-extend, lanes 2, 4 and 5 keep 15 bits
// ---------------------------------------------------------------------------
module cnn_ew_stage #(
    parameter integer MODE   = 1,
    parameter integer W      = 32,
    parameter integer OUTBUF = 1
) (
    input  wire         clk,
    input  wire         rst,
    input  wire         a_vld,
    input  wire [W-1:0] a_dat,
    output wire         a_rdy,
    output wire         r_vld,
    output wire [W-1:0] r_dat,
    input  wire         r_rdy
);
    wire         ib_filled, ob_filled;
    wire [W-1:0] ib_dat;
    reg          res_v;
    reg  [W-1:0] res_d;
    wire         wen = (OUTBUF != 0) ? (~res_v | ~ob_filled) : (~res_v | r_rdy);

    cnn_inbuf #(.W(W)) u_ib (.clk(clk), .rst(rst), .vld(a_vld), .dat(a_dat), .rdy(a_rdy),
                             .take(ib_filled & wen), .filled(ib_filled), .buf_dat(ib_dat));

    reg [W-1:0] y;
    integer i;
    reg signed [7:0] x8;
    reg [3:0]  s4;
    reg signed [14:0] x15;
    reg [14:0] t15;
    always @* begin
        y = ib_dat;
        if (MODE == 1) begin
            for (i = 0; i < 4; i = i + 1) begin
                x8 = ib_dat[8*i +: 8];
                s4 = x8[7:4] + {3'b000, x8[3]};
                y[8*i +: 8] = (x8 > 0) ? x8 : {{4{s4[3]}}, s4};
            end
        end else if (MODE == 2) begin
            for (i = 0; i < 6; i = i + 1) begin
                x15 = ib_dat[15*i +: 15];
                t15 = {x15[14], x15[14:1]} + {14'd0, x15[0]};
                if (i == 0 || i == 1 || i == 3) y[15*i +: 15] = {t15[13], t15[13:0]};
                else                            y[15*i +: 15] = t15;
            end
        end
    end

    always @(posedge clk) begin
        if (rst) res_v <= 1'b0;
        else if (wen) res_v <= ib_filled;
        if (wen && ib_filled) res_d <= y;
    end

    generate
        if (OUTBUF != 0) begin : g_ob
            cnn_outbuf #(.W(W)) u_ob (.clk(clk), .rst(rst), .ivld(res_v), .idat(res_d),
                                      .vld(r_vld), .dat(r_dat), .rdy(r_rdy), .filled(ob_filled));
        end else begin : g_nob
            assign ob_filled = 1'b0;
            assign r_vld     = res_v;
            assign r_dat     = res_d;
        end
    endgenerate
endmodule

// ---------------------------------------------------------------------------
// Const-weight GEMM stage (conv1 / conv2 / dense) around a generated core.  The core takes one A row
// per in_ready and answers with out_valid / res_row; it has no output backpressure.
//   * input buffer (cnn_inbuf): holds the incoming row until the core accepts it
//   * a_q: operand register; the core sees the incoming row on the cycle it is accepted, the held
//     copy otherwise
//   * res_v / res_d: result register + valid
//   * the stage stalls (wen low) while the result register holds a beat the output buffer cannot
//     take; core_en = wen & ms stalls the core with it; `ms` is one warm-up cycle after reset
// ---------------------------------------------------------------------------
module cnn_gemm_stage #(
    parameter integer AW = 288,
    parameter integer RW = 32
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

    wire wen = ~res_v | ~ob_filled;
    assign core_en    = wen & ms;
    assign c_in_valid = ib_filled & c_in_ready & core_en;
    assign c_a_row    = c_in_valid ? ib_dat : a_q;

    cnn_inbuf #(.W(AW)) u_ib (.clk(clk), .rst(rst), .vld(a_vld), .dat(a_dat), .rdy(a_rdy),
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

    cnn_outbuf #(.W(RW)) u_ob (.clk(clk), .rst(rst), .ivld(res_v), .idat(res_d),
                               .vld(r_vld), .dat(r_dat), .rdy(r_rdy), .filled(ob_filled));
endmodule

// ---------------------------------------------------------------------------
// Global average pooling stage (8x8x8 -> 8): the 64 rows of a frame are accumulated per channel in
// 12-bit registers (enough, because only sum[11:3] reaches the output, so the sum matters modulo 2^12);
// the last row completes the sum and the result register takes (sum >> 4) + sum[3], wrapped to 8 bits.
// ---------------------------------------------------------------------------
module cnn_gap_stage #(
    parameter integer NROWS = 64
) (
    input  wire        clk,
    input  wire        rst,
    input  wire        a_vld,
    input  wire [63:0] a_dat,
    output wire        a_rdy,
    output wire        r_vld,
    output wire [63:0] r_dat,
    input  wire        r_rdy
);
    wire        ib_filled, ob_filled;
    wire [63:0] ib_dat;
    reg         res_v;
    reg  [63:0] res_d;
    wire        wen  = ~res_v | ~ob_filled;
    wire        take = ib_filled & wen;

    cnn_inbuf #(.W(64)) u_ib (.clk(clk), .rst(rst), .vld(a_vld), .dat(a_dat), .rdy(a_rdy),
                              .take(take), .filled(ib_filled), .buf_dat(ib_dat));

    reg [11:0] acc [0:7];
    reg [6:0]  cnt;
    wire       last = (cnt == NROWS-1);
    reg [11:0] nxt [0:7];
    integer k;
    always @* begin
        for (k = 0; k < 8; k = k + 1)
            nxt[k] = acc[k] + {{4{ib_dat[8*k+7]}}, ib_dat[8*k +: 8]};
    end

    integer j;
    always @(posedge clk) begin
        if (rst) begin
            cnt  <= 7'd0;
            res_v <= 1'b0;
        end else begin
            if (wen) res_v <= take & last;
            if (take) cnt <= last ? 7'd0 : cnt + 7'd1;
        end
        if (rst) begin
            for (j = 0; j < 8; j = j + 1) acc[j] <= 12'd0;
        end else if (take) begin
            for (j = 0; j < 8; j = j + 1) acc[j] <= last ? 12'd0 : nxt[j];
        end
        if (wen && take && last)
            for (j = 0; j < 8; j = j + 1) res_d[8*j +: 8] <= nxt[j][11:4] + {7'd0, nxt[j][3]};
    end

    cnn_outbuf #(.W(64)) u_ob (.clk(clk), .rst(rst), .ivld(res_v), .idat(res_d),
                               .vld(r_vld), .dat(r_dat), .rdy(r_rdy), .filled(ob_filled));
endmodule
