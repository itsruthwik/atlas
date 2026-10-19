`timescale 1ns/1ps
// Stage modules of the cnn design; the stream cells around them come from cnn_prims.v.  Each stage
// is a stage input buffer (cnn_inbuf: one prefetched word), a result register, and a stage output
// buffer (cnn_outbuf: transparent while empty, holds one word).  `wen = ~res_v | ~ob_filled` is the
// stage enable: the stage and its core freeze when the result register holds a beat the output
// buffer cannot take.  Exceptions: im2col_conv1 reads the top-level port directly (no input buffer)
// and dense_oq drives the top-level port directly (`wen = ~res_v | rdy`, the result register drives
// the port).

// ---------------------------------------------------------------------------
// cnn_im2col: 3x3 valid, stride 1.  One input pixel (4 channels x 8 bit) per step; once the 3x3
// window is full every step emits one 36-byte row, K = (kh*3+kw)*4 + c, oldest window row/column in
// the low bytes.  Register line buffers.
// INBUF = 0: the pixel comes straight from the port (a_rdy = wen); INBUF = 1: through an input
// buffer.  Rows go to the result register, then the output buffer.
// ---------------------------------------------------------------------------
module cnn_im2col #(
    parameter integer IN_W  = 12,
    parameter integer IN_H  = 12,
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
    localparam integer KH = 3, KW = 3;

    wire         ob_filled;
    reg          res_v;
    reg  [287:0] res_d;
    wire         wen = ~res_v | ~ob_filled;

    wire         px_vld;
    wire [31:0]  px_dat;
    wire         step;
    generate
        if (INBUF != 0) begin : g_ib
            wire        ib_avail;
            wire [31:0] ib_dat;
            cnn_inbuf #(.W(32)) u_ib (.clk(clk), .rst(rst), .vld(a_vld), .dat(a_dat), .rdy(a_rdy),
                                      .want(1'b1), .wen(wen), .avail(ib_avail), .buf_dat(ib_dat));
            assign px_vld = ib_avail;
            assign px_dat = ib_dat;
            assign step   = ib_avail & wen;
        end else begin : g_nib
            assign a_rdy  = wen;
            assign px_vld = a_vld;
            assign px_dat = a_dat;
            assign step   = a_vld & wen;
        end
    endgenerate

    reg [31:0] lb0 [0:IN_W-1];   // 2-row delay (oldest buffered row)
    reg [31:0] lb1 [0:IN_W-1];   // 1-row delay (previous row)
    reg [31:0] win [0:KH-1][0:KW-1];
    reg [3:0]  px, py;           // column / row of the current pixel

    wire window_full = (py >= KH-1) && (px >= KW-1);

    wire [31:0] n00 = win[0][1], n01 = win[0][2], n02 = lb0[0];
    wire [31:0] n10 = win[1][1], n11 = win[1][2], n12 = lb1[0];
    wire [31:0] n20 = win[2][1], n21 = win[2][2], n22 = px_dat;
    wire [287:0] row_word = {n22, n21, n20, n12, n11, n10, n02, n01, n00};

    always @(posedge clk) begin
        if (rst) begin
            px <= 4'd0;
            py <= 4'd0;
        end else if (step) begin
            if (px == IN_W-1) begin
                px <= 4'd0;
                py <= (py == IN_H-1) ? 4'd0 : py + 4'd1;
            end else begin
                px <= px + 4'd1;
            end
        end
        if (step) begin
            win[0][0] <= n00; win[0][1] <= n01; win[0][2] <= n02;
            win[1][0] <= n10; win[1][1] <= n11; win[1][2] <= n12;
            win[2][0] <= n20; win[2][1] <= n21; win[2][2] <= n22;
            lb1[IN_W-1] <= px_dat;
            lb0[IN_W-1] <= lb1[0];
        end
    end

    genvar gw;
    generate
        for (gw = 0; gw < IN_W - 1; gw = gw + 1) begin : lb_shift
            always @(posedge clk) begin
                if (step) begin
                    lb1[gw] <= lb1[gw+1];
                    lb0[gw] <= lb0[gw+1];
                end
            end
        end
    endgenerate

    always @(posedge clk) begin
        if (rst)      res_v <= 1'b0;
        else if (wen) res_v <= step & window_full;
        if (wen && step && window_full) res_d <= row_word;
    end

    cnn_outbuf #(.W(288)) u_ob (.clk(clk), .rst(rst), .ivld(res_v), .idat(res_d),
                                .vld(r_vld), .dat(r_dat), .rdy(r_rdy), .filled(ob_filled));
endmodule

// ---------------------------------------------------------------------------
// cnn_relu_stage: LeakyReLU, alpha = 1/16 on 4 lanes of fixed<8,6>:
//   x > 0 ? x : wrap8((x + 8) >>> 4).  Input buffer -> result register -> output buffer.
// ---------------------------------------------------------------------------
module cnn_relu_stage (
    input  wire         clk,
    input  wire         rst,
    input  wire         a_vld,
    input  wire [31:0]  a_dat,
    output wire         a_rdy,
    output wire         r_vld,
    output wire [31:0]  r_dat,
    input  wire         r_rdy
);
    function [7:0] lrelu;
        input [7:0] x;
        reg [3:0] s;
        begin
            s = x[7:4] + {3'd0, x[3]};                       // (x + 8) >>> 4, 4 bits suffice for x <= 0
            lrelu = ($signed(x) > 0) ? x : {{4{s[3]}}, s};
        end
    endfunction

    wire         ib_filled, ob_filled;
    wire [31:0]  ib_dat;
    reg          res_v;
    reg  [31:0]  res_d;
    wire         wen = ~res_v | ~ob_filled;

    cnn_inbuf #(.W(32)) u_ib (.clk(clk), .rst(rst), .vld(a_vld), .dat(a_dat), .rdy(a_rdy),
                              .want(1'b1), .wen(wen), .avail(ib_filled), .buf_dat(ib_dat));
    always @(posedge clk) begin
        if (rst)      res_v <= 1'b0;
        else if (wen) res_v <= ib_filled;
        if (wen && ib_filled)
            res_d <= {lrelu(ib_dat[31:24]), lrelu(ib_dat[23:16]), lrelu(ib_dat[15:8]), lrelu(ib_dat[7:0])};
    end
    cnn_outbuf #(.W(32)) u_ob (.clk(clk), .rst(rst), .ivld(res_v), .idat(res_d),
                               .vld(r_vld), .dat(r_dat), .rdy(r_rdy), .filled(ob_filled));
endmodule

// ---------------------------------------------------------------------------
// cnn_gemm_cw: const-weight GEMM stage around a generated core.  One call per cycle; a group is BEATS contiguous in_valid beats.
// Beats t < NREAD of a group (pass 0) need a fresh A row from the input buffer; the last group of a frame
// reads only LASTREAD rows.  A beat that needs a row and finds the buffer empty is an idle beat
// (in_valid low, the core pauses) and is retried; the other beats (replay beats, padding rows) go out
// with in_valid high and a zero row.  The core emits ROWS rows per group; the rows of the last group at or
// above LASTOUT are padding and dropped.  The cores have no output backpressure: the stage is frozen
// through `wen` (core `en` included).  OUTBUF = 0: the result register drives the port
// (`wen = ~res_v | r_rdy`).
//   conv1: 13 groups x 8 beats, 8 rows read (4 in the last group), core rows 8 (4 kept in the last)
//   conv2:  8 groups x 8 beats (RF 1: no K replay), 8 rows read
//   dense:  1 group  x  8 beats, 1 row read
// ---------------------------------------------------------------------------
module cnn_gemm_cw #(
    parameter integer AW       = 288,
    parameter integer CW       = 32,
    parameter integer OUTBUF   = 1,
    parameter integer BEATS    = 8,
    parameter integer NREAD    = 8,
    parameter integer NGRP     = 13,
    parameter integer LASTREAD = 4,
    parameter integer ROWS     = 8,
    parameter integer LASTOUT  = 4
) (
    input  wire          clk,
    input  wire          rst,
    input  wire          a_vld,
    input  wire [AW-1:0] a_dat,
    output wire          a_rdy,
    output wire          r_vld,
    output wire [CW-1:0] r_dat,
    input  wire          r_rdy,
    // core
    output wire [AW-1:0] core_a,
    output wire          core_in_valid,
    output wire          core_en,
    input  wire [CW-1:0] core_c,
    input  wire          core_ov
);
    wire          ib_filled;
    wire [AW-1:0] ib_dat;
    wire          ob_filled;
    reg           res_v;
    reg  [CW-1:0] res_d;
    reg           ms, msg;
    reg  [4:0]    t;
    reg  [3:0]    g;
    reg  [3:0]    o_row;
    reg  [3:0]    o_g;

    wire wen     = (OUTBUF != 0) ? (~res_v | ~ob_filled) : (~res_v | r_rdy);
    wire last_g  = (g == NGRP-1);
    wire a_need  = ms & (t < NREAD) & ~(last_g & (t >= LASTREAD));
    wire take    = a_need & ib_filled;
    wire fed     = ~a_need | ib_filled;
    wire wrap    = ms & fed & (t == BEATS-1);

    assign core_a        = take ? ib_dat : {AW{1'b0}};
    assign core_in_valid = fed;
    assign core_en       = wen & ms;

    cnn_inbuf #(.W(AW)) u_ib (.clk(clk), .rst(rst), .vld(a_vld), .dat(a_dat), .rdy(a_rdy),
                              .want(a_need), .wen(wen), .avail(ib_filled), .buf_dat(ib_dat));

    wire ov     = core_ov & msg;
    wire drop   = (o_g == NGRP-1) & (o_row >= LASTOUT);
    wire need_w = ov & ~drop;

    always @(posedge clk) begin
        if (rst) begin
            ms    <= 1'b0;
            msg   <= 1'b0;
            t     <= 5'd0;
            g     <= 4'd0;
            res_v <= 1'b0;
            o_row <= 4'd0;
            o_g   <= 4'd0;
        end else if (wen) begin
            ms    <= 1'b1;
            msg   <= ms;
            t     <= (~ms | wrap) ? 5'd0 : (fed ? t + 5'd1 : t);
            if (wrap) g <= last_g ? 4'd0 : g + 4'd1;
            res_v <= need_w;
            if (ov) begin
                if (o_row == ROWS-1) begin
                    o_row <= 4'd0;
                    o_g   <= (o_g == NGRP-1) ? 4'd0 : o_g + 4'd1;
                end else begin
                    o_row <= o_row + 4'd1;
                end
            end
        end
        if (wen && need_w) res_d <= core_c;
    end

    generate
        if (OUTBUF != 0) begin : g_ob
            cnn_outbuf #(.W(CW)) u_ob (.clk(clk), .rst(rst), .ivld(res_v), .idat(res_d),
                                       .vld(r_vld), .dat(r_dat), .rdy(r_rdy), .filled(ob_filled));
        end else begin : g_nob
            assign ob_filled = 1'b0;
            assign r_vld     = res_v;
            assign r_dat     = res_d;
        end
    endgenerate
endmodule

// ---------------------------------------------------------------------------
// cnn_gap_stage: global average pooling over the 64 conv2 rows of a frame, 8 channels of fixed<8,6>;
// out = wrap8((sum + 8) >>> 4) (sum frac 2 / 64 -> frac 4).  Only sum[11:3] reaches the output, so
// the 16-bit accumulators are wider than strictly needed.  One row per step, one result
// beat per frame.  Input buffer -> result register -> output buffer.
// ---------------------------------------------------------------------------
module cnn_gap_stage (
    input  wire         clk,
    input  wire         rst,
    input  wire         a_vld,
    input  wire [63:0]  a_dat,
    output wire         a_rdy,
    output wire         r_vld,
    output wire [63:0]  r_dat,
    input  wire         r_rdy
);
    localparam integer NPIX = 64;

    wire         ib_filled, ob_filled;
    wire [63:0]  ib_dat;
    reg          res_v;
    reg  [63:0]  res_d;
    wire         wen  = ~res_v | ~ob_filled;
    wire         step = ib_filled & wen;

    cnn_inbuf #(.W(64)) u_ib (.clk(clk), .rst(rst), .vld(a_vld), .dat(a_dat), .rdy(a_rdy),
                              .want(1'b1), .wen(wen), .avail(ib_filled), .buf_dat(ib_dat));

    reg signed [15:0] acc [0:7];
    reg [6:0]         cnt;
    wire              last = (cnt == NPIX-1);

    wire signed [15:0] sum [0:7];
    wire [63:0]        avg;
    genvar c;
    generate
        for (c = 0; c < 8; c = c + 1) begin : g_ch
            assign sum[c] = acc[c] + {{8{ib_dat[8*c+7]}}, ib_dat[8*c +: 8]};
            wire signed [31:0] r = ({{16{sum[c][15]}}, sum[c]} + 32'sd8) >>> 4;
            assign avg[8*c +: 8] = r[7:0];
        end
    endgenerate

    integer i;
    always @(posedge clk) begin
        if (rst) begin
            cnt   <= 7'd0;
            res_v <= 1'b0;
            for (i = 0; i < 8; i = i + 1) acc[i] <= 16'sd0;
        end else if (wen) begin
            res_v <= step & last;
            if (step) begin
                if (last) begin
                    cnt <= 7'd0;
                    for (i = 0; i < 8; i = i + 1) acc[i] <= 16'sd0;
                end else begin
                    cnt <= cnt + 7'd1;
                    for (i = 0; i < 8; i = i + 1) acc[i] <= sum[i];
                end
            end
        end
        if (wen && step && last) res_d <= avg;
    end

    cnn_outbuf #(.W(64)) u_ob (.clk(clk), .rst(rst), .ivld(res_v), .idat(res_d),
                               .vld(r_vld), .dat(r_dat), .rdy(r_rdy), .filled(ob_filled));
endmodule

// ---------------------------------------------------------------------------
// cnn_dense_oq_stage: output requantisation, fixed<15,5> (frac 10) -> fixed<14,5>/<15,6> (frac 9),
// rounded; lanes 0, 1, 3 wrap to 14 bits and sign-extend.  Input buffer -> result register driving
// the port.
// ---------------------------------------------------------------------------
module cnn_dense_oq_stage (
    input  wire         clk,
    input  wire         rst,
    input  wire         a_vld,
    input  wire [89:0]  a_dat,
    output wire         a_rdy,
    output wire         r_vld,
    output wire [89:0]  r_dat,
    input  wire         r_rdy
);
    wire         ib_filled;
    wire [89:0]  ib_dat;
    reg          res_v;
    reg  [89:0]  res_d;
    wire         wen = ~res_v | r_rdy;

    wire [89:0] q;
    genvar l;
    generate
        for (l = 0; l < 6; l = l + 1) begin : g_l
            wire signed [15:0] ext = {ib_dat[15*l+14], ib_dat[15*l +: 15]} + 16'sd1;
            if (l == 0 || l == 1 || l == 3) begin : g_w14
                assign q[15*l +: 15] = {ext[14], ext[14:1]};         // wrap to 14 bits, sign-extend
            end else begin : g_w15
                assign q[15*l +: 15] = ext[15:1];
            end
        end
    endgenerate

    cnn_inbuf #(.W(90)) u_ib (.clk(clk), .rst(rst), .vld(a_vld), .dat(a_dat), .rdy(a_rdy),
                              .want(1'b1), .wen(wen), .avail(ib_filled), .buf_dat(ib_dat));
    always @(posedge clk) begin
        if (rst)      res_v <= 1'b0;
        else if (wen) res_v <= ib_filled;
        if (wen && ib_filled) res_d <= q;
    end
    assign r_vld = res_v;
    assign r_dat = res_d;
endmodule
