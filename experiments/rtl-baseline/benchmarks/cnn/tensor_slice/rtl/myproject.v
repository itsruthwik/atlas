`timescale 1ns/1ps
// RTL top for the cnn tensor_slice design (RF 1): the GEMMs are folded over output rows --
// conv1 MFold 13, conv2 MFold 8 / KFold 1, dense 1/1/1.  Eight stages joined by register FIFOs:
//
//   cnn_in -> im2col_conv1 -> [layer15 288b d1] -> gemm_conv1 -> [layer16 32b d4] -> relu1
//          -> [layer5 32b d4] -> im2col_conv2 -> [layer17 288b d1] -> gemm_conv2 -> [layer18 64b d4]
//          -> gap -> [layer10 64b d2] -> gemm_dense -> [layer19 90b d2] -> dense_oq -> layer14_out
//
// FIFO notation: [name width depth].  The top-level ports are unbuffered.  Core protocol (see
// cnn_stages.v):
//   conv1 core a_rows 320b = {32'd0, row}, 13 groups x 8 beats, 8 fresh rows per group (4 in the last);
//   conv2 core a_rows 320b = {32'd0, row}, 8 groups x 8 beats, 8 fresh rows per group;
//   dense core a_rows  64b = the GAP word, 8 beats, row on beat 0.
// Row K order: k = (kh*3+kw)*4 + c, byte k at [8k +: 8].

module myproject (
    input  wire         clk,
    input  wire         rst,

    input  wire [31:0]  cnn_in_rsc_dat,      // 4 x int8 (one pixel, frac 4)
    input  wire         cnn_in_rsc_vld,
    output wire         cnn_in_rsc_rdy,

    output wire [89:0]  layer14_out_rsc_dat, // 6 x int15 (fixed<15,6>)
    output wire         layer14_out_rsc_vld,
    input  wire         layer14_out_rsc_rdy
);
    // ---- channel wires: <name>_p* = stage output side, <name>_c* = consumer side of the pipe ----
    wire         l15_pv, l15_pr, l15_cv, l15_cr;  wire [287:0] l15_pd, l15_cd;
    wire         l16_pv, l16_pr, l16_cv, l16_cr;  wire [31:0]  l16_pd, l16_cd;
    wire         l5_pv,  l5_pr,  l5_cv,  l5_cr;   wire [31:0]  l5_pd,  l5_cd;
    wire         l17_pv, l17_pr, l17_cv, l17_cr;  wire [287:0] l17_pd, l17_cd;
    wire         l18_pv, l18_pr, l18_cv, l18_cr;  wire [63:0]  l18_pd, l18_cd;
    wire         l10_pv, l10_pr, l10_cv, l10_cr;  wire [63:0]  l10_pd, l10_cd;
    wire         l19_pv, l19_pr, l19_cv, l19_cr;  wire [89:0]  l19_pd, l19_cd;

    // ---- im2col_conv1 (12x12x4 -> 100 rows) ----
    cnn_im2col #(.IN_W(12), .IN_H(12), .INBUF(0)) u_im2col1 (
        .clk(clk), .rst(rst),
        .a_vld(cnn_in_rsc_vld), .a_dat(cnn_in_rsc_dat), .a_rdy(cnn_in_rsc_rdy),
        .r_vld(l15_pv), .r_dat(l15_pd), .r_rdy(l15_pr));
    cnn_pipe_reg #(.W(288), .DEPTH(1)) u_l15 (.clk(clk), .rst(rst),
        .din(l15_pd), .din_vld(l15_pv), .din_rdy(l15_pr),
        .dout(l15_cd), .dout_vld(l15_cv), .dout_rdy(l15_cr));

    // ---- gemm_conv1 ----
    wire [319:0] c1_a;
    wire         c1_iv, c1_en, c1_ov, c1_ol;
    wire [63:0]  c1_c;
    cnn_gemm_cw #(.AW(288), .CW(32), .OUTBUF(1), .BEATS(8), .NREAD(8), .NGRP(13), .LASTREAD(4),
                  .ROWS(8), .LASTOUT(4)) u_gemm1 (
        .clk(clk), .rst(rst),
        .a_vld(l15_cv), .a_dat(l15_cd), .a_rdy(l15_cr),
        .r_vld(l16_pv), .r_dat(l16_pd), .r_rdy(l16_pr),
        .core_a(c1_a[287:0]), .core_in_valid(c1_iv), .core_en(c1_en),
        .core_c(c1_c[31:0]), .core_ov(c1_ov));
    assign c1_a[319:288] = 32'd0;
    gemm_conv1_core u_conv1 (.clk(clk), .rst(rst), .en(c1_en), .a_rows(c1_a), .preload_valid(1'b0),
        .in_valid(c1_iv), .c_row(c1_c), .out_valid(c1_ov), .out_last(c1_ol));
    cnn_pipe_reg #(.W(32), .DEPTH(4)) u_l16 (.clk(clk), .rst(rst),
        .din(l16_pd), .din_vld(l16_pv), .din_rdy(l16_pr),
        .dout(l16_cd), .dout_vld(l16_cv), .dout_rdy(l16_cr));

    // ---- relu1 ----
    cnn_relu_stage u_relu1 (.clk(clk), .rst(rst),
        .a_vld(l16_cv), .a_dat(l16_cd), .a_rdy(l16_cr),
        .r_vld(l5_pv), .r_dat(l5_pd), .r_rdy(l5_pr));
    cnn_pipe_reg #(.W(32), .DEPTH(4)) u_l5 (.clk(clk), .rst(rst),
        .din(l5_pd), .din_vld(l5_pv), .din_rdy(l5_pr),
        .dout(l5_cd), .dout_vld(l5_cv), .dout_rdy(l5_cr));

    // ---- im2col_conv2 (10x10x4 -> 64 rows) ----
    cnn_im2col #(.IN_W(10), .IN_H(10), .INBUF(1)) u_im2col2 (
        .clk(clk), .rst(rst),
        .a_vld(l5_cv), .a_dat(l5_cd), .a_rdy(l5_cr),
        .r_vld(l17_pv), .r_dat(l17_pd), .r_rdy(l17_pr));
    cnn_pipe_reg #(.W(288), .DEPTH(1)) u_l17 (.clk(clk), .rst(rst),
        .din(l17_pd), .din_vld(l17_pv), .din_rdy(l17_pr),
        .dout(l17_cd), .dout_vld(l17_cv), .dout_rdy(l17_cr));

    // ---- gemm_conv2 ----
    wire [319:0] c2_a;
    wire         c2_iv, c2_en, c2_ov, c2_ol;
    wire [63:0]  c2_c;
    cnn_gemm_cw #(.AW(288), .CW(64), .OUTBUF(1), .BEATS(8), .NREAD(8), .NGRP(8), .LASTREAD(8),
                  .ROWS(8), .LASTOUT(8)) u_gemm2 (
        .clk(clk), .rst(rst),
        .a_vld(l17_cv), .a_dat(l17_cd), .a_rdy(l17_cr),
        .r_vld(l18_pv), .r_dat(l18_pd), .r_rdy(l18_pr),
        .core_a(c2_a[287:0]), .core_in_valid(c2_iv), .core_en(c2_en),
        .core_c(c2_c), .core_ov(c2_ov));
    assign c2_a[319:288] = 32'd0;
    gemm_conv2_core u_conv2 (.clk(clk), .rst(rst), .en(c2_en), .a_rows(c2_a), .preload_valid(1'b0),
        .in_valid(c2_iv), .c_row(c2_c), .out_valid(c2_ov), .out_last(c2_ol));
    cnn_pipe_reg #(.W(64), .DEPTH(4)) u_l18 (.clk(clk), .rst(rst),
        .din(l18_pd), .din_vld(l18_pv), .din_rdy(l18_pr),
        .dout(l18_cd), .dout_vld(l18_cv), .dout_rdy(l18_cr));

    // ---- gap ----
    cnn_gap_stage u_gap (.clk(clk), .rst(rst),
        .a_vld(l18_cv), .a_dat(l18_cd), .a_rdy(l18_cr),
        .r_vld(l10_pv), .r_dat(l10_pd), .r_rdy(l10_pr));
    cnn_pipe_reg #(.W(64), .DEPTH(2)) u_l10 (.clk(clk), .rst(rst),
        .din(l10_pd), .din_vld(l10_pv), .din_rdy(l10_pr),
        .dout(l10_cd), .dout_vld(l10_cv), .dout_rdy(l10_cr));

    // ---- gemm_dense ----
    wire [63:0]  d_a;
    wire         d_iv, d_en, d_ov, d_ol;
    wire [119:0] d_c;
    cnn_gemm_cw #(.AW(64), .CW(90), .OUTBUF(1), .BEATS(8), .NREAD(1), .NGRP(1), .LASTREAD(1),
                  .ROWS(1), .LASTOUT(1)) u_gemmd (
        .clk(clk), .rst(rst),
        .a_vld(l10_cv), .a_dat(l10_cd), .a_rdy(l10_cr),
        .r_vld(l19_pv), .r_dat(l19_pd), .r_rdy(l19_pr),
        .core_a(d_a), .core_in_valid(d_iv), .core_en(d_en),
        .core_c(d_c[89:0]), .core_ov(d_ov));
    gemm_dense_core u_dense (.clk(clk), .rst(rst), .en(d_en), .a_rows(d_a), .preload_valid(1'b0),
        .in_valid(d_iv), .c_row(d_c), .out_valid(d_ov), .out_last(d_ol));
    cnn_pipe_reg #(.W(90), .DEPTH(2)) u_l19 (.clk(clk), .rst(rst),
        .din(l19_pd), .din_vld(l19_pv), .din_rdy(l19_pr),
        .dout(l19_cd), .dout_vld(l19_cv), .dout_rdy(l19_cr));

    // ---- dense_oq -> top-level output ----
    cnn_dense_oq_stage u_oq (.clk(clk), .rst(rst),
        .a_vld(l19_cv), .a_dat(l19_cd), .a_rdy(l19_cr),
        .r_vld(layer14_out_rsc_vld), .r_dat(layer14_out_rsc_dat), .r_rdy(layer14_out_rsc_rdy));
endmodule
