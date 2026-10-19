// RTL top for the cnn sop4 design: QConv2D(12x12x4 -> 10x10x4, 3x3) -> LeakyReLU(1/16) ->
// QConv2D(10x10x4 -> 8x8x8, 3x3) -> GlobalAvgPool2D -> QDense(8 -> 6) -> dense_oq, with an im2col
// stage in front of each convolution.  conv1, conv2 and dense are all KFold 1 / NFold 1 (one row per
// cycle, through int_sop_accum_4 lanes:
// conv1 4 lanes x 9 chained blocks, conv2 8 lanes x 9, dense 6 lanes x 2).
//
// Ports:
//   cnn_in_rsc_{dat[31:0],vld,rdy}          one pixel per beat (4 x fixed<8,4>, channel c at [8c +: 8]),
//                                           raster order, 144 beats/frame
//   layer14_out_rsc_{dat[89:0],vld,rdy}     one beat per frame (6 x fixed<15,6>, lane n at [15n +: 15])
//   dat/vld/rdy handshake, synchronous active-high rst, no register slices on the ports.
//
// Structure: 8 stages joined by 7 register FIFOs (width x depth):
//   im2col_conv1 -[288 x1]- gemm_conv1 -[32 x4]- relu1 -[32 x4]- im2col_conv2 -[288 x1]- gemm_conv2
//   -[64 x4]- gap -[64 x2]- gemm_dense -[90 x2]- dense_oq -> port (no output FIFO)
// Stage blocks and FIFO cells are in cnn_stages.v / cnn_prims.v.
`timescale 1ns/1ps

module myproject (
    input  wire         clk,
    input  wire         rst,

    input  wire [31:0]  cnn_in_rsc_dat,
    input  wire         cnn_in_rsc_vld,
    output wire         cnn_in_rsc_rdy,

    output wire [89:0]  layer14_out_rsc_dat,
    output wire         layer14_out_rsc_vld,
    input  wire         layer14_out_rsc_rdy
);
    // ---- channel wires: <name>_p* on the producer side and <name>_c* on the consumer side of each FIFO
    wire [287:0] l15_pd, l15_cd;  wire l15_pv, l15_pr, l15_cv, l15_cr;
    wire [31:0]  l16_pd, l16_cd;  wire l16_pv, l16_pr, l16_cv, l16_cr;
    wire [31:0]  l5_pd,  l5_cd;   wire l5_pv,  l5_pr,  l5_cv,  l5_cr;
    wire [287:0] l17_pd, l17_cd;  wire l17_pv, l17_pr, l17_cv, l17_cr;
    wire [63:0]  l18_pd, l18_cd;  wire l18_pv, l18_pr, l18_cv, l18_cr;
    wire [63:0]  l10_pd, l10_cd;  wire l10_pv, l10_pr, l10_cv, l10_cr;
    wire [89:0]  l19_pd, l19_cd;  wire l19_pv, l19_pr, l19_cv, l19_cr;

    // ---- im2col_conv1 (12x12 -> 100 rows of K = 36); pixel read straight from the port
    cnn_im2col #(.IN_H(12), .IN_W(12), .INBUF(0)) u_im2col1 (
        .clk(clk), .rst(rst),
        .a_vld(cnn_in_rsc_vld), .a_dat(cnn_in_rsc_dat), .a_rdy(cnn_in_rsc_rdy),
        .r_vld(l15_pv), .r_dat(l15_pd), .r_rdy(l15_pr));
    cnn_pipe_reg #(.W(288), .DEPTH(1)) u_l15 (.clk(clk), .rst(rst),
        .din(l15_pd), .din_vld(l15_pv), .din_rdy(l15_pr),
        .dout(l15_cd), .dout_vld(l15_cv), .dout_rdy(l15_cr));

    // ---- gemm_conv1 (M100 K36 N4)
    wire c1_in_valid, c1_in_ready, c1_out_valid, c1_en;
    wire [287:0] c1_a_row;
    wire [31:0]  c1_res_row;
    cnn_gemm_stage #(.AW(288), .RW(32)) u_gemm1 (
        .clk(clk), .rst(rst),
        .a_vld(l15_cv), .a_dat(l15_cd), .a_rdy(l15_cr),
        .r_vld(l16_pv), .r_dat(l16_pd), .r_rdy(l16_pr),
        .c_in_ready(c1_in_ready), .c_out_valid(c1_out_valid), .c_res(c1_res_row),
        .core_en(c1_en), .c_in_valid(c1_in_valid), .c_a_row(c1_a_row));
    gemm_conv1_core u_conv1 (
        .clk(clk), .rst(rst), .en(c1_en),
        .in_valid(c1_in_valid), .in_ready(c1_in_ready), .a_row(c1_a_row),
        .out_valid(c1_out_valid), .res_row(c1_res_row));
    cnn_pipe_reg #(.W(32), .DEPTH(4)) u_l16 (.clk(clk), .rst(rst),
        .din(l16_pd), .din_vld(l16_pv), .din_rdy(l16_pr),
        .dout(l16_cd), .dout_vld(l16_cv), .dout_rdy(l16_cr));

    // ---- relu1
    cnn_ew_stage #(.MODE(1), .W(32), .OUTBUF(1)) u_relu1 (
        .clk(clk), .rst(rst),
        .a_vld(l16_cv), .a_dat(l16_cd), .a_rdy(l16_cr),
        .r_vld(l5_pv), .r_dat(l5_pd), .r_rdy(l5_pr));
    cnn_pipe_reg #(.W(32), .DEPTH(4)) u_l5 (.clk(clk), .rst(rst),
        .din(l5_pd), .din_vld(l5_pv), .din_rdy(l5_pr),
        .dout(l5_cd), .dout_vld(l5_cv), .dout_rdy(l5_cr));

    // ---- im2col_conv2 (10x10 -> 64 rows of K = 36)
    cnn_im2col #(.IN_H(10), .IN_W(10), .INBUF(1)) u_im2col2 (
        .clk(clk), .rst(rst),
        .a_vld(l5_cv), .a_dat(l5_cd), .a_rdy(l5_cr),
        .r_vld(l17_pv), .r_dat(l17_pd), .r_rdy(l17_pr));
    cnn_pipe_reg #(.W(288), .DEPTH(1)) u_l17 (.clk(clk), .rst(rst),
        .din(l17_pd), .din_vld(l17_pv), .din_rdy(l17_pr),
        .dout(l17_cd), .dout_vld(l17_cv), .dout_rdy(l17_cr));

    // ---- gemm_conv2 (M64 K36 N8)
    wire c2_in_valid, c2_in_ready, c2_out_valid, c2_en;
    wire [287:0] c2_a_row;
    wire [63:0]  c2_res_row;
    cnn_gemm_stage #(.AW(288), .RW(64)) u_gemm2 (
        .clk(clk), .rst(rst),
        .a_vld(l17_cv), .a_dat(l17_cd), .a_rdy(l17_cr),
        .r_vld(l18_pv), .r_dat(l18_pd), .r_rdy(l18_pr),
        .c_in_ready(c2_in_ready), .c_out_valid(c2_out_valid), .c_res(c2_res_row),
        .core_en(c2_en), .c_in_valid(c2_in_valid), .c_a_row(c2_a_row));
    gemm_conv2_core u_conv2 (
        .clk(clk), .rst(rst), .en(c2_en),
        .in_valid(c2_in_valid), .in_ready(c2_in_ready), .a_row(c2_a_row),
        .out_valid(c2_out_valid), .res_row(c2_res_row));
    cnn_pipe_reg #(.W(64), .DEPTH(4)) u_l18 (.clk(clk), .rst(rst),
        .din(l18_pd), .din_vld(l18_pv), .din_rdy(l18_pr),
        .dout(l18_cd), .dout_vld(l18_cv), .dout_rdy(l18_cr));

    // ---- gap (8x8x8 -> 8)
    cnn_gap_stage #(.NROWS(64)) u_gap (
        .clk(clk), .rst(rst),
        .a_vld(l18_cv), .a_dat(l18_cd), .a_rdy(l18_cr),
        .r_vld(l10_pv), .r_dat(l10_pd), .r_rdy(l10_pr));
    cnn_pipe_reg #(.W(64), .DEPTH(2)) u_l10 (.clk(clk), .rst(rst),
        .din(l10_pd), .din_vld(l10_pv), .din_rdy(l10_pr),
        .dout(l10_cd), .dout_vld(l10_cv), .dout_rdy(l10_cr));

    // ---- gemm_dense (M1 K8 N6)
    wire cd_in_valid, cd_in_ready, cd_out_valid, cd_en;
    wire [63:0] cd_a_row;
    wire [89:0] cd_res_row;
    cnn_gemm_stage #(.AW(64), .RW(90)) u_gemmd (
        .clk(clk), .rst(rst),
        .a_vld(l10_cv), .a_dat(l10_cd), .a_rdy(l10_cr),
        .r_vld(l19_pv), .r_dat(l19_pd), .r_rdy(l19_pr),
        .c_in_ready(cd_in_ready), .c_out_valid(cd_out_valid), .c_res(cd_res_row),
        .core_en(cd_en), .c_in_valid(cd_in_valid), .c_a_row(cd_a_row));
    gemm_dense_core u_dense (
        .clk(clk), .rst(rst), .en(cd_en),
        .in_valid(cd_in_valid), .in_ready(cd_in_ready), .a_row(cd_a_row),
        .out_valid(cd_out_valid), .res_row(cd_res_row));
    cnn_pipe_reg #(.W(90), .DEPTH(2)) u_l19 (.clk(clk), .rst(rst),
        .din(l19_pd), .din_vld(l19_pv), .din_rdy(l19_pr),
        .dout(l19_cd), .dout_vld(l19_cv), .dout_rdy(l19_cr));

    // ---- dense_oq -> port
    cnn_ew_stage #(.MODE(2), .W(90), .OUTBUF(0)) u_oq (
        .clk(clk), .rst(rst),
        .a_vld(l19_cv), .a_dat(l19_cd), .a_rdy(l19_cr),
        .r_vld(layer14_out_rsc_vld), .r_dat(layer14_out_rsc_dat), .r_rdy(layer14_out_rsc_rdy));
endmodule
