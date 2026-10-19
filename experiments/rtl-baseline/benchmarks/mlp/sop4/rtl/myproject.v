// RTL top for the mlp SOP4 design (RF 1): 3 x Dense (+ ReLU on the first two), mlp1 1x64x32,
// mlp2 1x32x16, mlp3 1x16x8, KFold 1 / NFold 1 on every layer (one row per cycle into each core).
//
// Ports: one rsc stream in (512 b = 64 x fixed<8,4>, element k at [8k +: 8]) and one rsc stream out
// (120 b = 8 x fixed<15,6>, lane n at [15n +: 15]), dat/vld/rdy, one beat per frame each way,
// synchronous active-high rst, no register slices on the ports.
//
// Five stages joined by 2-deep register FIFOs (mlp_pipe_reg):
//   in -> gemm_mlp1 -> l13 (352 b) -> mlp1_relu -> l4 (256 b)
//      -> gemm_mlp2 -> l14 (192 b) -> mlp2_relu -> l8 (128 b)
//      -> gemm_mlp3 -> out (the result register drives the port, no output FIFO).
// Buffering per stage is described in mlp_stages.v; gemm_mlp1 reads the port directly, with no input buffer.
// The cores (gemm_mlp*_core.sv, int_sop_accum_4) are generated; they have no output backpressure and the stage
// stalls them through `en`.
`timescale 1ns/1ps

module myproject (
    input  wire         clk,
    input  wire         rst,

    input  wire [511:0] mlp_in_rsc_dat,
    input  wire         mlp_in_rsc_vld,
    output wire         mlp_in_rsc_rdy,

    output wire [119:0] layer15_out_rsc_dat,
    output wire         layer15_out_rsc_vld,
    input  wire         layer15_out_rsc_rdy
);
    // ---- gemm_mlp1 ----
    wire [351:0] s1_d;  wire s1_v, s1_r;
    wire         c1_en, c1_iv, c1_ir, c1_ov;
    wire [511:0] c1_a;
    wire [351:0] c1_res;
    mlp_gemm_port #(.AW(512), .RW(352)) u_s1 (.clk(clk), .rst(rst),
        .a_vld(mlp_in_rsc_vld), .a_dat(mlp_in_rsc_dat), .a_rdy(mlp_in_rsc_rdy),
        .r_vld(s1_v), .r_dat(s1_d), .r_rdy(s1_r),
        .c_in_ready(c1_ir), .c_out_valid(c1_ov), .c_res(c1_res), .core_en(c1_en), .c_in_valid(c1_iv), .c_a_row(c1_a));
    gemm_mlp1_core u_c1 (.clk(clk), .rst(rst), .en(c1_en), .in_valid(c1_iv), .in_ready(c1_ir),
        .a_row(c1_a), .out_valid(c1_ov), .res_row(c1_res));

    wire [351:0] l13_d; wire l13_v, l13_r;
    mlp_pipe_reg #(.W(352), .DEPTH(2)) u_l13 (.clk(clk), .rst(rst),
        .din(s1_d), .din_vld(s1_v), .din_rdy(s1_r), .dout(l13_d), .dout_vld(l13_v), .dout_rdy(l13_r));

    // ---- mlp1_relu ----
    wire [255:0] r1_d;  wire r1_v, r1_r;
    mlp_relu_stage #(.NL(32), .IW(11)) u_r1 (.clk(clk), .rst(rst),
        .a_vld(l13_v), .a_dat(l13_d), .a_rdy(l13_r), .r_vld(r1_v), .r_dat(r1_d), .r_rdy(r1_r));

    wire [255:0] l4_d; wire l4_v, l4_r;
    mlp_pipe_reg #(.W(256), .DEPTH(2)) u_l4 (.clk(clk), .rst(rst),
        .din(r1_d), .din_vld(r1_v), .din_rdy(r1_r), .dout(l4_d), .dout_vld(l4_v), .dout_rdy(l4_r));

    // ---- gemm_mlp2 ----
    wire [191:0] s2_d;  wire s2_v, s2_r;
    wire         c2_en, c2_iv, c2_ir, c2_ov;
    wire [255:0] c2_a;
    wire [191:0] c2_res;
    mlp_gemm_cm #(.AW(256), .RW(192), .OUTBUF(1)) u_s2 (.clk(clk), .rst(rst),
        .a_vld(l4_v), .a_dat(l4_d), .a_rdy(l4_r),
        .r_vld(s2_v), .r_dat(s2_d), .r_rdy(s2_r),
        .c_in_ready(c2_ir), .c_out_valid(c2_ov), .c_res(c2_res), .core_en(c2_en), .c_in_valid(c2_iv), .c_a_row(c2_a));
    gemm_mlp2_core u_c2 (.clk(clk), .rst(rst), .en(c2_en), .in_valid(c2_iv), .in_ready(c2_ir),
        .a_row(c2_a), .out_valid(c2_ov), .res_row(c2_res));

    wire [191:0] l14_d; wire l14_v, l14_r;
    mlp_pipe_reg #(.W(192), .DEPTH(2)) u_l14 (.clk(clk), .rst(rst),
        .din(s2_d), .din_vld(s2_v), .din_rdy(s2_r), .dout(l14_d), .dout_vld(l14_v), .dout_rdy(l14_r));

    // ---- mlp2_relu ----
    wire [127:0] r2_d;  wire r2_v, r2_r;
    mlp_relu_stage #(.NL(16), .IW(12)) u_r2 (.clk(clk), .rst(rst),
        .a_vld(l14_v), .a_dat(l14_d), .a_rdy(l14_r), .r_vld(r2_v), .r_dat(r2_d), .r_rdy(r2_r));

    wire [127:0] l8_d; wire l8_v, l8_r;
    mlp_pipe_reg #(.W(128), .DEPTH(2)) u_l8 (.clk(clk), .rst(rst),
        .din(r2_d), .din_vld(r2_v), .din_rdy(r2_r), .dout(l8_d), .dout_vld(l8_v), .dout_rdy(l8_r));

    // ---- gemm_mlp3 (result register drives the output port) ----
    wire         c3_en, c3_iv, c3_ir, c3_ov;
    wire [127:0] c3_a;
    wire [119:0] c3_res;
    mlp_gemm_cm #(.AW(128), .RW(120), .OUTBUF(0)) u_s3 (.clk(clk), .rst(rst),
        .a_vld(l8_v), .a_dat(l8_d), .a_rdy(l8_r),
        .r_vld(layer15_out_rsc_vld), .r_dat(layer15_out_rsc_dat), .r_rdy(layer15_out_rsc_rdy),
        .c_in_ready(c3_ir), .c_out_valid(c3_ov), .c_res(c3_res), .core_en(c3_en), .c_in_valid(c3_iv), .c_a_row(c3_a));
    gemm_mlp3_core u_c3 (.clk(clk), .rst(rst), .en(c3_en), .in_valid(c3_iv), .in_ready(c3_ir),
        .a_row(c3_a), .out_valid(c3_ov), .res_row(c3_res));
endmodule
