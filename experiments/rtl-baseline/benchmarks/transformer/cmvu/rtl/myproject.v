// RTL top of the transformer encoder block for the CMVU target (RTL baseline for catapult-cmvu):
// L = 16 tokens, d_model = 16, 2 heads of key_dim 8, FFN 16 -> 32 -> 16; ten CMVU GEMM cores (query, key,
// value, QK_h0/h1, aV_h0/h1, attention_output, ffn1, ffn2; all KFold 1 / NFold 1, one row per cycle).
//
// Ports:
//   transformer_bn_in_rsc_{dat[127:0],vld,rdy}  16 beats/frame, one token row per beat,
//                                               16 x fixed<8,1>, element k at [8k +: 8]
//   layer34_out_rsc_{dat[207:0],vld,rdy}        16 beats/frame, one row per beat,
//                                               16 x fixed<13,4>, lane n at [13n +: 13]
// dat/vld/rdy handshake, synchronous active-high rst; no register slices on the ports.
//
// Every stage is its own block (mha_stages.v, tf_stages.v) with a one-word input buffer per input, a
// result register and a one-word output buffer per output; every inter-stage channel is a FIFO
// (mha_prims.v: mha_pipe_reg = register FIFO, mha_pipe_mem = RAM FIFO of DEPTH words plus a 2-word
// output buffer).  Widths and depths of the channels:
//   in -> clone -> layer32_cpy1/2/3                128 b x 3  (reg pipe)  -> query / key / value
//               -> layer32_cpy4                    128 b x 57 (mem pipe)  -> resid (block input)
//   query -> layer45_out 128 x 3 (reg) -> split -> layer35_out_h0/h1  64 b x 16 (mem pipe)  Q -> QK A
//   key   -> layer46_out 128 x 3 (reg) -> split -> layer36_out_h0/h1  64 b x 3  (reg pipe)  K -> QK B
//   value -> layer47_out 128 x 3 (reg) -> split -> layer37_out_h0/h1  64 b x 7  (reg pipe)  V -> aV B
//   QK_h{0,1} -> layer38/41_out 240 b x 4 (reg) -> softmax -> layer39/42_out 128 b x 4 (reg) -> aV A
//   aV_h{0,1} -> layer40/43_out 64 b x 4 (reg) -> merge -> layer44_out 128 b x 4 (reg)
//   attention_output -> layer48_out 128 b x 4 (reg) -> resid (+ cpy4) -> layer22_out 128 b x 4 (reg)
//   ffn1 -> layer33_out 288 b x 4 -> relu -> layer26_out 288 b x 4 -> oq -> layer27_out 256 b x 4
//        -> iq -> layer28_out 256 b x 4 -> ffn2 -> out port (result register drives the port, no FIFO)
// (oq / iq: the FFN1 output quantizer and FFN2 input quantizer.)  tf_head, defined at the end of this
// file, is one attention head (QK, softmax, aV and their FIFOs).
`timescale 1ns/1ps
module myproject (
    input  wire         clk,
    input  wire         rst,

    input  wire [127:0] transformer_bn_in_rsc_dat,
    input  wire         transformer_bn_in_rsc_vld,
    output wire         transformer_bn_in_rsc_rdy,

    output wire [207:0] layer34_out_rsc_dat,
    output wire         layer34_out_rsc_vld,
    input  wire         layer34_out_rsc_rdy
);
    // ---- clone -> layer32_cpy1/2/3 (reg pipes, 3) and layer32_cpy4 (mem pipe, 57) ----
    wire [127:0] cl1_d, cl2_d, cl3_d, cl4_d;
    wire         cl1_v, cl2_v, cl3_v, cl4_v, cl1_r, cl2_r, cl3_r, cl4_r;
    tf_clone4 #(.W(128)) u_clone (.clk(clk), .rst(rst),
        .in_dat(transformer_bn_in_rsc_dat), .in_vld(transformer_bn_in_rsc_vld), .in_rdy(transformer_bn_in_rsc_rdy),
        .c1_dat(cl1_d), .c1_vld(cl1_v), .c1_rdy(cl1_r),
        .c2_dat(cl2_d), .c2_vld(cl2_v), .c2_rdy(cl2_r),
        .c3_dat(cl3_d), .c3_vld(cl3_v), .c3_rdy(cl3_r),
        .c4_dat(cl4_d), .c4_vld(cl4_v), .c4_rdy(cl4_r));

    wire [127:0] c1_d, c2_d, c3_d, c4_d;
    wire         c1_v, c2_v, c3_v, c4_v, c1_r, c2_r, c3_r, c4_r;
    mha_pipe_reg #(.W(128), .DEPTH(3)) u_cpy1 (.clk(clk), .rst(rst),
        .din(cl1_d), .din_vld(cl1_v), .din_rdy(cl1_r), .dout(c1_d), .dout_vld(c1_v), .dout_rdy(c1_r));
    mha_pipe_reg #(.W(128), .DEPTH(3)) u_cpy2 (.clk(clk), .rst(rst),
        .din(cl2_d), .din_vld(cl2_v), .din_rdy(cl2_r), .dout(c2_d), .dout_vld(c2_v), .dout_rdy(c2_r));
    mha_pipe_reg #(.W(128), .DEPTH(3)) u_cpy3 (.clk(clk), .rst(rst),
        .din(cl3_d), .din_vld(cl3_v), .din_rdy(cl3_r), .dout(c3_d), .dout_vld(c3_v), .dout_rdy(c3_r));
    mha_pipe_mem #(.W(128), .DEPTH(57), .AW(6)) u_cpy4 (.clk(clk), .rst(rst),
        .din(cl4_d), .din_vld(cl4_v), .din_rdy(cl4_r), .dout(c4_d), .dout_vld(c4_v), .dout_rdy(c4_r));

    // ---- query / key / value projections -> layer45/46/47 (reg pipes, 3) ----
    wire         q_en, k_en, v_en, q_iv, k_iv, v_iv, q_ir, k_ir, v_ir, q_ov, k_ov, v_ov;
    wire [127:0] q_ar, k_ar, v_ar, q_res, k_res, v_res, qo_d, ko_d, vo_d;
    wire         qo_v, ko_v, vo_v, qo_r, ko_r, vo_r;
    mha_gemm_cm #(.AW(128), .RW(128)) u_gq (.clk(clk), .rst(rst),
        .a_vld(c1_v), .a_dat(c1_d), .a_rdy(c1_r), .r_vld(qo_v), .r_dat(qo_d), .r_rdy(qo_r),
        .c_in_ready(q_ir), .c_out_valid(q_ov), .c_res(q_res), .core_en(q_en), .c_in_valid(q_iv), .c_a_row(q_ar));
    mha_gemm_cm #(.AW(128), .RW(128)) u_gk (.clk(clk), .rst(rst),
        .a_vld(c2_v), .a_dat(c2_d), .a_rdy(c2_r), .r_vld(ko_v), .r_dat(ko_d), .r_rdy(ko_r),
        .c_in_ready(k_ir), .c_out_valid(k_ov), .c_res(k_res), .core_en(k_en), .c_in_valid(k_iv), .c_a_row(k_ar));
    mha_gemm_cm #(.AW(128), .RW(128)) u_gv (.clk(clk), .rst(rst),
        .a_vld(c3_v), .a_dat(c3_d), .a_rdy(c3_r), .r_vld(vo_v), .r_dat(vo_d), .r_rdy(vo_r),
        .c_in_ready(v_ir), .c_out_valid(v_ov), .c_res(v_res), .core_en(v_en), .c_in_valid(v_iv), .c_a_row(v_ar));
    gemm_mha_query_core u_q (.clk(clk), .rst(rst), .en(q_en), .in_valid(q_iv), .in_ready(q_ir),
        .a_row(q_ar), .out_valid(q_ov), .res_row(q_res));
    gemm_mha_key_core   u_k (.clk(clk), .rst(rst), .en(k_en), .in_valid(k_iv), .in_ready(k_ir),
        .a_row(k_ar), .out_valid(k_ov), .res_row(k_res));
    gemm_mha_value_core u_v (.clk(clk), .rst(rst), .en(v_en), .in_valid(v_iv), .in_ready(v_ir),
        .a_row(v_ar), .out_valid(v_ov), .res_row(v_res));

    wire [127:0] l45_d, l46_d, l47_d;
    wire         l45_v, l46_v, l47_v, l45_r, l46_r, l47_r;
    mha_pipe_reg #(.W(128), .DEPTH(3)) u_l45 (.clk(clk), .rst(rst),
        .din(qo_d), .din_vld(qo_v), .din_rdy(qo_r), .dout(l45_d), .dout_vld(l45_v), .dout_rdy(l45_r));
    mha_pipe_reg #(.W(128), .DEPTH(3)) u_l46 (.clk(clk), .rst(rst),
        .din(ko_d), .din_vld(ko_v), .din_rdy(ko_r), .dout(l46_d), .dout_vld(l46_v), .dout_rdy(l46_r));
    mha_pipe_reg #(.W(128), .DEPTH(3)) u_l47 (.clk(clk), .rst(rst),
        .din(vo_d), .din_vld(vo_v), .din_rdy(vo_r), .dout(l47_d), .dout_vld(l47_v), .dout_rdy(l47_r));

    // ---- head splits -> layer35 (mem 16) / layer36 (reg 3) / layer37 (reg 7), per head ----
    wire [63:0] sq0_d, sq1_d, sk0_d, sk1_d, sv0_d, sv1_d;
    wire        sq0_v, sq1_v, sk0_v, sk1_v, sv0_v, sv1_v, sq0_r, sq1_r, sk0_r, sk1_r, sv0_r, sv1_r;
    tf_split2 #(.W(128)) u_qsplit (.clk(clk), .rst(rst), .a_vld(l45_v), .a_dat(l45_d), .a_rdy(l45_r),
        .h0_vld(sq0_v), .h0_dat(sq0_d), .h0_rdy(sq0_r), .h1_vld(sq1_v), .h1_dat(sq1_d), .h1_rdy(sq1_r));
    tf_split2 #(.W(128)) u_ksplit (.clk(clk), .rst(rst), .a_vld(l46_v), .a_dat(l46_d), .a_rdy(l46_r),
        .h0_vld(sk0_v), .h0_dat(sk0_d), .h0_rdy(sk0_r), .h1_vld(sk1_v), .h1_dat(sk1_d), .h1_rdy(sk1_r));
    tf_split2 #(.W(128)) u_vsplit (.clk(clk), .rst(rst), .a_vld(l47_v), .a_dat(l47_d), .a_rdy(l47_r),
        .h0_vld(sv0_v), .h0_dat(sv0_d), .h0_rdy(sv0_r), .h1_vld(sv1_v), .h1_dat(sv1_d), .h1_rdy(sv1_r));

    wire [63:0] q0_d, q1_d, k0_d, k1_d, v0_d, v1_d;
    wire        q0_v, q1_v, k0_v, k1_v, v0_v, v1_v, q0_r, q1_r, k0_r, k1_r, v0_r, v1_r;
    mha_pipe_mem #(.W(64), .DEPTH(16), .AW(4)) u_l35h0 (.clk(clk), .rst(rst),
        .din(sq0_d), .din_vld(sq0_v), .din_rdy(sq0_r), .dout(q0_d), .dout_vld(q0_v), .dout_rdy(q0_r));
    mha_pipe_mem #(.W(64), .DEPTH(16), .AW(4)) u_l35h1 (.clk(clk), .rst(rst),
        .din(sq1_d), .din_vld(sq1_v), .din_rdy(sq1_r), .dout(q1_d), .dout_vld(q1_v), .dout_rdy(q1_r));
    mha_pipe_reg #(.W(64), .DEPTH(3)) u_l36h0 (.clk(clk), .rst(rst),
        .din(sk0_d), .din_vld(sk0_v), .din_rdy(sk0_r), .dout(k0_d), .dout_vld(k0_v), .dout_rdy(k0_r));
    mha_pipe_reg #(.W(64), .DEPTH(3)) u_l36h1 (.clk(clk), .rst(rst),
        .din(sk1_d), .din_vld(sk1_v), .din_rdy(sk1_r), .dout(k1_d), .dout_vld(k1_v), .dout_rdy(k1_r));
    mha_pipe_reg #(.W(64), .DEPTH(7)) u_l37h0 (.clk(clk), .rst(rst),
        .din(sv0_d), .din_vld(sv0_v), .din_rdy(sv0_r), .dout(v0_d), .dout_vld(v0_v), .dout_rdy(v0_r));
    mha_pipe_reg #(.W(64), .DEPTH(7)) u_l37h1 (.clk(clk), .rst(rst),
        .din(sv1_d), .din_vld(sv1_v), .din_rdy(sv1_r), .dout(v1_d), .dout_vld(v1_v), .dout_rdy(v1_r));

    // ---- per head: Q.K^T -> layer38/41 (reg 4) -> softmax -> layer39/42 (reg 4) -> A.V -> layer40/43 (reg 4) ----
    wire [63:0]  a0_d, a1_d;
    wire         a0_v, a1_v, a0_r, a1_r;
    tf_head #(.H(0)) u_h0 (.clk(clk), .rst(rst),
        .q_vld(q0_v), .q_dat(q0_d), .q_rdy(q0_r), .k_vld(k0_v), .k_dat(k0_d), .k_rdy(k0_r),
        .v_vld(v0_v), .v_dat(v0_d), .v_rdy(v0_r), .o_vld(a0_v), .o_dat(a0_d), .o_rdy(a0_r));
    tf_head #(.H(1)) u_h1 (.clk(clk), .rst(rst),
        .q_vld(q1_v), .q_dat(q1_d), .q_rdy(q1_r), .k_vld(k1_v), .k_dat(k1_d), .k_rdy(k1_r),
        .v_vld(v1_v), .v_dat(v1_d), .v_rdy(v1_r), .o_vld(a1_v), .o_dat(a1_d), .o_rdy(a1_r));

    // ---- merge -> layer44 (reg 4) -> attention_output -> layer48 (reg 4) ----
    wire [127:0] mg_d, l44_d;
    wire         mg_v, mg_r, l44_v, l44_r;
    tf_merge2 #(.W(64)) u_merge (.clk(clk), .rst(rst),
        .h0_vld(a0_v), .h0_dat(a0_d), .h0_rdy(a0_r), .h1_vld(a1_v), .h1_dat(a1_d), .h1_rdy(a1_r),
        .r_vld(mg_v), .r_dat(mg_d), .r_rdy(mg_r));
    mha_pipe_reg #(.W(128), .DEPTH(4)) u_l44 (.clk(clk), .rst(rst),
        .din(mg_d), .din_vld(mg_v), .din_rdy(mg_r), .dout(l44_d), .dout_vld(l44_v), .dout_rdy(l44_r));

    wire         ao_en, ao_iv, ao_ir, ao_ov;
    wire [127:0] ao_ar, ao_res, aoo_d, l48_d;
    wire         aoo_v, aoo_r, l48_v, l48_r;
    mha_gemm_cm #(.AW(128), .RW(128)) u_gao (.clk(clk), .rst(rst),
        .a_vld(l44_v), .a_dat(l44_d), .a_rdy(l44_r), .r_vld(aoo_v), .r_dat(aoo_d), .r_rdy(aoo_r),
        .c_in_ready(ao_ir), .c_out_valid(ao_ov), .c_res(ao_res), .core_en(ao_en), .c_in_valid(ao_iv), .c_a_row(ao_ar));
    gemm_mha_attention_output_core u_ao (.clk(clk), .rst(rst), .en(ao_en), .in_valid(ao_iv), .in_ready(ao_ir),
        .a_row(ao_ar), .out_valid(ao_ov), .res_row(ao_res));
    mha_pipe_reg #(.W(128), .DEPTH(4)) u_l48 (.clk(clk), .rst(rst),
        .din(aoo_d), .din_vld(aoo_v), .din_rdy(aoo_r), .dout(l48_d), .dout_vld(l48_v), .dout_rdy(l48_r));

    // ---- residual add (attention output + block input) -> layer22 (reg 4) ----
    wire [127:0] rs_d, l22_d;
    wire         rs_v, rs_r, l22_v, l22_r;
    tf_resid #(.N(16)) u_resid (.clk(clk), .rst(rst),
        .a_vld(l48_v), .a_dat(l48_d), .a_rdy(l48_r), .b_vld(c4_v), .b_dat(c4_d), .b_rdy(c4_r),
        .r_vld(rs_v), .r_dat(rs_d), .r_rdy(rs_r));
    mha_pipe_reg #(.W(128), .DEPTH(4)) u_l22 (.clk(clk), .rst(rst),
        .din(rs_d), .din_vld(rs_v), .din_rdy(rs_r), .dout(l22_d), .dout_vld(l22_v), .dout_rdy(l22_r));

    // ---- FFN: ffn1 -> layer33 -> relu -> layer26 -> oq -> layer27 -> iq -> layer28 -> ffn2 -> port ----
    wire         f1_en, f1_iv, f1_ir, f1_ov;
    wire [127:0] f1_ar;
    wire [287:0] f1_res, f1o_d, l33_d, rl_d, l26_d;
    wire         f1o_v, f1o_r, l33_v, l33_r, rl_v, rl_r, l26_v, l26_r;
    mha_gemm_cm #(.AW(128), .RW(288)) u_gf1 (.clk(clk), .rst(rst),
        .a_vld(l22_v), .a_dat(l22_d), .a_rdy(l22_r), .r_vld(f1o_v), .r_dat(f1o_d), .r_rdy(f1o_r),
        .c_in_ready(f1_ir), .c_out_valid(f1_ov), .c_res(f1_res), .core_en(f1_en), .c_in_valid(f1_iv), .c_a_row(f1_ar));
    gemm_ffn1_core u_f1 (.clk(clk), .rst(rst), .en(f1_en), .in_valid(f1_iv), .in_ready(f1_ir),
        .a_row(f1_ar), .out_valid(f1_ov), .res_row(f1_res));
    mha_pipe_reg #(.W(288), .DEPTH(4)) u_l33 (.clk(clk), .rst(rst),
        .din(f1o_d), .din_vld(f1o_v), .din_rdy(f1o_r), .dout(l33_d), .dout_vld(l33_v), .dout_rdy(l33_r));
    tf_map_stage #(.KIND(0), .IW(9), .OW(9)) u_relu (.clk(clk), .rst(rst),
        .a_vld(l33_v), .a_dat(l33_d), .a_rdy(l33_r), .r_vld(rl_v), .r_dat(rl_d), .r_rdy(rl_r));
    mha_pipe_reg #(.W(288), .DEPTH(4)) u_l26 (.clk(clk), .rst(rst),
        .din(rl_d), .din_vld(rl_v), .din_rdy(rl_r), .dout(l26_d), .dout_vld(l26_v), .dout_rdy(l26_r));

    wire [255:0] oq_d, l27_d, iq_d, l28_d;
    wire         oq_v, oq_r, l27_v, l27_r, iq_v, iq_r, l28_v, l28_r;
    tf_map_stage #(.KIND(1), .IW(9), .OW(8)) u_oq (.clk(clk), .rst(rst),
        .a_vld(l26_v), .a_dat(l26_d), .a_rdy(l26_r), .r_vld(oq_v), .r_dat(oq_d), .r_rdy(oq_r));
    mha_pipe_reg #(.W(256), .DEPTH(4)) u_l27 (.clk(clk), .rst(rst),
        .din(oq_d), .din_vld(oq_v), .din_rdy(oq_r), .dout(l27_d), .dout_vld(l27_v), .dout_rdy(l27_r));
    tf_map_stage #(.KIND(2), .IW(8), .OW(8)) u_iq (.clk(clk), .rst(rst),
        .a_vld(l27_v), .a_dat(l27_d), .a_rdy(l27_r), .r_vld(iq_v), .r_dat(iq_d), .r_rdy(iq_r));
    mha_pipe_reg #(.W(256), .DEPTH(4)) u_l28 (.clk(clk), .rst(rst),
        .din(iq_d), .din_vld(iq_v), .din_rdy(iq_r), .dout(l28_d), .dout_vld(l28_v), .dout_rdy(l28_r));

    // output projection: the result register drives the port, stalled by the port's rdy
    wire         f2_en, f2_iv, f2_ir, f2_ov;
    wire [255:0] f2_ar;
    wire [207:0] f2_res;
    mha_gemm_cm #(.AW(256), .RW(208), .OUTBUF(0)) u_gf2 (.clk(clk), .rst(rst),
        .a_vld(l28_v), .a_dat(l28_d), .a_rdy(l28_r),
        .r_vld(layer34_out_rsc_vld), .r_dat(layer34_out_rsc_dat), .r_rdy(layer34_out_rsc_rdy),
        .c_in_ready(f2_ir), .c_out_valid(f2_ov), .c_res(f2_res), .core_en(f2_en), .c_in_valid(f2_iv), .c_a_row(f2_ar));
    gemm_ffn2_core u_f2 (.clk(clk), .rst(rst), .en(f2_en), .in_valid(f2_iv), .in_ready(f2_ir),
        .a_row(f2_ar), .out_valid(f2_ov), .res_row(f2_res));
endmodule

// ---------------------------------------------------------------------------
// One attention head: QK_h{H} (A = Q rows, B = K rows) -> layer38/41 (reg 4) -> softmax -> layer39/42 (reg 4)
// -> aV_h{H} (A = probabilities, B = V rows) -> layer40/43 output (the reg-4 pipe is inside, the merge reads it).
// H selects which head's generated QK and aV cores are instantiated.
// ---------------------------------------------------------------------------
module tf_head #(
    parameter integer H = 0
) (
    input  wire        clk,
    input  wire        rst,
    input  wire        q_vld, input wire [63:0] q_dat, output wire q_rdy,
    input  wire        k_vld, input wire [63:0] k_dat, output wire k_rdy,
    input  wire        v_vld, input wire [63:0] v_dat, output wire v_rdy,
    output wire        o_vld, output wire [63:0] o_dat, input wire o_rdy
);
    wire         qk_en, qk_iv, qk_ir, qk_ov, qk_bv;
    wire [63:0]  qk_ar, qk_br;
    wire [239:0] qk_res, qko_d, s_d;
    wire         qko_v, qko_r, s_v, s_r;
    mha_gemm_cmb #(.AW(64), .BW(64), .RW(240), .NLD(16), .NREAL(16), .M(16), .KP(1)) u_gqk (
        .clk(clk), .rst(rst),
        .a_vld(q_vld), .a_dat(q_dat), .a_rdy(q_rdy), .b_vld(k_vld), .b_dat(k_dat), .b_rdy(k_rdy),
        .r_vld(qko_v), .r_dat(qko_d), .r_rdy(qko_r),
        .c_in_ready(qk_ir), .c_out_valid(qk_ov), .c_res(qk_res), .core_en(qk_en), .c_in_valid(qk_iv),
        .c_a_row(qk_ar), .c_b_beat(qk_br), .c_b_valid(qk_bv));
    generate
        if (H == 0) begin : g_qk0
            gemm_mha_QK_h0_core u_qk (.clk(clk), .rst(rst), .en(qk_en), .in_valid(qk_iv), .in_ready(qk_ir),
                .a_row(qk_ar), .b_beat(qk_br), .b_valid(qk_bv), .out_valid(qk_ov), .res_row(qk_res));
        end else begin : g_qk1
            gemm_mha_QK_h1_core u_qk (.clk(clk), .rst(rst), .en(qk_en), .in_valid(qk_iv), .in_ready(qk_ir),
                .a_row(qk_ar), .b_beat(qk_br), .b_valid(qk_bv), .out_valid(qk_ov), .res_row(qk_res));
        end
    endgenerate
    mha_pipe_reg #(.W(240), .DEPTH(4)) u_ls (.clk(clk), .rst(rst),
        .din(qko_d), .din_vld(qko_v), .din_rdy(qko_r), .dout(s_d), .dout_vld(s_v), .dout_rdy(s_r));

    wire [127:0] p_d, lp_d;
    wire         p_v, p_r, lp_v, lp_r;
    tf_softmax_stage u_sm (.clk(clk), .rst(rst),
        .a_vld(s_v), .a_dat(s_d), .a_rdy(s_r), .r_vld(p_v), .r_dat(p_d), .r_rdy(p_r));
    mha_pipe_reg #(.W(128), .DEPTH(4)) u_lp (.clk(clk), .rst(rst),
        .din(p_d), .din_vld(p_v), .din_rdy(p_r), .dout(lp_d), .dout_vld(lp_v), .dout_rdy(lp_r));

    wire         av_en, av_iv, av_ir, av_ov, av_bv;
    wire [127:0] av_ar;
    wire [63:0]  av_br, av_res, avo_d;
    wire         avo_v, avo_r;
    mha_gemm_cmb #(.AW(128), .BW(64), .RW(64), .NLD(16), .NREAL(16), .M(16), .KP(1)) u_gav (
        .clk(clk), .rst(rst),
        .a_vld(lp_v), .a_dat(lp_d), .a_rdy(lp_r), .b_vld(v_vld), .b_dat(v_dat), .b_rdy(v_rdy),
        .r_vld(avo_v), .r_dat(avo_d), .r_rdy(avo_r),
        .c_in_ready(av_ir), .c_out_valid(av_ov), .c_res(av_res), .core_en(av_en), .c_in_valid(av_iv),
        .c_a_row(av_ar), .c_b_beat(av_br), .c_b_valid(av_bv));
    generate
        if (H == 0) begin : g_av0
            gemm_mha_aV_h0_core u_av (.clk(clk), .rst(rst), .en(av_en), .in_valid(av_iv), .in_ready(av_ir),
                .a_row(av_ar), .b_beat(av_br), .b_valid(av_bv), .out_valid(av_ov), .res_row(av_res));
        end else begin : g_av1
            gemm_mha_aV_h1_core u_av (.clk(clk), .rst(rst), .en(av_en), .in_valid(av_iv), .in_ready(av_ir),
                .a_row(av_ar), .b_beat(av_br), .b_valid(av_bv), .out_valid(av_ov), .res_row(av_res));
        end
    endgenerate
    mha_pipe_reg #(.W(64), .DEPTH(4)) u_lo (.clk(clk), .rst(rst),
        .din(avo_d), .din_vld(avo_v), .din_rdy(avo_r), .dout(o_dat), .dout_vld(o_vld), .dout_rdy(o_rdy));
endmodule
