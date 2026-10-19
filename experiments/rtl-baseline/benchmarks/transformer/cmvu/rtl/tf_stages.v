`timescale 1ns/1ps
// Transformer-specific dataflow stages of the CMVU design.  Same conventions as mha_stages.v: every
// stage has a one-word input buffer per input channel (mha_inbuf), a result register, and a one-word
// output buffer per output channel (mha_outbuf); a stage freezes as a whole (`wen` low) while a result
// register holds a beat its output buffer cannot take.

// ---------------------------------------------------------------------------
// Clone stage with four copies: one input row is read (state 1) and then written to the four copy
// FIFOs (state 2); 1 row per 2 cycles.  `done` marks copies already accepted while the others still
// wait.
// ---------------------------------------------------------------------------
module tf_clone4 #(
    parameter integer W = 128
) (
    input  wire         clk,
    input  wire         rst,
    input  wire [W-1:0] in_dat,
    input  wire         in_vld,
    output wire         in_rdy,
    output wire [W-1:0] c1_dat, output wire c1_vld, input wire c1_rdy,
    output wire [W-1:0] c2_dat, output wire c2_vld, input wire c2_rdy,
    output wire [W-1:0] c3_dat, output wire c3_vld, input wire c3_rdy,
    output wire [W-1:0] c4_dat, output wire c4_vld, input wire c4_rdy
);
    reg  [1:0] st;            // 0 reset state, 1 read, 2 write
    reg        sw_in;         // read enable for the current cycle (state 1)
    reg        sw_out;        // write pending (state 2)
    reg  [W-1:0] idat;
    reg  [3:0] done;
    wire [3:0] ofilled;
    wire [3:0] ivld;

    assign in_rdy = sw_in;
    wire wen_in = ~sw_in | in_vld;
    wire [3:0] acc = ivld & ~ofilled;                 // accepted by the output buffer this cycle
    wire [3:0] wen_k = {4{~sw_out}} | acc | done;
    wire wen = wen_in & (&wen_k);
    assign ivld = {4{sw_out}} & ~done;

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
        if (rst) done <= 4'd0;
        else     done <= (done | acc) & ~{4{sw_out & wen}};
        if (wen && st == 2'd1) idat <= in_dat;
    end

    mha_outbuf #(.W(W)) u_o1 (.clk(clk), .rst(rst), .ivld(ivld[0]), .idat(idat), .vld(c1_vld), .dat(c1_dat), .rdy(c1_rdy), .filled(ofilled[0]));
    mha_outbuf #(.W(W)) u_o2 (.clk(clk), .rst(rst), .ivld(ivld[1]), .idat(idat), .vld(c2_vld), .dat(c2_dat), .rdy(c2_rdy), .filled(ofilled[1]));
    mha_outbuf #(.W(W)) u_o3 (.clk(clk), .rst(rst), .ivld(ivld[2]), .idat(idat), .vld(c3_vld), .dat(c3_dat), .rdy(c3_rdy), .filled(ofilled[2]));
    mha_outbuf #(.W(W)) u_o4 (.clk(clk), .rst(rst), .ivld(ivld[3]), .idat(idat), .vld(c4_vld), .dat(c4_dat), .rdy(c4_rdy), .filled(ofilled[3]));
endmodule

// ---------------------------------------------------------------------------
// Head split (one row into two heads): input buffer -> one result register per
// head (lanes [0, W/2) to head 0, [W/2, W) to head 1) -> one output buffer per head.  Both heads are written
// in the same iteration, so the stage advances only when neither head's result register is blocked.
// ---------------------------------------------------------------------------
module tf_split2 #(
    parameter integer W = 128
) (
    input  wire           clk,
    input  wire           rst,
    input  wire           a_vld,
    input  wire [W-1:0]   a_dat,
    output wire           a_rdy,
    output wire           h0_vld,
    output wire [W/2-1:0] h0_dat,
    input  wire           h0_rdy,
    output wire           h1_vld,
    output wire [W/2-1:0] h1_dat,
    input  wire           h1_rdy
);
    wire         ib_filled, ob0_filled, ob1_filled;
    wire [W-1:0] ib_dat;
    reg          res_v;
    reg  [W-1:0] res_d;
    wire         wen = ~res_v | (~ob0_filled & ~ob1_filled);

    mha_inbuf #(.W(W)) u_ib (.clk(clk), .rst(rst), .vld(a_vld), .dat(a_dat), .rdy(a_rdy),
                             .take(ib_filled & wen), .filled(ib_filled), .buf_dat(ib_dat));
    always @(posedge clk) begin
        if (rst) res_v <= 1'b0;
        else if (wen) res_v <= ib_filled;
        if (wen && ib_filled) res_d <= ib_dat;
    end
    // the result is offered to both heads only in a cycle where both output buffers can take it (wen):
    // a head whose buffer is still filled would otherwise make the other head see the beat twice
    mha_outbuf #(.W(W/2)) u_ob0 (.clk(clk), .rst(rst), .ivld(res_v & wen), .idat(res_d[0 +: W/2]),
                                 .vld(h0_vld), .dat(h0_dat), .rdy(h0_rdy), .filled(ob0_filled));
    mha_outbuf #(.W(W/2)) u_ob1 (.clk(clk), .rst(rst), .ivld(res_v & wen), .idat(res_d[W/2 +: W/2]),
                                 .vld(h1_vld), .dat(h1_dat), .rdy(h1_rdy), .filled(ob1_filled));
endmodule

// ---------------------------------------------------------------------------
// Head merge (two heads into one row): one input buffer per head, the row is formed when both
// are filled (head 0 in lanes [0, W), head 1 in [W, 2W)) -> result register -> output buffer.
// ---------------------------------------------------------------------------
module tf_merge2 #(
    parameter integer W = 64
) (
    input  wire           clk,
    input  wire           rst,
    input  wire           h0_vld,
    input  wire [W-1:0]   h0_dat,
    output wire           h0_rdy,
    input  wire           h1_vld,
    input  wire [W-1:0]   h1_dat,
    output wire           h1_rdy,
    output wire           r_vld,
    output wire [2*W-1:0] r_dat,
    input  wire           r_rdy
);
    wire           i0_filled, i1_filled, ob_filled;
    wire [W-1:0]   i0_dat, i1_dat;
    reg            res_v;
    reg  [2*W-1:0] res_d;
    wire           wen  = ~res_v | ~ob_filled;
    wire           both = i0_filled & i1_filled;

    mha_inbuf #(.W(W)) u_i0 (.clk(clk), .rst(rst), .vld(h0_vld), .dat(h0_dat), .rdy(h0_rdy),
                             .take(both & wen), .filled(i0_filled), .buf_dat(i0_dat));
    mha_inbuf #(.W(W)) u_i1 (.clk(clk), .rst(rst), .vld(h1_vld), .dat(h1_dat), .rdy(h1_rdy),
                             .take(both & wen), .filled(i1_filled), .buf_dat(i1_dat));
    always @(posedge clk) begin
        if (rst) res_v <= 1'b0;
        else if (wen) res_v <= both;
        if (wen && both) res_d <= {i1_dat, i0_dat};
    end
    mha_outbuf #(.W(2*W)) u_ob (.clk(clk), .rst(rst), .ivld(res_v), .idat(res_d),
                                .vld(r_vld), .dat(r_dat), .rdy(r_rdy), .filled(ob_filled));
endmodule

// ---------------------------------------------------------------------------
// Residual add: attention output fixed<8,1> (7 frac) + block input fixed<8,1>
// -> resid_t fixed<8,2,RND,WRAP> (6 frac): out = (a + b + 1) >> 1, wrapped to 8 bits.  One input buffer
// per operand stream; both rows are read in the same iteration.
// ---------------------------------------------------------------------------
module tf_resid #(
    parameter integer N = 16
) (
    input  wire           clk,
    input  wire           rst,
    input  wire           a_vld,
    input  wire [8*N-1:0] a_dat,
    output wire           a_rdy,
    input  wire           b_vld,
    input  wire [8*N-1:0] b_dat,
    output wire           b_rdy,
    output wire           r_vld,
    output wire [8*N-1:0] r_dat,
    input  wire           r_rdy
);
    wire           ia_filled, ib_filled, ob_filled;
    wire [8*N-1:0] ia_dat, ib_dat, sum_w;
    reg            res_v;
    reg  [8*N-1:0] res_d;
    wire           wen  = ~res_v | ~ob_filled;
    wire           both = ia_filled & ib_filled;

    genvar j;
    generate
        for (j = 0; j < N; j = j + 1) begin : g_add
            wire signed [9:0] s = $signed(ia_dat[8*j +: 8]) + $signed(ib_dat[8*j +: 8]) + 10'sd1;
            assign sum_w[8*j +: 8] = s[8:1];
        end
    endgenerate

    mha_inbuf #(.W(8*N)) u_ia (.clk(clk), .rst(rst), .vld(a_vld), .dat(a_dat), .rdy(a_rdy),
                               .take(both & wen), .filled(ia_filled), .buf_dat(ia_dat));
    mha_inbuf #(.W(8*N)) u_ib (.clk(clk), .rst(rst), .vld(b_vld), .dat(b_dat), .rdy(b_rdy),
                               .take(both & wen), .filled(ib_filled), .buf_dat(ib_dat));
    always @(posedge clk) begin
        if (rst) res_v <= 1'b0;
        else if (wen) res_v <= both;
        if (wen && both) res_d <= sum_w;
    end
    mha_outbuf #(.W(8*N)) u_ob (.clk(clk), .rst(rst), .ivld(res_v), .idat(res_d),
                                .vld(r_vld), .dat(r_dat), .rdy(r_rdy), .filled(ob_filled));
endmodule

// ---------------------------------------------------------------------------
// Element-wise stages of the FFN (32 lanes): input buffer -> function -> result register -> output buffer.
//   KIND 0 = ReLU:                  fixed<9,3> -> fixed<9,3>, max(x, 0)
//   KIND 1 = FFN1 output quantizer: fixed<9,3> (6 frac) -> 5 frac, RND; lanes with the unsigned
//                                   <7,2,RND,WRAP> quantizer keep the low 7 bits (zero-extended), the
//                                   others <8,3,RND,WRAP>
//   KIND 2 = FFN2 input quantizer:  fixed<8,3> (5 frac) -> same lanes re-quantized: unsigned lanes keep
//                                   the low 7 bits, signed lanes pass
// UNS = per-lane mask of the unsigned quantizer lanes (the lane types of the model's quantizers).
// ---------------------------------------------------------------------------
module tf_map_stage #(
    parameter integer KIND = 0,
    parameter integer IW   = 9,
    parameter integer OW   = 9,
    parameter integer N    = 32,
    parameter [31:0]  UNS  = 32'hdfffe7ec
) (
    input  wire            clk,
    input  wire            rst,
    input  wire            a_vld,
    input  wire [IW*N-1:0] a_dat,
    output wire            a_rdy,
    output wire            r_vld,
    output wire [OW*N-1:0] r_dat,
    input  wire            r_rdy
);
    wire            ib_filled, ob_filled;
    wire [IW*N-1:0] ib_dat;
    wire [OW*N-1:0] f_w;
    reg             res_v;
    reg  [OW*N-1:0] res_d;
    wire            wen = ~res_v | ~ob_filled;

    genvar j;
    generate
        for (j = 0; j < N; j = j + 1) begin : g_f
            wire [IW-1:0] x = ib_dat[IW*j +: IW];
            if (KIND == 0) begin : g_relu
                assign f_w[OW*j +: OW] = x[IW-1] ? {OW{1'b0}} : x;
            end else if (KIND == 1) begin : g_oq
                wire [IW:0] r = {x[IW-1], x} + {{IW{1'b0}}, 1'b1};
                assign f_w[OW*j +: OW] = UNS[j] ? {1'b0, r[7:1]} : r[8:1];
            end else begin : g_iq
                assign f_w[OW*j +: OW] = UNS[j] ? {1'b0, x[6:0]} : x;
            end
        end
    endgenerate

    mha_inbuf #(.W(IW*N)) u_ib (.clk(clk), .rst(rst), .vld(a_vld), .dat(a_dat), .rdy(a_rdy),
                                .take(ib_filled & wen), .filled(ib_filled), .buf_dat(ib_dat));
    always @(posedge clk) begin
        if (rst) res_v <= 1'b0;
        else if (wen) res_v <= ib_filled;
        if (wen && ib_filled) res_d <= f_w;
    end
    mha_outbuf #(.W(OW*N)) u_ob (.clk(clk), .rst(rst), .ivld(res_v), .idat(res_d),
                                 .vld(r_vld), .dat(r_dat), .rdy(r_rdy), .filled(ob_filled));
endmodule

// ---------------------------------------------------------------------------
// Softmax stage: input buffer -> loop pipeline -> result register -> output buffer.
//   * a counted loop of 16 row reads (`oswt` high, `t` counts) over a 17-register pipeline; `stg` is the
//     valid chain of registers R1..R16 and `res_v` the valid of R17, the result register;
//   * the loop returns to the one-cycle `main` state only once the pipeline is empty, so the next image
//     starts 1 + 16 + 17 = 34 cycles after the previous one (the 34-cycle image period);
//   * a pending read with an empty input buffer blocks the whole stage, as does a result the output buffer
//     cannot take.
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
    wire wen     = wen_out & (~oswt | ib_filled);
    wire rd      = oswt & loop;
    wire tr0     = ~(oswt | (|stg));

    mha_inbuf #(.W(240)) u_ib (.clk(clk), .rst(rst), .vld(a_vld), .dat(a_dat), .rdy(a_rdy),
                               .take(rd & wen), .filled(ib_filled), .buf_dat(ib_dat));
    tf_softmax16 u_sm (.clk(clk), .en(wen), .in_row(ib_dat), .out_row(res_d));
    mha_outbuf #(.W(128)) u_ob (.clk(clk), .rst(rst), .ivld(res_v), .idat(res_d),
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
// the model's stable table softmax:
//   d_j   = xmax - x_j >= 0 into inp_norm ufixed<10,7,RND,WRAP> (3 frac): idx_j = (d_j + 32) >> 6 (10 bits)
//   e_j   = exp_table[idx_j]                 (ufixed<10,1>, 9 frac bits, 1024 entries)
//   sum   = sum e_j (accum ufixed<22,5>, exact), into inv_inp ufixed<11,5,RND,WRAP> (6 frac):
//           code = (sum + 4) >> 3 (<= 1024: only 1025 inverse entries are reachable)
//   inv   = inv_table[code]                  (ufixed<10,1>)
//   out_j = (e_j * inv + 2048) >> 12, wrapped to fixed<8,2,signed> (8 bits, 6 frac)
// Seventeen register stages R1..R17 after the input buffer:
//   R1..R4 row max (one comparator level each), R5 exp index, R6 exp ROM output,
//   R7..R10 sum (4 adder levels), R11 rounded inverse-table index, R12 inverse ROM output,
//   R13..R15 multiplier input registers (3), R16 product, R17 rounded result.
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
    wire signed [14:0] xs [0:15];
    generate
        for (j = 0; j < 16; j = j + 1) begin : g_x
            assign xs[j] = in_row[15*j +: 15];
        end
    endgenerate
    reg [239:0] x0_r, x1_r, x2_r, x3_r;
    reg signed [14:0] a0_r [0:7];
    reg signed [14:0] a1_r [0:3];
    reg signed [14:0] a2_r [0:1];
    reg signed [14:0] xmax_r;
    generate
        for (j = 0; j < 8; j = j + 1) begin : g_m0
            always @(posedge clk) if (en) a0_r[j] <= smax(xs[2*j], xs[2*j+1]);
        end
        for (j = 0; j < 4; j = j + 1) begin : g_m1
            always @(posedge clk) if (en) a1_r[j] <= smax(a0_r[2*j], a0_r[2*j+1]);
        end
        for (j = 0; j < 2; j = j + 1) begin : g_m2
            always @(posedge clk) if (en) a2_r[j] <= smax(a1_r[2*j], a1_r[2*j+1]);
        end
    endgenerate
    always @(posedge clk) if (en) xmax_r <= smax(a2_r[0], a2_r[1]);

    // R5: distance index (x delayed to line up with xmax); d < 2^15, so the 10-bit index never wraps
    wire [159:0] idx_w;
    generate
        for (j = 0; j < 16; j = j + 1) begin : g_idx
            wire [15:0] d = ({xmax_r[14], xmax_r} - {x3_r[15*j+14], x3_r[15*j +: 15]}) + 16'd32;
            assign idx_w[10*j +: 10] = d[15:6];
        end
    endgenerate
    reg [159:0] idx_r;

    // R6: exp lookup
    wire [159:0] ex_w;
    generate
        for (j = 0; j < 16; j = j + 1) begin : g_exp
            tf_smx_exp_rom u_exp (.a(idx_r[10*j +: 10]), .d(ex_w[10*j +: 10]));
        end
    endgenerate
    reg [159:0] ex_r;

    // R7..R10: sum in four adder levels (16 -> 8 -> 4 -> 2 -> 1); R11: rounded inverse-table index
    reg [10:0] s0_r [0:7];
    reg [11:0] s1_r [0:3];
    reg [12:0] s2_r [0:1];
    reg [13:0] s3_r;
    reg [10:0] sidx_r;
    generate
        for (j = 0; j < 8; j = j + 1) begin : g_s0
            always @(posedge clk) if (en) s0_r[j] <= ex_r[20*j +: 10] + ex_r[20*j+10 +: 10];
        end
        for (j = 0; j < 4; j = j + 1) begin : g_s1
            always @(posedge clk) if (en) s1_r[j] <= s0_r[2*j] + s0_r[2*j+1];
        end
        for (j = 0; j < 2; j = j + 1) begin : g_s2
            always @(posedge clk) if (en) s2_r[j] <= s1_r[2*j] + s1_r[2*j+1];
        end
    endgenerate
    wire [14:0] s3_w = s3_r + 15'd4;
    always @(posedge clk) if (en) begin
        s3_r   <= s2_r[0] + s2_r[1];
        sidx_r <= s3_w[13:3];
    end
    // exp values wait for the inverse: 6 delay registers (exd_r) between ex_r and the multiplier input
    reg [159:0] exd_r [0:5];

    // R12: inverse lookup
    wire [9:0] inv_w;
    tf_smx_inv_rom u_inv (.a(sidx_r), .d(inv_w));
    reg  [9:0] inv_r;

    // R13..R15: 10x10 multiplier per lane with 3 input registers; R16: product; R17: the product round
    // (z[18:12] + z[11]) into the result register.  The product keeps 19 bits: e <= 512 and inv <= 1023
    // give p < 2^19, so p[19] is always 0 and is dropped.
    reg [159:0] ma_r1, ma_r2, ma_r3;
    reg [9:0]   mb_r1 [0:15];
    reg [9:0]   mb_r2 [0:15];
    reg [9:0]   mb_r3 [0:15];
    reg [303:0] z_r;
    wire [127:0] out_w;
    generate
        for (j = 0; j < 16; j = j + 1) begin : g_out
            wire [19:0] p = ma_r3[10*j +: 10] * mb_r3[j];
            always @(posedge clk) if (en) begin
                mb_r1[j] <= inv_r;
                mb_r2[j] <= mb_r1[j];
                mb_r3[j] <= mb_r2[j];
                z_r[19*j +: 19] <= p[18:0];
            end
            wire [18:0] z = z_r[19*j +: 19];
            assign out_w[8*j +: 8] = {1'b0, z[18:12]} + {7'd0, z[11]};
        end
    endgenerate

    always @(posedge clk) if (en) begin
        x0_r <= in_row; x1_r <= x0_r; x2_r <= x1_r; x3_r <= x2_r;
        idx_r <= idx_w;
        ex_r <= ex_w;
        exd_r[0] <= ex_r; exd_r[1] <= exd_r[0]; exd_r[2] <= exd_r[1];
        exd_r[3] <= exd_r[2]; exd_r[4] <= exd_r[3]; exd_r[5] <= exd_r[4];
        inv_r <= inv_w;
        ma_r1 <= exd_r[5];
        ma_r2 <= ma_r1;
        ma_r3 <= ma_r2;
        out_row <= out_w;
    end
endmodule
