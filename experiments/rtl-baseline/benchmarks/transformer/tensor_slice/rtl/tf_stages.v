`timescale 1ns/1ps
// Dataflow stages of the transformer encoder block for the tensor-slice target.  Each stage has a
// one-word input buffer per input channel (prefetch register), the stage control, a result register,
// and a one-word output buffer per output channel in front of the next FIFO.  A stage freezes as a whole (`wen` low) when
// its result register holds a beat that an output buffer cannot take; that is also how the GEMM cores,
// which have no output backpressure, are stalled (through their `en` input).

// ---------------------------------------------------------------------------
// Clone stage (4 copies): one input row is read (state 1, straight from the unbuffered top-level
// port) and then written to the four copy FIFOs (state 2); 1 row per 2 cycles.  Each copy has an
// output buffer; `done` marks copies already accepted while
// the others still wait.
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
    reg  [1:0]   st;            // 0 reset state, 1 read, 2 write
    reg          sw_in;         // read enable for the current cycle (state 1)
    reg          sw_out;        // write pending (state 2)
    reg  [W-1:0] idat;
    reg  [3:0]   done;
    wire [3:0]   ofilled;
    wire [3:0]   ivld;

    assign in_rdy = sw_in;
    wire       wen_in = ~sw_in | in_vld;
    wire [3:0] acc    = ivld & ~ofilled;                // accepted by the output buffer this cycle
    wire [3:0] wen_k  = {4{~sw_out}} | acc | done;
    wire       wen    = wen_in & (&wen_k);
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
// Head split (2 heads): inbuf -> result register -> two output buffers; head 0 = lanes
// 0..7 (low half), head 1 = lanes 8..15.  Both heads are written from the same result register; `done`
// marks a head already accepted while the other output still waits.
// ---------------------------------------------------------------------------
module tf_split2 #(
    parameter integer WH = 64
) (
    input  wire            clk,
    input  wire            rst,
    input  wire            a_vld,
    input  wire [2*WH-1:0] a_dat,
    output wire            a_rdy,
    output wire            r0_vld, output wire [WH-1:0] r0_dat, input wire r0_rdy,
    output wire            r1_vld, output wire [WH-1:0] r1_dat, input wire r1_rdy
);
    wire            ib_filled;
    wire [2*WH-1:0] ib_dat;
    reg             res_v;
    reg  [2*WH-1:0] res_d;
    reg  [1:0]      done;
    wire [1:0]      ofilled;
    wire [1:0]      ivld = {2{res_v}} & ~done;
    wire [1:0]      acc  = ivld & ~ofilled;
    wire            wen  = ~res_v | (&(done | acc));

    mha_inbuf #(.W(2*WH)) u_ib (.clk(clk), .rst(rst), .vld(a_vld), .dat(a_dat), .rdy(a_rdy),
                                .take(ib_filled & wen), .filled(ib_filled), .buf_dat(ib_dat));
    always @(posedge clk) begin
        if (rst) begin
            res_v <= 1'b0;
            done  <= 2'd0;
        end else begin
            if (wen) res_v <= ib_filled;
            done <= wen ? 2'd0 : (done | acc);
        end
        if (wen && ib_filled) res_d <= ib_dat;
    end
    mha_outbuf #(.W(WH)) u_o0 (.clk(clk), .rst(rst), .ivld(ivld[0]), .idat(res_d[WH-1:0]),
                               .vld(r0_vld), .dat(r0_dat), .rdy(r0_rdy), .filled(ofilled[0]));
    mha_outbuf #(.W(WH)) u_o1 (.clk(clk), .rst(rst), .ivld(ivld[1]), .idat(res_d[2*WH-1:WH]),
                               .vld(r1_vld), .dat(r1_dat), .rdy(r1_rdy), .filled(ofilled[1]));
endmodule

// ---------------------------------------------------------------------------
// Two-input row stage: head merge ({h1, h0}) or the residual add:
// fixed<8,1> + fixed<8,1> -> fixed<8,2,RND,WRAP> per lane: (a + b + 1) >>> 1, wrapped to 8 bits).
// Both inputs have an input buffer; a row is taken when both are present.
// MODE 0: merge (WA = WB = W/2), MODE 1: add (WA = WB = W, 8-bit lanes).
// ---------------------------------------------------------------------------
module tf_join #(
    parameter integer WA   = 64,
    parameter integer WB   = 64,
    parameter integer W    = 128,
    parameter integer MODE = 0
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
    output wire [W-1:0]  r_dat,
    input  wire          r_rdy
);
    wire          ia_filled, ib_filled, ob_filled;
    wire [WA-1:0] ia_dat;
    wire [WB-1:0] ib_dat;
    reg           res_v;
    reg  [W-1:0]  res_d;
    wire          wen  = ~res_v | ~ob_filled;
    wire          both = ia_filled & ib_filled;

    mha_inbuf #(.W(WA)) u_ia (.clk(clk), .rst(rst), .vld(a_vld), .dat(a_dat), .rdy(a_rdy),
                              .take(both & wen), .filled(ia_filled), .buf_dat(ia_dat));
    mha_inbuf #(.W(WB)) u_ib (.clk(clk), .rst(rst), .vld(b_vld), .dat(b_dat), .rdy(b_rdy),
                              .take(both & wen), .filled(ib_filled), .buf_dat(ib_dat));

    wire [W-1:0] f;
    genvar g;
    generate
        if (MODE == 0) begin : g_merge
            assign f = {ib_dat, ia_dat};
        end else begin : g_add
            for (g = 0; g < W / 8; g = g + 1) begin : g_l
                wire signed [7:0] a = ia_dat[8*g +: 8];
                wire signed [7:0] b = ib_dat[8*g +: 8];
                wire signed [9:0] s = a + b + 10'sd1;
                assign f[8*g +: 8] = s[8:1];
            end
        end
    endgenerate

    always @(posedge clk) begin
        if (rst) res_v <= 1'b0;
        else if (wen) res_v <= both;
        if (wen && both) res_d <= f;
    end
    mha_outbuf #(.W(W)) u_ob (.clk(clk), .rst(rst), .ivld(res_v), .idat(res_d),
                              .vld(r_vld), .dat(r_dat), .rdy(r_rdy), .filled(ob_filled));
endmodule

// ---------------------------------------------------------------------------
// One-input element-wise row stage: inbuf -> f(row) -> result register -> outbuf.
//   MODE 0  relu       32 x fixed<9,3> -> 32 x fixed<9,3>    (x > 0 ? x : 0)
//   MODE 1  FFN1 output quantizer  32 x fixed<9,3> -> 32 x fixed<8,3>    per lane fixed<8,3,RND,WRAP> or
//                      ufixed<7,2,RND,WRAP> (UMASK bit set), both 5 frac: c = (x + 1) >>> 1
//   MODE 2  FFN2 input quantizer   32 x fixed<8,3> -> 32 x fixed<8,3>    same lane types, no rounding (5 frac in)
// ---------------------------------------------------------------------------
module tf_map #(
    parameter integer        WI    = 288,
    parameter integer        WO    = 288,
    parameter integer        MODE  = 0,
    parameter [31:0]         UMASK = 32'd0
) (
    input  wire          clk,
    input  wire          rst,
    input  wire          a_vld,
    input  wire [WI-1:0] a_dat,
    output wire          a_rdy,
    output wire          r_vld,
    output wire [WO-1:0] r_dat,
    input  wire          r_rdy
);
    wire          ib_filled, ob_filled;
    wire [WI-1:0] ib_dat;
    reg           res_v;
    reg  [WO-1:0] res_d;
    wire          wen = ~res_v | ~ob_filled;

    mha_inbuf #(.W(WI)) u_ib (.clk(clk), .rst(rst), .vld(a_vld), .dat(a_dat), .rdy(a_rdy),
                              .take(ib_filled & wen), .filled(ib_filled), .buf_dat(ib_dat));

    wire [WO-1:0] f;
    genvar g;
    generate
        for (g = 0; g < 32; g = g + 1) begin : g_l
            if (MODE == 0) begin : g_relu
                wire signed [8:0] x = ib_dat[9*g +: 9];
                assign f[9*g +: 9] = (x > 9'sd0) ? x : 9'd0;
            end else if (MODE == 1) begin : g_oq
                wire signed [8:0] x = ib_dat[9*g +: 9];
                wire signed [9:0] r = x + 10'sd1;
                wire        [8:0] c = r[9:1];
                assign f[8*g +: 8] = UMASK[g] ? {1'b0, c[6:0]} : c[7:0];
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
    mha_outbuf #(.W(WO)) u_ob (.clk(clk), .rst(rst), .ivld(res_v), .idat(res_d),
                               .vld(r_vld), .dat(r_dat), .rdy(r_rdy), .filled(ob_filled));
endmodule

// ---------------------------------------------------------------------------
// GEMM stage with the weights inside the core (query / key / value / attention_output / ffn1 / ffn2),
// RF 1: one image = one core frame of TF beats; beats t < NA take an A row (one token), the rest
// (ffn1: N = 32 columns, 32-beat frame) carry a zero A row with in_valid high; a beat whose A row is
// not there yet is an idle beat (in_valid low, the core pauses).  Every core output row is a result row.
//   * input buffer: one prefetched A row
//   * result register res_d / res_v
//   * the stage stalls (wen low) while the result register holds a beat the output cannot take
//   * ms = warm-up done (low for one cycle after reset); msg = ms delayed one cycle, it gates the
//     core's out_valid so only outputs of an enabled core are captured; core_en = wen & ms
// OUTBUF = 1: the result goes through an output buffer into a FIFO; OUTBUF = 0: the result register
// drives the port directly (last stage).
// ---------------------------------------------------------------------------
module tf_gemm_cw #(
    parameter integer AW     = 128,
    parameter integer CW     = 128,
    parameter integer TF     = 16,
    parameter integer NA     = 16,
    parameter integer OUTBUF = 1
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
    reg  [5:0]    t;

    wire wen    = (OUTBUF != 0) ? (~res_v | ~ob_filled) : (~res_v | r_rdy);
    wire a_need = ms & (t < NA);
    wire take   = a_need & ib_filled;
    wire fed    = ms & (~a_need | ib_filled);
    wire wrap   = fed & (t == TF - 1);

    assign core_a        = take ? ib_dat : {AW{1'b0}};
    assign core_in_valid = fed;
    assign core_en       = wen & ms;

    mha_inbuf #(.W(AW)) u_ib (.clk(clk), .rst(rst), .vld(a_vld), .dat(a_dat), .rdy(a_rdy),
                              .take(take & wen), .filled(ib_filled), .buf_dat(ib_dat));

    wire ov = core_ov & msg;

    always @(posedge clk) begin
        if (rst) begin
            ms    <= 1'b0;
            msg   <= 1'b0;
            t     <= 6'd0;
            res_v <= 1'b0;
        end else if (wen) begin
            ms    <= 1'b1;
            msg   <= ms;
            t     <= (~ms | wrap) ? 6'd0 : (fed ? t + 6'd1 : t);
            res_v <= ov;
        end
        if (wen && ov) res_d <= core_c;
    end

    generate
        if (OUTBUF != 0) begin : g_ob
            mha_outbuf #(.W(CW)) u_ob (.clk(clk), .rst(rst), .ivld(res_v), .idat(res_d),
                                       .vld(r_vld), .dat(r_dat), .rdy(r_rdy), .filled(ob_filled));
        end else begin : g_nob
            assign ob_filled = 1'b0;
            assign r_vld     = res_v;
            assign r_dat     = res_d;
        end
    endgenerate
endmodule

// ---------------------------------------------------------------------------
// Two-operand GEMM stage (QK_h0/h1, aV_h0/h1), RF 1: one image = one 16-beat core frame, A row t on
// beat t.  The B operand (NB columns, column t on beat t < NB) is kept in a local column buffer that is
// refilled for the next image while the current frame consumes it (b_avail / b_full / brst
// bookkeeping); a frame starts only when the buffer is full.  ms (warm-up done) and msg (ms delayed
// one cycle, gates the core's out_valid) are as in tf_gemm_cw.
//   TILE = 1 (QK, K = 8): the 64-bit A row / B column goes to core slot t/8 of the 2-slot (row/column
//   tile) operand, the other slot is zero.  TILE = 0 (aV, K = 16): operands go straight through.
// ---------------------------------------------------------------------------
module tf_gemm_ab #(
    parameter integer DA   = 64,
    parameter integer DB   = 64,
    parameter integer CA   = 128,
    parameter integer CB   = 128,
    parameter integer CC   = 240,
    parameter integer NB   = 16,
    parameter integer TF   = 16,
    parameter integer TILE = 1
) (
    input  wire          clk,
    input  wire          rst,
    input  wire          a_vld,
    input  wire [DA-1:0] a_dat,
    output wire          a_rdy,
    input  wire          b_vld,
    input  wire [DB-1:0] b_dat,
    output wire          b_rdy,
    output wire          r_vld,
    output wire [CC-1:0] r_dat,
    input  wire          r_rdy,
    // core
    output wire [CA-1:0] core_a,
    output wire [CB-1:0] core_b,
    output wire          core_in_valid,
    output wire          core_en,
    input  wire [CC-1:0] core_c,
    input  wire          core_ov
);
    wire          ia_filled, ib_filled, ob_filled;
    wire [DA-1:0] ia_dat;
    wire [DB-1:0] ib_dat;
    reg           res_v;
    reg  [CC-1:0] res_d;
    reg           ms, msg;
    reg           act_r, b_full;
    reg  [4:0]    t;
    reg  [4:0]    b_cnt;
    reg           bq_act, bq_fed;
    reg  [4:0]    bq_t;

    wire wen = ~res_v | ~ob_filled;

    // frame control: a frame starts when warm-up is done, no frame is active and the B buffer is full;
    // brst (frame start) clears the B column counter
    wire start  = ms & ~act_r & b_full;
    wire act    = act_r | start;
    wire brst   = start;
    wire a_need = act;                                   // every beat of the 16-beat frame takes an A row
    wire a_take = a_need & ia_filled;
    wire fed    = act & (~a_need | ia_filled);
    wire last_t = (t == TF - 1);

    // B column buffer: column j is free once its beat (t >= j) has been fed
    wire [4:0] t_used  = bq_fed ? bq_t + 5'd1 : bq_t;
    wire [4:0] b_avail = ~bq_act ? NB : t_used;
    wire       b_need  = ms & ~brst & (b_cnt < NB) & (b_cnt < b_avail);
    wire       b_take  = b_need & ib_filled;

    wire [DB*NB-1:0] b_flat;
    genvar g;
    generate
        for (g = 0; g < NB; g = g + 1) begin : g_b
            reg [DB-1:0] q;
            always @(posedge clk) if (wen && b_take && b_cnt == g) q <= ib_dat;
            assign b_flat[g*DB +: DB] = q;
        end
    endgenerate
    wire [DB-1:0] b_sel = b_flat[t[3:0]*DB +: DB];
    wire          b_use = act & (t < NB);
    wire [DA-1:0] a_op  = a_take ? ia_dat : {DA{1'b0}};
    wire [DB-1:0] b_op  = b_use ? b_sel : {DB{1'b0}};

    generate
        if (TILE != 0) begin : g_tile
            assign core_a = t[3] ? {a_op, {DA{1'b0}}} : {{DA{1'b0}}, a_op};
            assign core_b = t[3] ? {b_op, {DB{1'b0}}} : {{DB{1'b0}}, b_op};
        end else begin : g_flat
            assign core_a = a_op;
            assign core_b = b_op;
        end
    endgenerate
    assign core_in_valid = fed;
    assign core_en       = wen & ms;

    mha_inbuf #(.W(DA)) u_ia (.clk(clk), .rst(rst), .vld(a_vld), .dat(a_dat), .rdy(a_rdy),
                              .take(a_take & wen), .filled(ia_filled), .buf_dat(ia_dat));
    mha_inbuf #(.W(DB)) u_ib (.clk(clk), .rst(rst), .vld(b_vld), .dat(b_dat), .rdy(b_rdy),
                              .take(b_take & wen), .filled(ib_filled), .buf_dat(ib_dat));

    wire ov = core_ov & msg;

    always @(posedge clk) begin
        if (rst) begin
            ms     <= 1'b0;
            msg    <= 1'b0;
            act_r  <= 1'b0;
            b_full <= 1'b0;
            t      <= 5'd0;
            b_cnt  <= 5'd0;
            bq_act <= 1'b0;
            bq_fed <= 1'b0;
            bq_t   <= 5'd0;
            res_v  <= 1'b0;
        end else if (wen) begin
            ms     <= 1'b1;
            msg    <= ms;
            act_r  <= act & ~(fed & last_t);
            if (fed) t <= last_t ? 5'd0 : t + 5'd1;
            if (brst) begin
                b_cnt  <= 5'd0;
                b_full <= 1'b0;
            end else if (b_take) begin
                b_cnt <= b_cnt + 5'd1;
                if (b_cnt == NB - 1) b_full <= 1'b1;
            end
            bq_act <= act;
            bq_fed <= fed;
            bq_t   <= t;
            res_v  <= ov;
        end
        if (wen && ov) res_d <= core_c;
    end

    mha_outbuf #(.W(CC)) u_ob (.clk(clk), .rst(rst), .ivld(res_v), .idat(res_d),
                               .vld(r_vld), .dat(r_dat), .rdy(r_rdy), .filled(ob_filled));
endmodule

// ---------------------------------------------------------------------------
// V transpose stage (16 x 8 -> 8 x 16): reads the 16 V-head rows of an image into a
// local buffer, then writes the 8 columns (column i = byte i of every row, row j at [8j +: 8]).
// Sequential per image: the write phase starts after all 16 rows are in.
// ---------------------------------------------------------------------------
module tf_vt (
    input  wire         clk,
    input  wire         rst,
    input  wire         a_vld,
    input  wire [63:0]  a_dat,
    output wire         a_rdy,
    output wire         r_vld,
    output wire [127:0] r_dat,
    input  wire         r_rdy
);
    wire         ib_filled;
    wire [63:0]  ib_dat;
    wire         ob_filled;
    reg          res_v;
    reg  [127:0] res_d;
    reg          wph;            // 0: reading rows, 1: writing columns
    reg  [3:0]   rc;
    reg  [2:0]   wc;
    wire         wen = ~res_v | ~ob_filled;
    wire         rtk = ~wph & ib_filled & wen;

    mha_inbuf #(.W(64)) u_ib (.clk(clk), .rst(rst), .vld(a_vld), .dat(a_dat), .rdy(a_rdy),
                              .take(rtk), .filled(ib_filled), .buf_dat(ib_dat));

    wire [16*64-1:0] vflat;
    genvar g;
    generate
        for (g = 0; g < 16; g = g + 1) begin : g_row
            reg [63:0] q;
            always @(posedge clk) if (rtk && rc == g) q <= ib_dat;
            assign vflat[g*64 +: 64] = q;
        end
    endgenerate

    wire [127:0] col;
    generate
        for (g = 0; g < 16; g = g + 1) begin : g_col
            assign col[g*8 +: 8] = vflat[g*64 + wc*8 +: 8];
        end
    endgenerate

    always @(posedge clk) begin
        if (rst) begin
            wph   <= 1'b0;
            rc    <= 4'd0;
            wc    <= 3'd0;
            res_v <= 1'b0;
        end else if (wen) begin
            res_v <= wph;
            if (rtk) begin
                rc <= rc + 4'd1;
                if (rc == 4'd15) wph <= 1'b1;
            end
            if (wph) begin
                wc <= wc + 3'd1;
                if (wc == 3'd7) wph <= 1'b0;
            end
        end
        if (wen && wph) res_d <= col;
    end

    mha_outbuf #(.W(128)) u_ob (.clk(clk), .rst(rst), .ivld(res_v), .idat(res_d),
                                .vld(r_vld), .dat(r_dat), .rdy(r_rdy), .filled(ob_filled));
endmodule

// ---------------------------------------------------------------------------
// Softmax stage (stable table form, 16 lanes).  The 16 rows of an image are read at one per cycle,
// then the stage drains its pipeline before the next image is read.  The pipeline is DEPTH = 15
// register stages from the input buffer to the result register; the drain waits DEPTH + GAP = 18
// cycles after the 16th row (GAP = 3 idle cycles beyond the pipeline depth), so the image period is
// 16 + 18 = 34 cycles.
//   S1..S4   max tree 16 -> 8 -> 4 -> 2 -> 1 (x carried along)
//   S5       d = x_max - x -> exp address: inp_norm_t ufixed<10,7,RND,WRAP> = (d + 32) >> 6
//   S6       exp ROM (10-bit codes, 9 frac)
//   S7..S10  adder tree 16 -> 8 -> 4 -> 2 -> 1 (exact, 9 frac; e carried along)
//   S11      inverse address: inv_inp_t ufixed<11,5,RND,WRAP> = (sum + 4) >> 3
//   S12      inverse ROM
//   S13      products e * inv (18 frac)
//   S14      fixed<8,2,RND,WRAP>: (p + 2048) >> 12, low 8 bits
//   S15      result register -> outbuf
// The whole pipe advances together (`wen`); valid bits ride along.
// ---------------------------------------------------------------------------
module tf_softmax (
    input  wire         clk,
    input  wire         rst,
    input  wire         a_vld,
    input  wire [239:0] a_dat,     // 16 lanes x signed 15-bit (fixed<15,6>, 9 frac), lane j at [15j +: 15]
    output wire         a_rdy,
    output wire         r_vld,
    output wire [127:0] r_dat,     // 16 lanes x int8 (fixed<8,2>, 6 frac), lane j at [8j +: 8]
    input  wire         r_rdy
);
    localparam integer DEPTH = 15;
    localparam integer GAP   = 3;
    localparam [4:0]   DRAIN = DEPTH + GAP;

    wire         ib_filled;
    wire [239:0] ib_dat;
    wire         ob_filled;
    reg          res_v;
    reg  [127:0] res_d;
    reg  [DEPTH-2:0] vp;           // valid bits of S1..S14
    reg  [3:0]   rc;               // rows read in this image
    reg  [4:0]   dc;               // drain countdown after the 16th row
    wire         wen  = ~res_v | ~ob_filled;
    wire         rd   = ib_filled & (dc == 5'd0);
    genvar g;

    mha_inbuf #(.W(240)) u_ib (.clk(clk), .rst(rst), .vld(a_vld), .dat(a_dat), .rdy(a_rdy),
                               .take(rd & wen), .filled(ib_filled), .buf_dat(ib_dat));

    always @(posedge clk) begin
        if (rst) begin
            vp    <= {(DEPTH-1){1'b0}};
            res_v <= 1'b0;
            rc    <= 4'd0;
            dc    <= 5'd0;
        end else if (wen) begin
            vp    <= {vp[DEPTH-3:0], rd};
            res_v <= vp[DEPTH-2];
            if (rd) rc <= rc + 4'd1;
            if (rd && rc == 4'd15) dc <= DRAIN;
            else if (dc != 5'd0)   dc <= dc - 5'd1;
        end
    end

    // ---- S1..S4: max tree ----
    wire signed [14:0] x0 [0:15];
    generate
        for (g = 0; g < 16; g = g + 1) begin : g_x
            assign x0[g] = ib_dat[15*g +: 15];
        end
    endgenerate
    reg [239:0] x1, x2, x3, x4;
    reg [119:0] m1;                // 8 x 15
    reg [59:0]  m2;                // 4 x 15
    reg [29:0]  m3;                // 2 x 15
    reg [14:0]  xm4;
    wire [119:0] m1n;
    wire [59:0]  m2n;
    wire [29:0]  m3n;
    generate
        for (g = 0; g < 8; g = g + 1) begin : g_m1
            assign m1n[15*g +: 15] = (x0[2*g] > x0[2*g+1]) ? x0[2*g] : x0[2*g+1];
        end
        for (g = 0; g < 4; g = g + 1) begin : g_m2
            wire signed [14:0] a = m1[30*g +: 15], b = m1[30*g+15 +: 15];
            assign m2n[15*g +: 15] = (a > b) ? a : b;
        end
        for (g = 0; g < 2; g = g + 1) begin : g_m3
            wire signed [14:0] a = m2[30*g +: 15], b = m2[30*g+15 +: 15];
            assign m3n[15*g +: 15] = (a > b) ? a : b;
        end
    endgenerate
    wire signed [14:0] m3a = m3[14:0], m3b = m3[29:15];
    always @(posedge clk) if (wen) begin
        x1 <= ib_dat; m1 <= m1n;
        x2 <= x1;     m2 <= m2n;
        x3 <= x2;     m3 <= m3n;
        x4 <= x3;     xm4 <= (m3a > m3b) ? m3a : m3b;
    end

    // ---- S5: exp address ----
    wire [159:0] ea;
    generate
        for (g = 0; g < 16; g = g + 1) begin : g_d
            wire signed [14:0] xg = x4[15*g +: 15];
            wire signed [14:0] xm = xm4;
            wire        [15:0] d  = {xm[14], xm} - {xg[14], xg};      // >= 0, 9 frac
            wire        [16:0] dr = d + 17'd32;
            assign ea[10*g +: 10] = dr[15:6];
        end
    endgenerate
    reg [159:0] ea5;
    always @(posedge clk) if (wen) ea5 <= ea;

    // ---- S6: exp ROM ----
    wire [159:0] ev;
    generate
        for (g = 0; g < 16; g = g + 1) begin : g_e
            tf_exp_rom u_rom (.idx(ea5[10*g +: 10]), .val(ev[10*g +: 10]));
        end
    endgenerate
    reg [159:0] e6, e7, e8, e9, e10, e11, e12;
    always @(posedge clk) if (wen) begin
        e6 <= ev; e7 <= e6; e8 <= e7; e9 <= e8; e10 <= e9; e11 <= e10; e12 <= e11;
    end

    // ---- S7..S10: adder tree ----
    reg [87:0] s7;                 // 8 x 11
    reg [47:0] s8;                 // 4 x 12
    reg [25:0] s9;                 // 2 x 13
    reg [13:0] s10;
    wire [87:0] s7n;
    wire [47:0] s8n;
    wire [25:0] s9n;
    generate
        for (g = 0; g < 8; g = g + 1) begin : g_s7
            assign s7n[11*g +: 11] = {1'b0, e6[20*g +: 10]} + {1'b0, e6[20*g+10 +: 10]};
        end
        for (g = 0; g < 4; g = g + 1) begin : g_s8
            assign s8n[12*g +: 12] = {1'b0, s7[22*g +: 11]} + {1'b0, s7[22*g+11 +: 11]};
        end
        for (g = 0; g < 2; g = g + 1) begin : g_s9
            assign s9n[13*g +: 13] = {1'b0, s8[24*g +: 12]} + {1'b0, s8[24*g+12 +: 12]};
        end
    endgenerate
    always @(posedge clk) if (wen) begin
        s7  <= s7n;
        s8  <= s8n;
        s9  <= s9n;
        s10 <= {1'b0, s9[12:0]} + {1'b0, s9[25:13]};
    end

    // ---- S11: inverse address (sum in [512, 8192] -> address in [64, 1024]) ----
    wire [14:0] sr = s10 + 15'd4;
    reg  [10:0] ia11;
    always @(posedge clk) if (wen) ia11 <= sr[13:3];

    // ---- S12: inverse ROM ----
    wire [9:0] invv;
    tf_inv_rom u_inv (.idx(ia11), .val(invv));
    reg [9:0] inv12;
    always @(posedge clk) if (wen) inv12 <= invv;

    // ---- S13: products, S14: round / wrap, S15: result register ----
    reg [319:0] p13;               // 16 x 20
    reg [127:0] o14;
    wire [319:0] pn;
    wire [127:0] on;
    generate
        for (g = 0; g < 16; g = g + 1) begin : g_p
            assign pn[20*g +: 20] = e12[10*g +: 10] * inv12;
            wire [20:0] pr = p13[20*g +: 20] + 21'd2048;
            assign on[8*g +: 8] = pr[19:12];
        end
    endgenerate
    always @(posedge clk) if (wen) begin
        p13   <= pn;
        o14   <= on;
        res_d <= o14;
    end

    mha_outbuf #(.W(128)) u_ob (.clk(clk), .rst(rst), .ivld(res_v), .idat(res_d),
                                .vld(r_vld), .dat(r_dat), .rdy(r_rdy), .filled(ob_filled));
endmodule
