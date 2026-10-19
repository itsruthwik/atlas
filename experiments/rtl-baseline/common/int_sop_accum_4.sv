// int_sop_accum_4 — behavioral model of the Agilex VP-DSP 9x9 Sum-of-4 mode with the accumulator /
// chainout-adder layer attached (docs 683037 §3.1.2 / §5.6.1, §2.1.7):
//     result = ax*ay + bx*by + cx*cy + dx*dy + chainin + (accumulate ? result_prev
//                                                        : loadconst  ? 2^LOADCONST_VALUE : 0)
//     chainout = result
// ACCUMULATE has priority over LOADCONST when both are high (§2.1.7 Table 7, combo "0 X 1").
//
// mode_sigs[11:0] (sampled by the input register, travels with its data):
//   [0] sign_ax  [1] loadconst  [2] accumulate  [3] sign_ay  [4] sign_bx  [5] L1  [6] chainin_byp
//   [7] sign_by  [8] sign_cx    [9] sign_cy     [10] sign_dx [11] sign_dy
//   sign_<op>   : 1 = signed (2's-complement), 0 = unsigned, per multiplier operand (§5.5.1 signed_m*).
//   L1          : enable the 1st pipeline register bank (§4.1.1.3).
//   chainin_byp : 0 = chainin is registered with the operands (latency 3 + L1, aligned with the products);
//                 1 = chainin bypasses the input/pipeline banks and feeds the final adder directly
//                     (latency 1, only the output register).
//   L1 and chainin_byp are static configuration: hold them constant for a given configuration.
//
// Register stack: Input (always) -> 1st Pipeline (L1) -> 2nd Pipeline (always) -> Output/Accumulator
// (always). Operand latency = 3 + L1 (3..4). The output register is the accumulator register, so the
// accumulate feedback loop is one cycle regardless of pipelining (§4.1.5: accumulation requires the
// output register). The dynamic controls are captured with the operands and delayed alongside them.
// `reset` is a synchronous clear of every register.
module int_sop_accum_4 #(
    parameter int unsigned LOADCONST_VALUE = 64      // preload constant = 2^N (N < 64); N >= 64 -> 0
) (
    input  wire        reset,
    input  wire        clk,
    input  wire [11:0] mode_sigs,
    input  wire [8:0]  ax, input wire [8:0] ay,
    input  wire [8:0]  bx, input wire [8:0] by,
    input  wire [8:0]  cx, input wire [8:0] cy,
    input  wire [8:0]  dx, input wire [8:0] dy,
    input  wire [63:0] chainin,
    output wire [63:0] result,
    output wire [63:0] chainout
);
    localparam logic [63:0] PRELOAD = (LOADCONST_VALUE >= 64) ? 64'd0 : (64'd1 << LOADCONST_VALUE);

    // ---- Input register bank (operands, chainin, mode_sigs) ----
    reg [8:0]  ax_r, ay_r, bx_r, by_r, cx_r, cy_r, dx_r, dy_r;
    reg [63:0] chainin_r;
    reg [11:0] ms_r;

    // ---- per-operand signedness, signed 9x9 products, 4-way sum ----
    function automatic logic signed [9:0] ext(input logic [8:0] v, input logic sgn);
        ext = sgn ? $signed({v[8], v}) : $signed({1'b0, v});
    endfunction
    wire signed [19:0] p_a = ext(ax_r, ms_r[0])  * ext(ay_r, ms_r[3]);
    wire signed [19:0] p_b = ext(bx_r, ms_r[4])  * ext(by_r, ms_r[7]);
    wire signed [19:0] p_c = ext(cx_r, ms_r[8])  * ext(cy_r, ms_r[9]);
    wire signed [19:0] p_d = ext(dx_r, ms_r[10]) * ext(dy_r, ms_r[11]);
    wire signed [63:0] sop = 64'(p_a) + 64'(p_b) + 64'(p_c) + 64'(p_d);

    // stage word carried through the pipeline banks: {loadconst, accumulate, chainin, sop}
    localparam int unsigned SW = 2 + 64 + 64;
    wire [SW-1:0] s0 = {ms_r[1], ms_r[2], chainin_r, sop};

    // ---- 1st pipeline bank (bypassable via L1) -> 2nd pipeline bank (always present) ----
    // L1 is static configuration in Agilex; the bypass mux decodes it from the input-registered copy.
    reg  [SW-1:0] p1_q, p2_q;
    wire [SW-1:0] s1 = ms_r[5] ? p1_q : s0;
    wire [SW-1:0] s2 = p2_q;

    // ---- Output / accumulator register ----
    reg  [63:0] acc;
    wire        s_lc  = s2[SW-1];
    wire        s_acc = s2[SW-2];
    // chainin_byp: chainin skips the input/pipeline banks and feeds the final adder directly. Its select
    // is the live mode_sigs bit, since the bypassed chainin does not pass through the input register.
    wire [63:0] s_ci  = mode_sigs[6] ? chainin : s2[127:64];
    wire [63:0] s_sop = s2[63:0];
    wire [63:0] addend = s_acc ? acc : s_lc ? PRELOAD : 64'd0;

    always @(posedge clk) begin
        if (reset) begin
            ax_r <= '0; ay_r <= '0; bx_r <= '0; by_r <= '0;
            cx_r <= '0; cy_r <= '0; dx_r <= '0; dy_r <= '0;
            chainin_r <= '0; ms_r <= '0;
            p1_q <= '0; p2_q <= '0;
            acc <= '0;
        end else begin
            ax_r <= ax; ay_r <= ay; bx_r <= bx; by_r <= by;
            cx_r <= cx; cy_r <= cy; dx_r <= dx; dy_r <= dy;
            chainin_r <= chainin; ms_r <= mode_sigs;
            p1_q <= s0;
            p2_q <= s1;
            acc  <= s_sop + s_ci + addend;
        end
    end

    assign result   = acc;
    assign chainout = acc;
endmodule
