`timescale 1ns/1ps
// Stream primitives of the mlp designs: the register FIFO between stages and the one-word input and output
// buffers of a stage.  Plain Verilog, data / valid semantics only (sync active-high reset on control state,
// data without reset).

// ---------------------------------------------------------------------------
// mlp_pipe_reg: DEPTH-deep register FIFO (the top uses 2).
// First-word fall-through; while empty, dout shows din directly so a beat can pass
// straight through; din_rdy = (dout_rdy | ~full), low during the first cycle after
// reset (hs).  Entries are separate registers (no inferred memory).
// ---------------------------------------------------------------------------
module mlp_pipe_reg #(
    parameter integer W     = 8,
    parameter integer DEPTH = 4
) (
    input  wire         clk,
    input  wire         rst,
    input  wire [W-1:0] din,
    input  wire         din_vld,
    output wire         din_rdy,
    output wire [W-1:0] dout,
    output wire         dout_vld,
    input  wire         dout_rdy
);
    localparam integer AW = $clog2(DEPTH);

    reg          hs;
    reg [AW-1:0] wptr, rptr;
    reg [AW:0]   cnt;
    wire empty = (cnt == 0);
    wire full  = (cnt == DEPTH);
    wire vin   = din_vld & hs;

    assign dout_vld = vin | ~empty;
    assign din_rdy  = (dout_rdy | ~full) & hs;

    wire take = vin & din_rdy;
    wire pop  = dout_vld & dout_rdy;
    wire pass = empty & take & pop;      // passed straight through, not stored
    wire wr   = take & ~pass;
    wire rd   = pop & ~empty;

    wire [W*DEPTH-1:0] flat;
    genvar g;
    generate
        for (g = 0; g < DEPTH; g = g + 1) begin : g_ent
            reg [W-1:0] q;
            always @(posedge clk) if (wr && wptr == g) q <= din;
            assign flat[g*W +: W] = q;
        end
    endgenerate
    assign dout = empty ? din : flat[rptr*W +: W];

    always @(posedge clk) begin
        if (rst) begin
            hs   <= 1'b0;
            wptr <= {AW{1'b0}};
            rptr <= {AW{1'b0}};
            cnt  <= {(AW+1){1'b0}};
        end else begin
            hs <= 1'b1;
            if (wr) wptr <= (wptr == DEPTH-1) ? {AW{1'b0}} : wptr + 1'b1;
            if (rd) rptr <= (rptr == DEPTH-1) ? {AW{1'b0}} : rptr + 1'b1;
            cnt <= cnt + wr - rd;
        end
    end
endmodule

// ---------------------------------------------------------------------------
// mlp_inbuf: stage input buffer.  Holds one word prefetched from the upstream FIFO; `filled`/`dat` are what
// the stage logic sees; `take` consumes the word.  Not ready during the first cycle after reset.
// ---------------------------------------------------------------------------
module mlp_inbuf #(
    parameter integer W = 192
) (
    input  wire         clk,
    input  wire         rst,
    input  wire         vld,       // upstream FIFO dout_vld
    input  wire [W-1:0] dat,
    output wire         rdy,       // upstream FIFO dout_rdy
    input  wire         take,      // the stage consumes the buffered word this cycle
    output reg          filled,
    output reg  [W-1:0] buf_dat
);
    reg  hs;
    wire rdy_int = ~filled | take;
    wire vld_int = vld & hs;
    wire lbuf    = vld_int & rdy_int;
    assign rdy   = rdy_int & hs;
    always @(posedge clk) begin
        if (rst) begin
            filled <= 1'b0;
            hs     <= 1'b0;
        end else begin
            hs     <= 1'b1;
            filled <= vld_int | (filled & ~take);
        end
        if (lbuf) buf_dat <= dat;
    end
endmodule

// ---------------------------------------------------------------------------
// mlp_outbuf: stage output buffer.  Transparent while empty (the stage result register passes straight to
// the downstream FIFO); holds one word when the downstream FIFO is not ready.
// ---------------------------------------------------------------------------
module mlp_outbuf #(
    parameter integer W = 192
) (
    input  wire         clk,
    input  wire         rst,
    input  wire         ivld,      // stage result register valid
    input  wire [W-1:0] idat,
    output wire         vld,       // to the downstream FIFO din_vld
    output wire [W-1:0] dat,
    input  wire         rdy,       // downstream FIFO din_rdy
    output reg          filled,
    output reg          filled_n   // ~filled, kept as its own register; not read by the stages
);
    reg  [W-1:0] abuf;
    wire lbuf = ivld & ~filled & ~rdy;
    wire filled_nx = filled ? ~rdy : lbuf;
    assign vld = filled | ivld;
    assign dat = filled ? abuf : idat;
    always @(posedge clk) begin
        if (rst) begin filled <= 1'b0; filled_n <= 1'b1; end
        else     begin filled <= filled_nx; filled_n <= ~filled_nx; end
        if (lbuf) abuf <= idat;
    end
endmodule
