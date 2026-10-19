`timescale 1ns/1ps
// Stream primitives of the cnn designs: an N-deep register FIFO, a one-word input buffer and a
// one-word output buffer, all with valid/ready handshakes.  Plain Verilog; synchronous active-high
// reset on control state (the FIFO and buffer data registers have no reset).

// ---------------------------------------------------------------------------
// cnn_pipe_reg: N-deep register FIFO (DEPTH entries).  First-word fall-through; while empty, dout
// shows din directly so a beat can pass straight through.  din_rdy = (dout_rdy | ~full), held low for
// the first cycle after reset (`hs`).  Entries are separate registers (no inferred memory).  DEPTH 1
// is a single holding register.
// ---------------------------------------------------------------------------
module cnn_pipe_reg #(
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
    reg  hs;
    always @(posedge clk) begin
        if (rst) hs <= 1'b0;
        else     hs <= 1'b1;
    end
    wire vin = din_vld & hs;

    generate
        if (DEPTH == 1) begin : g_one
            reg         full;
            reg [W-1:0] q;
            assign dout_vld = vin | full;
            assign dout     = full ? q : din;
            assign din_rdy  = (dout_rdy | ~full) & hs;
            wire take = vin & din_rdy;
            wire pop  = dout_vld & dout_rdy;
            always @(posedge clk) begin
                if (rst) full <= 1'b0;
                else     full <= (full | take) & ~(pop & ~(full & take));
                if (take) q <= din;
            end
        end else begin : g_many
            localparam integer AW = $clog2(DEPTH);
            reg [AW-1:0] wptr, rptr;
            reg [AW:0]   cnt;
            wire empty = (cnt == 0);
            wire full  = (cnt == DEPTH);
            assign dout_vld = vin | ~empty;
            assign din_rdy  = (dout_rdy | ~full) & hs;
            wire take = vin & din_rdy;
            wire pop  = dout_vld & dout_rdy;
            wire pass = empty & take & pop;      // passed straight through, not stored
            wire wr   = take & ~pass;
            wire rd   = pop & ~empty;
            wire [W*DEPTH-1:0] flat;
            genvar g;
            for (g = 0; g < DEPTH; g = g + 1) begin : g_ent
                reg [W-1:0] q;
                always @(posedge clk) if (wr && wptr == g) q <= din;
                assign flat[g*W +: W] = q;
            end
            assign dout = empty ? din : flat[rptr*W +: W];
            always @(posedge clk) begin
                if (rst) begin
                    wptr <= {AW{1'b0}};
                    rptr <= {AW{1'b0}};
                    cnt  <= {(AW+1){1'b0}};
                end else begin
                    if (wr) wptr <= (wptr == DEPTH-1) ? {AW{1'b0}} : wptr + 1'b1;
                    if (rd) rptr <= (rptr == DEPTH-1) ? {AW{1'b0}} : rptr + 1'b1;
                    cnt <= cnt + wr - rd;
                end
            end
        end
    endgenerate
endmodule

// ---------------------------------------------------------------------------
// cnn_inbuf: one-word input buffer.  Prefetches one word from the upstream FIFO; `filled` / `buf_dat`
// are what the stage logic sees, and `take` consumes the word.
// ---------------------------------------------------------------------------
module cnn_inbuf #(
    parameter integer W = 32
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
// cnn_outbuf: one-word output buffer, transparent while empty (the result register goes straight to
// the downstream FIFO) and holding one word when the FIFO is not ready.
// ---------------------------------------------------------------------------
module cnn_outbuf #(
    parameter integer W = 32
) (
    input  wire         clk,
    input  wire         rst,
    input  wire         ivld,      // stage result register valid
    input  wire [W-1:0] idat,
    output wire         vld,       // to the downstream FIFO din_vld
    output wire [W-1:0] dat,
    input  wire         rdy,       // downstream FIFO din_rdy
    output reg          filled
);
    reg  [W-1:0] abuf;
    wire lbuf = ivld & ~filled & ~rdy;
    assign vld = filled | ivld;
    assign dat = filled ? abuf : idat;
    always @(posedge clk) begin
        if (rst) filled <= 1'b0;
        else     filled <= filled ? ~rdy : lbuf;
        if (lbuf) abuf <= idat;
    end
endmodule
