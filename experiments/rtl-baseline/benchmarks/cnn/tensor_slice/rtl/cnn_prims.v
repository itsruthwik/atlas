`timescale 1ns/1ps
// Stream primitives of the cnn design: an N-deep register FIFO, an input buffer with a skid
// register, and a one-word output buffer, all with valid/ready handshakes.  Plain Verilog;
// synchronous active-high reset on control state (the FIFO and buffer data registers have no reset).

// ---------------------------------------------------------------------------
// cnn_pipe_reg: N-deep register FIFO (this design uses depths 1, 2 and 4).  First-word fall-through;
// while empty, dout shows din directly so a beat can pass straight through.  din_rdy =
// (dout_rdy | ~full), held low for the first cycle after reset (`hs`).  Entries are separate
// registers (no inferred memory).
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
    always @(posedge clk) hs <= rst ? 1'b0 : 1'b1;

    generate
        if (DEPTH == 1) begin : g_one
            // depth 1: a single holding register
            reg         full;
            reg [W-1:0] q;
            wire vin  = din_vld & hs;
            assign dout_vld = vin | full;
            assign dout     = full ? q : din;
            assign din_rdy  = (dout_rdy | ~full) & hs;
            wire take = vin & din_rdy;
            wire pop  = dout_vld & dout_rdy;
            wire pass = ~full & take & pop;
            wire wr   = take & ~pass;
            wire rd   = pop & full;
            always @(posedge clk) begin
                if (rst) full <= 1'b0;
                else     full <= (full & ~(rd & ~wr)) | wr;
                if (wr) q <= din;
            end
        end else begin : g_many
            localparam integer AW = $clog2(DEPTH);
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
// cnn_inbuf: stage input side, a one-word input buffer plus a skid register.  The input buffer
// prefetches one word from the upstream FIFO.  `want` is the stage's read request; while it is high
// and the skid register is free the buffered word is released from the buffer even if the stage is
// frozen (`wen` low), and parks in the skid register until the stage completes its read
// (`want & wen`).  The stage sees `avail`/`dat` (skid first, else the buffer).
// ---------------------------------------------------------------------------
module cnn_inbuf #(
    parameter integer W = 192
) (
    input  wire         clk,
    input  wire         rst,
    input  wire         vld,       // upstream FIFO dout_vld
    input  wire [W-1:0] dat,
    output wire         rdy,       // upstream FIFO dout_rdy
    input  wire         want,      // the stage reads this cycle if it can
    input  wire         wen,       // stage enable
    output wire         avail,     // a word is visible to the stage
    output wire [W-1:0] buf_dat
);
    reg           hs;
    reg           filled;          // input buffer
    reg  [W-1:0]  abuf;
    reg           sk_full;         // skid register
    reg  [W-1:0]  sk_dat;

    wire irdy     = want & ~sk_full;
    wire rdy_int  = ~filled | irdy;
    wire vld_int  = vld & hs;
    wire lbuf     = vld_int & rdy_int;
    assign rdy    = rdy_int & hs;

    wire biwt     = irdy & filled;                  // buffered word released this cycle
    wire bdwt     = want & wen;                     // stage completes its read
    assign avail  = sk_full | filled;
    assign buf_dat = sk_full ? sk_dat : abuf;

    always @(posedge clk) begin
        if (rst) begin
            filled  <= 1'b0;
            sk_full <= 1'b0;
            hs      <= 1'b0;
        end else begin
            hs      <= 1'b1;
            filled  <= vld_int | (filled & ~irdy);
            sk_full <= (sk_full | biwt) & ~bdwt;
        end
        if (lbuf)  abuf   <= dat;
        if (biwt)  sk_dat <= abuf;
    end
endmodule

// ---------------------------------------------------------------------------
// cnn_outbuf: one-word output buffer, transparent while empty (the result register goes straight to
// the downstream FIFO) and holding one word when the FIFO is not ready.
// ---------------------------------------------------------------------------
module cnn_outbuf #(
    parameter integer W = 192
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
