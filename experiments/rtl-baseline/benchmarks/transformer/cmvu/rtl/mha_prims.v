`timescale 1ns/1ps
// Stream primitives of the transformer design: register FIFO, RAM FIFO, stage input buffer and stage
// output buffer.  Data/valid/ready handshakes only, written as plain Verilog (synchronous active-high
// reset on control state, data without reset).

// ---------------------------------------------------------------------------
// mha_pipe_reg: register-based inter-stage FIFO, DEPTH entries.
// First-word fall-through; while empty, dout shows din directly so a beat can pass
// straight through; din_rdy = (dout_rdy | ~full), low during the first cycle after
// reset (`hs` is the one warm-up cycle).  Entries are separate registers (no inferred memory).
// ---------------------------------------------------------------------------
module mha_pipe_reg #(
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
// mha_pipe_mem: memory-based inter-stage FIFO: a RAM of DEPTH words followed by a 2-word output
// buffer, memory read delay 1, no bypass.  A beat written in cycle n is visible at dout in cycle
// n+3; sustained 1 beat/cycle.  Capacity DEPTH + 2.
// The RAM has one write port and one registered read port (simple dual-port).
// ---------------------------------------------------------------------------
module mha_pipe_mem #(
    parameter integer W     = 192,
    parameter integer DEPTH = 26,
    parameter integer AW    = 5        // ceil(log2(DEPTH))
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
    reg          hs;
    reg [AW:0]   fill;                  // words in the RAM (written, not yet read out)
    reg [AW-1:0] waddr, raddr;
    reg [1:0]    bfill;                 // words in the output buffer
    reg          bwp, brp;
    reg          rd_d;                  // read issued last cycle: q holds its data now

    wire not_full  = (fill < DEPTH);
    assign din_rdy = not_full & hs;
    wire mem_wr    = din_vld & din_rdy;

    wire buf_rd    = (bfill != 2'd0) & dout_rdy;
    wire buf_wr    = rd_d;
    wire buf_en    = ((bfill + rd_d - buf_rd) < 3'd2);
    wire mem_rd    = (fill != 0) & buf_en;

    reg [W-1:0] mem [0:DEPTH-1];
    reg [W-1:0] q;
    always @(posedge clk) begin
        if (mem_wr) mem[waddr] <= din;
        if (mem_rd) q <= mem[raddr];
    end

    reg [W-1:0] b0, b1;
    always @(posedge clk) begin
        if (buf_wr && !bwp) b0 <= q;
        if (buf_wr &&  bwp) b1 <= q;
    end
    assign dout     = brp ? b1 : b0;
    assign dout_vld = (bfill != 2'd0);

    always @(posedge clk) begin
        if (rst) begin
            hs    <= 1'b0;
            fill  <= {(AW+1){1'b0}};
            waddr <= {AW{1'b0}};
            raddr <= {AW{1'b0}};
            bfill <= 2'd0;
            bwp   <= 1'b0;
            brp   <= 1'b0;
            rd_d  <= 1'b0;
        end else begin
            hs   <= 1'b1;
            rd_d <= mem_rd;
            fill <= fill + mem_wr - mem_rd;
            if (mem_wr) waddr <= (waddr == DEPTH-1) ? {AW{1'b0}} : waddr + 1'b1;
            if (mem_rd) raddr <= (raddr == DEPTH-1) ? {AW{1'b0}} : raddr + 1'b1;
            bfill <= bfill + buf_wr - buf_rd;
            if (buf_wr) bwp <= ~bwp;
            if (buf_rd) brp <= ~brp;
        end
    end
endmodule

// ---------------------------------------------------------------------------
// mha_inbuf: stage input buffer: one word prefetched from
// the upstream FIFO; `filled`/`dat` are what the stage logic sees; `take` consumes the word.
// ---------------------------------------------------------------------------
module mha_inbuf #(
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
// mha_outbuf: stage output buffer: transparent while empty,
// holds one word when the downstream FIFO is not ready.
// ---------------------------------------------------------------------------
module mha_outbuf #(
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
    output reg          filled_n   // ~filled (kept as its own register; not used by the current stages)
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
