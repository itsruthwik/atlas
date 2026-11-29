// myproject_sim.v -- the complete design in one file, written by run.py from the Catapult project.
// Top module: myproject. The parts, in order:
//   Catapult: its library modules (ccs_*) and rtl.v (myproject and its stages)
//   the cores from the IP package, sim version: gemm_128x64_160_48, gemm_128x64_48_10, gemm_128x64_96_160
//   rtl/sim/gemm_top.v and rtl/sim/dpe_nldpe.v of nl-dpe-fpl, byte for byte
// The cores read their preload files from weights/: run the simulator in this folder.

//------> /home/tools/siemens/catapult/Mgc_home/pkgs/siflibs/ccs_ctrl_in_buf_wait_v4.v 
//------------------------------------------------------------------------------
// Catapult Synthesis - Sample I/O Port Library
//
// Copyright (c) 2003-2017 Mentor Graphics Corp.
//       All Rights Reserved
//
// This document may be used and distributed without restriction provided that
// this copyright statement is not removed from the file and that any derivative
// work contains this copyright notice.
//
// The design information contained in this file is intended to be an example
// of the functionality which the end user may study in preparation for creating
// their own custom interfaces. This design does not necessarily present a 
// complete implementation of the named protocol or standard.
//
// Change History:
//    2019-01-24 - Add assertion to verify rdy signal behavior under reset.
//                 Fix bug in that behavior.
//    2019-01-04 - Fixed bug 54073 - rdy signal should not be asserted during
//                 reset
//    2018-11-19 - Improved code coverage for is_idle
//    2018-08-22 - Added is_idle to interface (as compare to 
//                 ccs_ctrl_in_buf_wait_v2)
//------------------------------------------------------------------------------


module ccs_ctrl_in_buf_wait_v4 (clk, en, arst, srst, irdy, ivld, idat, vld, rdy, dat, is_idle);

    parameter integer rscid   = 1;
    parameter integer width   = 8;
    parameter integer ph_clk  = 1;
    parameter integer ph_en   = 1;
    parameter integer ph_arst = 1;
    parameter integer ph_srst = 1;

    input              clk;
    input              en;
    input              arst;
    input              srst;
    output             rdy;
    input              vld;
    input  [width-1:0] dat;
    input              irdy;
    output             ivld;
    output [width-1:0] idat;
    output             is_idle;

    wire               rdy_int;
    wire               vld_int;
    reg                filled;
    wire               filled_next;
    wire               lbuf;
    reg    [width-1:0] abuf;
    reg                hs_init;

    assign rdy_int = ~filled | irdy;
    assign rdy = rdy_int & hs_init;
    assign vld_int = vld & hs_init;

    assign ivld = filled_next;
    assign idat = abuf;

    assign lbuf = vld_int & rdy_int;
    assign filled_next = vld_int | (filled & ~irdy);

    assign is_idle = ~lbuf & (filled ~^ filled_next) & hs_init;

    // Output registers:
    generate
    if (ph_arst == 0 && ph_clk == 1)
    begin: POS_CLK_NEG_ARST
        always @(posedge clk or negedge arst)
        if (arst == 1'b0)
        begin
            filled <= 1'b0;
            hs_init <= 1'b0;
            abuf <= {width{1'b0}};
        end
        else if (srst == ph_srst)
        begin
            filled <= 1'b0;
            hs_init <= 1'b0;
            abuf <= {width{1'b0}};
        end
        else if (en == ph_en)
        begin
            filled <= filled_next;
            hs_init <= 1'b1;
            if (lbuf == 1'b1)
                abuf <= dat;
        end
    end
    else if (ph_arst == 1 && ph_clk == 1)
    begin: POS_CLK_POS_ARST
        always @(posedge clk or posedge arst)
        if (arst == 1'b1)
        begin
            filled <= 1'b0;
            hs_init <= 1'b0;
            abuf <= {width{1'b0}};
        end
        else if (srst == ph_srst)
        begin
            filled <= 1'b0;
            hs_init <= 1'b0;
            abuf <= {width{1'b0}};
        end
        else if (en == ph_en)
        begin
            filled <= filled_next;
            hs_init <= 1'b1;
            if (lbuf == 1'b1)
                abuf <= dat;
        end
    end
    else if (ph_arst == 0 && ph_clk == 0)
    begin: NEG_CLK_NEG_ARST
        always @(negedge clk or negedge arst)
        if (arst == 1'b0)
        begin
            filled <= 1'b0;
            hs_init <= 1'b0;
            abuf <= {width{1'b0}};
        end
        else if (srst == ph_srst)
        begin
            filled <= 1'b0;
            hs_init <= 1'b0;
            abuf <= {width{1'b0}};
        end
        else if (en == ph_en)
        begin
            filled <= filled_next;
            hs_init <= 1'b1;
            if (lbuf == 1'b1)
                abuf <= dat;
        end
    end
    else if (ph_arst == 1 && ph_clk == 0)
    begin: NEG_CLK_POS_ARST
        always @(negedge clk or posedge arst)
        if (arst == 1'b1)
        begin
            filled <= 1'b0;
            hs_init <= 1'b0;
            abuf <= {width{1'b0}};
        end
        else if (srst == ph_srst)
        begin
            filled <= 1'b0;
            hs_init <= 1'b0;
            abuf <= {width{1'b0}};
        end
        else if (en == ph_en)
        begin
            filled <= filled_next;
            hs_init <= 1'b1;
            if (lbuf == 1'b1)
                abuf <= dat;
        end
    end
    endgenerate

`ifdef RDY_ASRT 
    generate
    if (ph_clk==1) 
    begin: POS_CLK_ASSERT

       property rdyAsrt ;
         @(posedge clk) (srst==ph_srst) |=> (rdy==0);
       endproperty
       a1: assert property(rdyAsrt);

       property rdyAsrtASync ;
         @(posedge clk) (arst==ph_arst) |-> (rdy==0);
       endproperty
       a2: assert property(rdyAsrtASync);

    end else if (ph_clk==0) 
    begin: NEG_CLK_ASSERT

       property rdyAsrt ;
         @(negedge clk) ((srst==ph_srst) || (arst==ph_arst)) |=> (rdy==0);
       endproperty
       a1: assert property(rdyAsrt);

       property rdyAsrtASync ;
         @(negedge clk) (arst==ph_arst) |-> (rdy==0);
       endproperty
       a2: assert property(rdyAsrtASync);
    end
    endgenerate

`endif

endmodule



//------> /home/tools/siemens/catapult/Mgc_home/pkgs/siflibs/ccs_out_wait_v1.v 
//------------------------------------------------------------------------------
// Catapult Synthesis - Sample I/O Port Library
//
// Copyright (c) 2003-2017 Mentor Graphics Corp.
//       All Rights Reserved
//
// This document may be used and distributed without restriction provided that
// this copyright statement is not removed from the file and that any derivative
// work contains this copyright notice.
//
// The design information contained in this file is intended to be an example
// of the functionality which the end user may study in preparation for creating
// their own custom interfaces. This design does not necessarily present a 
// complete implementation of the named protocol or standard.
//
//------------------------------------------------------------------------------


module ccs_out_wait_v1 (dat, irdy, vld, idat, rdy, ivld);

  parameter integer rscid = 1;
  parameter integer width = 8;

  output [width-1:0] dat;
  output             irdy;
  output             vld;
  input  [width-1:0] idat;
  input              rdy;
  input              ivld;

  wire   [width-1:0] dat;
  wire               irdy;
  wire               vld;

  localparam stallOff = 0; 
  wire stall_ctrl;
  assign stall_ctrl = stallOff;

  assign dat = idat;
  assign irdy = rdy && !stall_ctrl;
  assign vld = ivld && !stall_ctrl;

endmodule



//------> gemm_pkg/rtl_sim/gemm_128x64_48_10.v 
// ============================================================================
// gemm_128x64_48_10.v -- NL-DPE GEMM core for ATLAS, simulation core. Generated by gemm-ip-gen (targets/nldpe).
//
//   A GEMM [M, 48, 10] on 128 x 64 crossbars: 1 x 1 crossbars. Each instance gives M (the rows
//   of one model input), MODE (0 identity, 1 relu) and WSET (its preload files). Design: docs/atlas_nldpe_ip.md
//   (nl-dpe-fpl), sections 2.3 and 5.
//
// One row per call. `en` is the call: a_row / in_valid are taken, and c_row / out_valid / out_last change, only in
// a clock with en high. gemm_top (copied from rtl/, not changed) runs in every clock: a crossbar pass cannot stop.
//   in : on a call with in_valid the row goes into byte registers; for the next 8 clocks plane b is bit 0 of each
//        byte, and each byte shifts right. Rows are at least 10 calls apart; there is no back-pressure.
//   out: 7 planes per column are kept; with plane 7 the row goes into a queue of 2 rows (the rows in flight), so
//        a stall of any length loses no row. On each call the oldest row goes to c_row with out_valid; out_last
//        marks every M-th row.
//   With a call in every clock, out_valid comes 20 calls after in_valid.
// The weights and the mode are preloaded (section 5): WSET selects the files, MODE the mode.
// ============================================================================
`timescale 1ns / 1ps

module gemm_128x64_48_10 #(
    parameter integer M    = 1,             // rows of one model input
    parameter integer MODE = 0,             // 0 identity, 1 relu (simulation core only)
    parameter integer WSET = 0              // the preload files w<WSET>_<v>_<h>.hex (simulation core only)
) (
    input  wire          clk,
    input  wire          rst,          // synchronous, active high
    input  wire          en,
    input  wire [383:0] a_row,        // byte k = x[k], two's complement
    input  wire          in_valid,
    output reg  [79:0] c_row,        // byte n = y[n]
    output reg           out_valid,
    output reg           out_last
);
    localparam K = 48, N = 10, R = 128, C = 64;
    localparam V = 1, H = 1;              // row tiles, column tiles
    localparam RU = 48, CU = 10;          // the pass extents (rtl/spec/gemm.md, P29)
    localparam QD = 2;                       // the queue's depth: the rows in flight

    // ------------------------------------------------------------------
    // 1 -- row in: byte i of the row drives act_in[i] (lane v = bytes v*R .. v*R + RU - 1)
    // ------------------------------------------------------------------
    wire       take = en && in_valid;
    reg  [3:0] in_cnt;                         // planes left in the burst
    wire       act_en = (in_cnt != 4'd0);
    wire [V*RU-1:0] act_in;
    always @(posedge clk) begin
        if (rst)         in_cnt <= 4'd0;
        else if (take)   in_cnt <= 4'd8;
        else if (act_en) in_cnt <= in_cnt - 4'd1;
    end
    genvar i;
    generate
        for (i = 0; i < V*RU; i = i + 1) begin : g_in
            if (i < K) begin : g_byte
                reg [7:0] xb;
                always @(posedge clk) begin
                    if (rst)         xb <= 8'd0;
                    else if (take)   xb <= a_row[8*i +: 8];
                    else if (act_en) xb <= {1'b0, xb[7:1]};
                end
                assign act_in[i] = xb[0];
            end else begin : g_pad
                assign act_in[i] = 1'b0;       // rows beyond K
            end
        end
    endgenerate

    // ------------------------------------------------------------------
    // 2 -- the GEMM: V x H crossbars in lock-step
    // ------------------------------------------------------------------
    wire [H*CU-1:0] data_out;
    wire            plane_valid, g_ready, g_done, g_full;
    gemm_top #(.K(K), .N(N), .R(R), .C(C), .P(8), .ROWS_USED(RU), .COLS_USED(CU)) u_gemm (
        .clk(clk), .reset(rst), .act_in(act_in), .act_en(act_en),
        .weight_in(8'd0), .weight_en(1'b0),
        .MSB_SA_Ready(g_ready), .data_out(data_out), .dpe_done(g_done), .reg_full(g_full), .out_valid(plane_valid)
    );

    // ------------------------------------------------------------------
    // 3 -- row out: 7 planes per column; plane 7 completes the row (column i is data_out[i])
    // ------------------------------------------------------------------
    reg  [2:0]     out_cnt;
    wire           row_done = plane_valid && (out_cnt == 3'd7);
    wire [8*N-1:0] row_now;
    always @(posedge clk) begin
        if (rst)              out_cnt <= 3'd0;
        else if (plane_valid) out_cnt <= out_cnt + 3'd1;
    end
    generate
        for (i = 0; i < N; i = i + 1) begin : g_out
            reg [6:0] yb;
            always @(posedge clk) if (plane_valid) yb <= {data_out[i], yb[6:1]};
            assign row_now[8*i +: 8] = {data_out[i], yb};
        end
    endgenerate

    // ------------------------------------------------------------------
    // 4 -- the queue and the output register: a call gives the oldest row
    // ------------------------------------------------------------------
    reg  [8*N-1:0] q [0:QD-1];
    reg  [7:0]     q_n;                        // rows that wait
    reg  [31:0]    m_cnt;                      // the row's index in its model input
    wire           pop = en && (q_n != 8'd0);
    integer        j;
    always @(posedge clk) begin
        if (rst) begin
            q_n       <= 8'd0;
            m_cnt     <= 32'd0;
            out_valid <= 1'b0;
            out_last  <= 1'b0;
            c_row     <= {(8*N){1'b0}};
        end else begin
            if (en) begin
                out_valid <= pop;
                out_last  <= pop && (m_cnt == M - 1);
                if (pop) begin
                    c_row <= q[0];
                    m_cnt <= (m_cnt == M - 1) ? 32'd0 : m_cnt + 32'd1;
                end
            end
            if (pop) for (j = 0; j < QD - 1; j = j + 1) q[j] <= q[j+1];
            if (row_done) q[q_n - pop] <= row_now;
            q_n <= q_n + row_done - pop;
        end
    end

    // ------------------------------------------------------------------
    // 5 -- simulation only: the error flag, and the preload of each crossbar's weights and mode through the
    //      hierarchy, as rtl/'s testbenches do (R8). dpe clears mode_q on reset and latches nl_dpe_control only on a
    //      weight strobe, which never comes: the mode is set each time rst falls.
    // ------------------------------------------------------------------
    localparam WDIR = "weights";   // the preload files' folder
    reg err = 1'b0;                              // sticky: a row taken inside a burst, or the queue over its depth
    always @(posedge clk) begin
        if (!rst && take && act_en) err <= 1'b1;
        if (!rst && row_done && !pop && q_n == QD) err <= 1'b1;
    end
    task set_modes;
        begin
            u_gemm.gen_v[0].gen_h[0].u_dpe.mode_q = MODE;
        end
    endtask
    reg [8*1024-1:0] wfile;
    initial begin
        if (MODE != 0 && MODE != 1) begin $display("ERROR gemm_128x64_48_10: MODE %0d is not 0 or 1", MODE); $finish; end
        if (MODE == 1 && V != 1) begin $display("ERROR gemm_128x64_48_10: MODE relu needs one row tile (K <= R)"); $finish; end
        $sformat(wfile, "%0s/w%0d_0_0.hex", WDIR, WSET); $readmemh(wfile, u_gemm.gen_v[0].gen_h[0].u_dpe.weights);
        set_modes;
    end
    always @(negedge rst) set_modes;

endmodule

//------> /home/tools/siemens/catapult/Mgc_home/pkgs/siflibs/ccs_out_buf_wait_v5.v 
//------------------------------------------------------------------------------
// Catapult Synthesis - Sample I/O Port Library
//
// Copyright (c) 2003-2017 Mentor Graphics Corp.
//       All Rights Reserved
//
// This document may be used and distributed without restriction provided that
// this copyright statement is not removed from the file and that any derivative
// work contains this copyright notice.
//
// The design information contained in this file is intended to be an example
// of the functionality which the end user may study in preparation for creating
// their own custom interfaces. This design does not necessarily present a 
// complete implementation of the named protocol or standard.
//
//------------------------------------------------------------------------------

module ccs_out_buf_wait_v5 (clk, en, arst, srst, ivld, irdy, idat, rdy, vld, dat, is_idle);

    parameter integer  rscid   = 1;
    parameter integer  width   = 8;
    parameter integer  ph_clk  = 1;
    parameter integer  ph_en   = 1;
    parameter integer  ph_arst = 1;
    parameter integer  ph_srst = 1;
    parameter integer  rst_val = 0;

    input              clk;
    input              en;
    input              arst;
    input              srst;
    output             irdy;
    input              ivld;
    input  [width-1:0] idat;
    input              rdy;
    output             vld;
    output [width-1:0] dat;
    output             is_idle;

    reg                filled;
    wire               filled_next;
    wire               lbuf;
    reg    [width-1:0] abuf;

    assign irdy = ~filled_next;

    assign vld = filled | ivld;
    assign dat = filled ? abuf : idat;

    assign lbuf = ivld & ~filled & ~rdy;
    assign filled_next = filled ? ~rdy : lbuf;

    assign is_idle = ~lbuf & (filled ~^ filled_next);

    // Output registers:
    generate
    if (ph_arst == 0 && ph_clk == 1)
    begin: POS_CLK_NEG_ARST
        always @(posedge clk or negedge arst)
        if (arst == 1'b0)
        begin
            filled <= 1'b0;
            abuf <= {width{rst_val}};
        end
        else if (srst == ph_srst)
        begin
            filled <= 1'b0;
            abuf <= {width{rst_val}};
        end
        else if (en == ph_en)
        begin
            filled <= filled_next;
            if (lbuf == 1'b1)
                abuf <= idat;
        end
    end
    else if (ph_arst == 1 && ph_clk == 1)
    begin: POS_CLK_POS_ARST
        always @(posedge clk or posedge arst)
        if (arst == 1'b1)
        begin
            filled <= 1'b0;
            abuf <= {width{rst_val}};
        end
        else if (srst == ph_srst)
        begin
            filled <= 1'b0;
            abuf <= {width{rst_val}};
        end
        else if (en == ph_en)
        begin
            filled <= filled_next;
            if (lbuf == 1'b1)
                abuf <= idat;
        end
    end
    else if (ph_arst == 0 && ph_clk == 0)
    begin: NEG_CLK_NEG_ARST
        always @(negedge clk or negedge arst)
        if (arst == 1'b0)
        begin
            filled <= 1'b0;
            abuf <= {width{rst_val}};
        end
        else if (srst == ph_srst)
        begin
            filled <= 1'b0;
            abuf <= {width{rst_val}};
        end
        else if (en == ph_en)
        begin
            filled <= filled_next;
            if (lbuf == 1'b1)
                abuf <= idat;
        end
    end
    else if (ph_arst == 1 && ph_clk == 0)
    begin: NEG_CLK_POS_ARST
        always @(negedge clk or posedge arst)
        if (arst == 1'b1)
        begin
            filled <= 1'b0;
            abuf <= {width{rst_val}};
        end
        else if (srst == ph_srst)
        begin
            filled <= 1'b0;
            abuf <= {width{rst_val}};
        end
        else if (en == ph_en)
        begin
            filled <= filled_next;
            if (lbuf == 1'b1)
                abuf <= idat;
        end
    end
    endgenerate
endmodule

//------> gemm_pkg/rtl_sim/gemm_128x64_160_48.v 
// ============================================================================
// gemm_128x64_160_48.v -- NL-DPE GEMM core for ATLAS, simulation core. Generated by gemm-ip-gen (targets/nldpe).
//
//   A GEMM [M, 160, 48] on 128 x 64 crossbars: 2 x 1 crossbars. Each instance gives M (the rows
//   of one model input), MODE (0 identity, 1 relu) and WSET (its preload files). Design: docs/atlas_nldpe_ip.md
//   (nl-dpe-fpl), sections 2.3 and 5.
//
// One row per call. `en` is the call: a_row / in_valid are taken, and c_row / out_valid / out_last change, only in
// a clock with en high. gemm_top (copied from rtl/, not changed) runs in every clock: a crossbar pass cannot stop.
//   in : on a call with in_valid the row goes into byte registers; for the next 8 clocks plane b is bit 0 of each
//        byte, and each byte shifts right. Rows are at least 10 calls apart; there is no back-pressure.
//   out: 7 planes per column are kept; with plane 7 the row goes into a queue of 3 rows (the rows in flight), so
//        a stall of any length loses no row. On each call the oldest row goes to c_row with out_valid; out_last
//        marks every M-th row.
//   With a call in every clock, out_valid comes 21 calls after in_valid.
// The weights and the mode are preloaded (section 5): WSET selects the files, MODE the mode.
// ============================================================================
`timescale 1ns / 1ps

module gemm_128x64_160_48 #(
    parameter integer M    = 1,             // rows of one model input
    parameter integer MODE = 0,             // 0 identity, 1 relu (simulation core only)
    parameter integer WSET = 0              // the preload files w<WSET>_<v>_<h>.hex (simulation core only)
) (
    input  wire          clk,
    input  wire          rst,          // synchronous, active high
    input  wire          en,
    input  wire [1279:0] a_row,        // byte k = x[k], two's complement
    input  wire          in_valid,
    output reg  [383:0] c_row,        // byte n = y[n]
    output reg           out_valid,
    output reg           out_last
);
    localparam K = 160, N = 48, R = 128, C = 64;
    localparam V = 2, H = 1;              // row tiles, column tiles
    localparam RU = 128, CU = 48;          // the pass extents (rtl/spec/gemm.md, P29)
    localparam QD = 3;                       // the queue's depth: the rows in flight

    // ------------------------------------------------------------------
    // 1 -- row in: byte i of the row drives act_in[i] (lane v = bytes v*R .. v*R + RU - 1)
    // ------------------------------------------------------------------
    wire       take = en && in_valid;
    reg  [3:0] in_cnt;                         // planes left in the burst
    wire       act_en = (in_cnt != 4'd0);
    wire [V*RU-1:0] act_in;
    always @(posedge clk) begin
        if (rst)         in_cnt <= 4'd0;
        else if (take)   in_cnt <= 4'd8;
        else if (act_en) in_cnt <= in_cnt - 4'd1;
    end
    genvar i;
    generate
        for (i = 0; i < V*RU; i = i + 1) begin : g_in
            if (i < K) begin : g_byte
                reg [7:0] xb;
                always @(posedge clk) begin
                    if (rst)         xb <= 8'd0;
                    else if (take)   xb <= a_row[8*i +: 8];
                    else if (act_en) xb <= {1'b0, xb[7:1]};
                end
                assign act_in[i] = xb[0];
            end else begin : g_pad
                assign act_in[i] = 1'b0;       // rows beyond K
            end
        end
    endgenerate

    // ------------------------------------------------------------------
    // 2 -- the GEMM: V x H crossbars in lock-step
    // ------------------------------------------------------------------
    wire [H*CU-1:0] data_out;
    wire            plane_valid, g_ready, g_done, g_full;
    gemm_top #(.K(K), .N(N), .R(R), .C(C), .P(8), .ROWS_USED(RU), .COLS_USED(CU)) u_gemm (
        .clk(clk), .reset(rst), .act_in(act_in), .act_en(act_en),
        .weight_in(8'd0), .weight_en(1'b0),
        .MSB_SA_Ready(g_ready), .data_out(data_out), .dpe_done(g_done), .reg_full(g_full), .out_valid(plane_valid)
    );

    // ------------------------------------------------------------------
    // 3 -- row out: 7 planes per column; plane 7 completes the row (column i is data_out[i])
    // ------------------------------------------------------------------
    reg  [2:0]     out_cnt;
    wire           row_done = plane_valid && (out_cnt == 3'd7);
    wire [8*N-1:0] row_now;
    always @(posedge clk) begin
        if (rst)              out_cnt <= 3'd0;
        else if (plane_valid) out_cnt <= out_cnt + 3'd1;
    end
    generate
        for (i = 0; i < N; i = i + 1) begin : g_out
            reg [6:0] yb;
            always @(posedge clk) if (plane_valid) yb <= {data_out[i], yb[6:1]};
            assign row_now[8*i +: 8] = {data_out[i], yb};
        end
    endgenerate

    // ------------------------------------------------------------------
    // 4 -- the queue and the output register: a call gives the oldest row
    // ------------------------------------------------------------------
    reg  [8*N-1:0] q [0:QD-1];
    reg  [7:0]     q_n;                        // rows that wait
    reg  [31:0]    m_cnt;                      // the row's index in its model input
    wire           pop = en && (q_n != 8'd0);
    integer        j;
    always @(posedge clk) begin
        if (rst) begin
            q_n       <= 8'd0;
            m_cnt     <= 32'd0;
            out_valid <= 1'b0;
            out_last  <= 1'b0;
            c_row     <= {(8*N){1'b0}};
        end else begin
            if (en) begin
                out_valid <= pop;
                out_last  <= pop && (m_cnt == M - 1);
                if (pop) begin
                    c_row <= q[0];
                    m_cnt <= (m_cnt == M - 1) ? 32'd0 : m_cnt + 32'd1;
                end
            end
            if (pop) for (j = 0; j < QD - 1; j = j + 1) q[j] <= q[j+1];
            if (row_done) q[q_n - pop] <= row_now;
            q_n <= q_n + row_done - pop;
        end
    end

    // ------------------------------------------------------------------
    // 5 -- simulation only: the error flag, and the preload of each crossbar's weights and mode through the
    //      hierarchy, as rtl/'s testbenches do (R8). dpe clears mode_q on reset and latches nl_dpe_control only on a
    //      weight strobe, which never comes: the mode is set each time rst falls.
    // ------------------------------------------------------------------
    localparam WDIR = "weights";   // the preload files' folder
    reg err = 1'b0;                              // sticky: a row taken inside a burst, or the queue over its depth
    always @(posedge clk) begin
        if (!rst && take && act_en) err <= 1'b1;
        if (!rst && row_done && !pop && q_n == QD) err <= 1'b1;
    end
    task set_modes;
        begin
            u_gemm.gen_v[0].gen_h[0].u_dpe.mode_q = MODE;
            u_gemm.gen_v[1].gen_h[0].u_dpe.mode_q = MODE;
        end
    endtask
    reg [8*1024-1:0] wfile;
    initial begin
        if (MODE != 0 && MODE != 1) begin $display("ERROR gemm_128x64_160_48: MODE %0d is not 0 or 1", MODE); $finish; end
        if (MODE == 1 && V != 1) begin $display("ERROR gemm_128x64_160_48: MODE relu needs one row tile (K <= R)"); $finish; end
        $sformat(wfile, "%0s/w%0d_0_0.hex", WDIR, WSET); $readmemh(wfile, u_gemm.gen_v[0].gen_h[0].u_dpe.weights);
        $sformat(wfile, "%0s/w%0d_1_0.hex", WDIR, WSET); $readmemh(wfile, u_gemm.gen_v[1].gen_h[0].u_dpe.weights);
        set_modes;
    end
    always @(negedge rst) set_modes;

endmodule

//------> /home/tools/siemens/catapult/Mgc_home/pkgs/siflibs/ccs_in_wait_v1.v 
//------------------------------------------------------------------------------
// Catapult Synthesis - Sample I/O Port Library
//
// Copyright (c) 2003-2017 Mentor Graphics Corp.
//       All Rights Reserved
//
// This document may be used and distributed without restriction provided that
// this copyright statement is not removed from the file and that any derivative
// work contains this copyright notice.
//
// The design information contained in this file is intended to be an example
// of the functionality which the end user may study in preparation for creating
// their own custom interfaces. This design does not necessarily present a 
// complete implementation of the named protocol or standard.
//
//------------------------------------------------------------------------------


module ccs_in_wait_v1 (idat, rdy, ivld, dat, irdy, vld);

  parameter integer rscid = 1;
  parameter integer width = 8;

  output [width-1:0] idat;
  output             rdy;
  output             ivld;
  input  [width-1:0] dat;
  input              irdy;
  input              vld;

  wire   [width-1:0] idat;
  wire               rdy;
  wire               ivld;

  localparam stallOff = 0; 
  wire                  stall_ctrl;
  assign stall_ctrl = stallOff;

  assign idat = dat;
  assign rdy = irdy && !stall_ctrl;
  assign ivld = vld && !stall_ctrl;

endmodule


//------> gemm_pkg/rtl_sim/gemm_128x64_96_160.v 
// ============================================================================
// gemm_128x64_96_160.v -- NL-DPE GEMM core for ATLAS, simulation core. Generated by gemm-ip-gen (targets/nldpe).
//
//   A GEMM [M, 96, 160] on 128 x 64 crossbars: 1 x 3 crossbars. Each instance gives M (the rows
//   of one model input), MODE (0 identity, 1 relu) and WSET (its preload files). Design: docs/atlas_nldpe_ip.md
//   (nl-dpe-fpl), sections 2.3 and 5.
//
// One row per call. `en` is the call: a_row / in_valid are taken, and c_row / out_valid / out_last change, only in
// a clock with en high. gemm_top (copied from rtl/, not changed) runs in every clock: a crossbar pass cannot stop.
//   in : on a call with in_valid the row goes into byte registers; for the next 8 clocks plane b is bit 0 of each
//        byte, and each byte shifts right. Rows are at least 10 calls apart; there is no back-pressure.
//   out: 7 planes per column are kept; with plane 7 the row goes into a queue of 2 rows (the rows in flight), so
//        a stall of any length loses no row. On each call the oldest row goes to c_row with out_valid; out_last
//        marks every M-th row.
//   With a call in every clock, out_valid comes 20 calls after in_valid.
// The weights and the mode are preloaded (section 5): WSET selects the files, MODE the mode.
// ============================================================================
`timescale 1ns / 1ps

module gemm_128x64_96_160 #(
    parameter integer M    = 1,             // rows of one model input
    parameter integer MODE = 0,             // 0 identity, 1 relu (simulation core only)
    parameter integer WSET = 0              // the preload files w<WSET>_<v>_<h>.hex (simulation core only)
) (
    input  wire          clk,
    input  wire          rst,          // synchronous, active high
    input  wire          en,
    input  wire [767:0] a_row,        // byte k = x[k], two's complement
    input  wire          in_valid,
    output reg  [1279:0] c_row,        // byte n = y[n]
    output reg           out_valid,
    output reg           out_last
);
    localparam K = 96, N = 160, R = 128, C = 64;
    localparam V = 1, H = 3;              // row tiles, column tiles
    localparam RU = 96, CU = 64;          // the pass extents (rtl/spec/gemm.md, P29)
    localparam QD = 2;                       // the queue's depth: the rows in flight

    // ------------------------------------------------------------------
    // 1 -- row in: byte i of the row drives act_in[i] (lane v = bytes v*R .. v*R + RU - 1)
    // ------------------------------------------------------------------
    wire       take = en && in_valid;
    reg  [3:0] in_cnt;                         // planes left in the burst
    wire       act_en = (in_cnt != 4'd0);
    wire [V*RU-1:0] act_in;
    always @(posedge clk) begin
        if (rst)         in_cnt <= 4'd0;
        else if (take)   in_cnt <= 4'd8;
        else if (act_en) in_cnt <= in_cnt - 4'd1;
    end
    genvar i;
    generate
        for (i = 0; i < V*RU; i = i + 1) begin : g_in
            if (i < K) begin : g_byte
                reg [7:0] xb;
                always @(posedge clk) begin
                    if (rst)         xb <= 8'd0;
                    else if (take)   xb <= a_row[8*i +: 8];
                    else if (act_en) xb <= {1'b0, xb[7:1]};
                end
                assign act_in[i] = xb[0];
            end else begin : g_pad
                assign act_in[i] = 1'b0;       // rows beyond K
            end
        end
    endgenerate

    // ------------------------------------------------------------------
    // 2 -- the GEMM: V x H crossbars in lock-step
    // ------------------------------------------------------------------
    wire [H*CU-1:0] data_out;
    wire            plane_valid, g_ready, g_done, g_full;
    gemm_top #(.K(K), .N(N), .R(R), .C(C), .P(8), .ROWS_USED(RU), .COLS_USED(CU)) u_gemm (
        .clk(clk), .reset(rst), .act_in(act_in), .act_en(act_en),
        .weight_in(8'd0), .weight_en(1'b0),
        .MSB_SA_Ready(g_ready), .data_out(data_out), .dpe_done(g_done), .reg_full(g_full), .out_valid(plane_valid)
    );

    // ------------------------------------------------------------------
    // 3 -- row out: 7 planes per column; plane 7 completes the row (column i is data_out[i])
    // ------------------------------------------------------------------
    reg  [2:0]     out_cnt;
    wire           row_done = plane_valid && (out_cnt == 3'd7);
    wire [8*N-1:0] row_now;
    always @(posedge clk) begin
        if (rst)              out_cnt <= 3'd0;
        else if (plane_valid) out_cnt <= out_cnt + 3'd1;
    end
    generate
        for (i = 0; i < N; i = i + 1) begin : g_out
            reg [6:0] yb;
            always @(posedge clk) if (plane_valid) yb <= {data_out[i], yb[6:1]};
            assign row_now[8*i +: 8] = {data_out[i], yb};
        end
    endgenerate

    // ------------------------------------------------------------------
    // 4 -- the queue and the output register: a call gives the oldest row
    // ------------------------------------------------------------------
    reg  [8*N-1:0] q [0:QD-1];
    reg  [7:0]     q_n;                        // rows that wait
    reg  [31:0]    m_cnt;                      // the row's index in its model input
    wire           pop = en && (q_n != 8'd0);
    integer        j;
    always @(posedge clk) begin
        if (rst) begin
            q_n       <= 8'd0;
            m_cnt     <= 32'd0;
            out_valid <= 1'b0;
            out_last  <= 1'b0;
            c_row     <= {(8*N){1'b0}};
        end else begin
            if (en) begin
                out_valid <= pop;
                out_last  <= pop && (m_cnt == M - 1);
                if (pop) begin
                    c_row <= q[0];
                    m_cnt <= (m_cnt == M - 1) ? 32'd0 : m_cnt + 32'd1;
                end
            end
            if (pop) for (j = 0; j < QD - 1; j = j + 1) q[j] <= q[j+1];
            if (row_done) q[q_n - pop] <= row_now;
            q_n <= q_n + row_done - pop;
        end
    end

    // ------------------------------------------------------------------
    // 5 -- simulation only: the error flag, and the preload of each crossbar's weights and mode through the
    //      hierarchy, as rtl/'s testbenches do (R8). dpe clears mode_q on reset and latches nl_dpe_control only on a
    //      weight strobe, which never comes: the mode is set each time rst falls.
    // ------------------------------------------------------------------
    localparam WDIR = "weights";   // the preload files' folder
    reg err = 1'b0;                              // sticky: a row taken inside a burst, or the queue over its depth
    always @(posedge clk) begin
        if (!rst && take && act_en) err <= 1'b1;
        if (!rst && row_done && !pop && q_n == QD) err <= 1'b1;
    end
    task set_modes;
        begin
            u_gemm.gen_v[0].gen_h[0].u_dpe.mode_q = MODE;
            u_gemm.gen_v[0].gen_h[1].u_dpe.mode_q = MODE;
            u_gemm.gen_v[0].gen_h[2].u_dpe.mode_q = MODE;
        end
    endtask
    reg [8*1024-1:0] wfile;
    initial begin
        if (MODE != 0 && MODE != 1) begin $display("ERROR gemm_128x64_96_160: MODE %0d is not 0 or 1", MODE); $finish; end
        if (MODE == 1 && V != 1) begin $display("ERROR gemm_128x64_96_160: MODE relu needs one row tile (K <= R)"); $finish; end
        $sformat(wfile, "%0s/w%0d_0_0.hex", WDIR, WSET); $readmemh(wfile, u_gemm.gen_v[0].gen_h[0].u_dpe.weights);
        $sformat(wfile, "%0s/w%0d_0_1.hex", WDIR, WSET); $readmemh(wfile, u_gemm.gen_v[0].gen_h[1].u_dpe.weights);
        $sformat(wfile, "%0s/w%0d_0_2.hex", WDIR, WSET); $readmemh(wfile, u_gemm.gen_v[0].gen_h[2].u_dpe.weights);
        set_modes;
    end
    always @(negedge rst) set_modes;

endmodule

//------> /home/tools/siemens/catapult/Mgc_home/pkgs/siflibs/ccs_genreg_v1.v 
//------------------------------------------------------------------------------
// Catapult Synthesis - Sample I/O Port Library
//
// Copyright (c) 2003-2017 Mentor Graphics Corp.
//       All Rights Reserved
//
// This document may be used and distributed without restriction provided that
// this copyright statement is not removed from the file and that any derivative
// work contains this copyright notice.
//
// The design information contained in this file is intended to be an example
// of the functionality which the end user may study in preparation for creating
// their own custom interfaces. This design does not necessarily present a 
// complete implementation of the named protocol or standard.
//
//------------------------------------------------------------------------------

module ccs_genreg_v1 (clk, en, arst, srst, d, z);
    parameter integer width   = 1;
    parameter integer ph_clk  = 1;
    parameter integer ph_en   = 1;
    parameter integer ph_arst = 0;
    parameter integer ph_srst = 1;
    parameter         has_en  = 1'b1;

    input clk;
    input en;
    input arst;
    input srst;
    input      [width-1:0] d;
    output reg [width-1:0] z;

    //  Generate parameters
    //  ph_clk | ph_arst | has_en     Label:
    //    1        1          1       GEN_CLK1_ARST1_EN1
    //    1        1          0       GEN_CLK1_ARST1_EN0
    //    1        0          1       GEN_CLK1_ARST0_EN1
    //    1        0          0       GEN_CLK1_ARST0_EN0
    //    0        1          1       GEN_CLK0_ARST1_EN1
    //    0        1          0       GEN_CLK0_ARST1_EN0
    //    0        0          1       GEN_CLK0_ARST0_EN1
    //    0        0          0       GEN_CLK0_ARST0_EN0
    
    generate 
      // Pos edge clock, pos edge async reset, has enable
      if (ph_clk == 1 & ph_arst == 1 & has_en == 1)
      begin: GEN_CLK1_ARST1_EN1
        always @(posedge clk or posedge arst)
          if (arst == 1'b1)
            z <= {width{1'b0}};
          else if (srst == $unsigned(ph_srst))
            z <= {width{1'b0}};
          else if (en == $unsigned(ph_en))
            z <= d;
      end  //GEN_CLK1_ARST1_EN1

      // Pos edge clock, pos edge async reset, no enable
      else if (ph_clk == 1 & ph_arst == 1 & has_en == 0)
      begin: GEN_CLK1_ARST1_EN0
        always @(posedge clk or posedge arst)
          if (arst == 1'b1)
            z <= {width{1'b0}};
          else if (srst == $unsigned(ph_srst))
            z <= {width{1'b0}};
          else
            z <= d;
      end  //GEN_CLK1_ARST1_EN0

      // Pos edge clock, neg edge async reset, has enable
      else if (ph_clk == 1 & ph_arst == 0 & has_en == 1)
      begin: GEN_CLK1_ARST0_EN1
        always @(posedge clk or negedge arst)
          if (arst == 1'b0)
            z <= {width{1'b0}};
          else if (srst == $unsigned(ph_srst))
            z <= {width{1'b0}};
          else if (en == $unsigned(ph_en))
            z <= d;
      end  //GEN_CLK1_ARST0_EN1

      // Pos edge clock, neg edge async reset, no enable
      else if (ph_clk == 1 & ph_arst == 0 & has_en == 0)
      begin: GEN_CLK1_ARST0_EN0
        always @(posedge clk or negedge arst)
          if (arst == 1'b0)
            z <= {width{1'b0}};
          else if (srst == $unsigned(ph_srst))
            z <= {width{1'b0}};
          else
            z <= d;
      end  //GEN_CLK1_ARST0_EN0


      // Neg edge clock, pos edge async reset, has enable
      if (ph_clk == 0 & ph_arst == 1 & has_en == 1)
      begin: GEN_CLK0_ARST1_EN1
        always @(negedge clk or posedge arst)
          if (arst == 1'b1)
            z <= {width{1'b0}};
          else if (srst == $unsigned(ph_srst))
            z <= {width{1'b0}};
          else if (en == $unsigned(ph_en))
            z <= d;
      end  //GEN_CLK0_ARST1_EN1

      // Neg edge clock, pos edge async reset, no enable
      else if (ph_clk == 0 & ph_arst == 1 & has_en == 0)
      begin: GEN_CLK0_ARST1_EN0
        always @(negedge clk or posedge arst)
          if (arst == 1'b1)
            z <= {width{1'b0}};
          else if (srst == $unsigned(ph_srst))
            z <= {width{1'b0}};
          else
            z <= d;
      end  //GEN_CLK0_ARST1_EN0

      // Neg edge clock, neg edge async reset, has enable
      else if (ph_clk == 0 & ph_arst == 0 & has_en == 1)
      begin: GEN_CLK0_ARST0_EN1
        always @(negedge clk or negedge arst)
          if (arst == 1'b0)
            z <= {width{1'b0}};
          else if (srst == $unsigned(ph_srst))
            z <= {width{1'b0}};
          else if (en == $unsigned(ph_en))
            z <= d;
      end  //GEN_CLK0_ARST0_EN1

      // Neg edge clock, neg edge async reset, no enable
      else if (ph_clk == 0 & ph_arst == 0 & has_en == 0)
      begin: GEN_CLK0_ARST0_EN0
        always @(negedge clk or negedge arst)
          if (arst == 1'b0)
            z <= {width{1'b0}};
          else if (srst == $unsigned(ph_srst))
            z <= {width{1'b0}};
          else
            z <= d;
      end  //GEN_CLK0_ARST0_EN0
    endgenerate
endmodule


//------> /home/tools/siemens/catapult/Mgc_home/pkgs/siflibs/ccs_fifo_wait_core_v5.v 
//------------------------------------------------------------------------------
// Catapult Synthesis - Sample I/O Port Library
//
// Copyright (c) 2003-2017 Mentor Graphics Corp.
//       All Rights Reserved
//
// This document may be used and distributed without restriction provided that
// this copyright statement is not removed from the file and that any derivative
// work contains this copyright notice.
//
// The design information contained in this file is intended to be an example
// of the functionality which the end user may study in preparation for creating
// their own custom interfaces. This design does not necessarily present a 
// complete implementation of the named protocol or standard.
//
//------------------------------------------------------------------------------

/*
 *            _________________________________________________
 * WRITER    |                                                 |   READER
 *           |               ccs_fifo_wait_core                |
 *           |             _____________________               |
 *        --<|  din_rdy --<|  ---------------- <|--- dout_rdy <|---
 *           |             |       FIFO         |              |
 *        ---|> din_vld ---|> ----------------  |>-- dout_vld  |>--
 *        ---|>     din ---|> ----------------  |>-- dout      |>--
 *           |             |____________________|              |
 *           |_________________________________________________|
 *
 *    rdy    - can be considered as a notFULL signal
 *    vld    - can be considered as a notEMPTY signal
 *    is_idle - clk can be safely gated
 *
 * Change History:
 *    2019-01-24 - Add assertion to verify rdy signal behavior under reset.
 *                 Fix bug in that behavior.
 */

module ccs_fifo_wait_core_v5 (clk, en, arst, srst, din_vld, din_rdy, din, dout_vld, dout_rdy, dout, sd, is_idle);

    parameter integer rscid    = 0;     // resource ID
    parameter integer width    = 8;     // fifo width
    parameter integer sz_width = 8;     // size of port for elements in fifo
    parameter integer fifo_sz  = 8;     // fifo depth
    parameter integer ph_clk   = 1;     // clock polarity 1=rising edge, 0=falling edge
    parameter integer ph_en    = 1;     // clock enable polarity
    parameter integer ph_arst  = 1;     // async reset polarity
    parameter integer ph_srst  = 1;     // sync reset polarity
    parameter integer ph_log2  = 3;     // log2(fifo_sz)

    input                 clk;
    input                 en;
    input                 arst;
    input                 srst;
    input                 din_vld;    // writer has valid data
    output                din_rdy;    // fifo ready for data (not full)
    input  [width-1:0]    din;
    output                dout_vld;   // fifo has valid data (not empty)
    input                 dout_rdy;   // reader ready for data
    output [width-1:0]    dout;
    output [sz_width-1:0] sd;
    output                is_idle;

    localparam integer fifo_b  = width * fifo_sz;
    localparam integer fifo_mx = (fifo_sz > 0) ? (fifo_sz-1) : 0 ;
    localparam integer fifo_mx_over_8 = fifo_mx / 8 ;

    reg      [fifo_mx:0] stat_pre;
    wire     [fifo_mx:0] stat;
    reg      [( (fifo_b > 0) ? fifo_b : 1)-1:0] buff_pre;
    wire     [( (fifo_b > 0) ? fifo_b : 1)-1:0] buff;
    reg      [fifo_mx:0] en_l;
    reg      [fifo_mx_over_8:0] en_l_s;

    reg      [width-1:0] buff_nxt;

    reg                  stat_nxt;
    reg                  stat_behind;
    reg                  stat_ahead;
    reg                  stat_tail;
    reg                  en_l_var;

    integer              i;
    genvar               eni;

    wire [32:0]          size_t;
    reg  [31:0]          count;
    reg  [31:0]          count_t;
    reg  [32:0]          n_elem;
    wire                 din_rdy_drv;
    wire                 dout_vld_drv;
    wire                 din_vld_int;
    wire                 hs_init;
    wire                 active;
    wire                 is_idle_drv;

    // synopsys translate_off
    reg  [31:0]          peak;
    initial
    begin
      peak  = 32'b0;
    end
    // synopsys translate_on

    assign din_rdy = din_rdy_drv;
    assign dout_vld = dout_vld_drv;
    assign is_idle = is_idle_drv;

    generate
    if ( fifo_sz > 0 )
    begin: FIFO_REG
      assign din_vld_int = din_vld & hs_init;
      assign din_rdy_drv = (dout_rdy | (~stat[0])) & hs_init;
      assign dout_vld_drv = din_vld_int | stat[fifo_sz-1];

      assign active = (din_vld_int & din_rdy_drv) | (dout_rdy & dout_vld_drv);
      assign is_idle_drv = (~active) & hs_init;

      assign size_t = (count - {31'b0, (dout_rdy & stat[fifo_sz-1])}) + {31'b0, din_vld_int};
      assign sd = size_t[sz_width-1:0];

      assign dout = (stat[fifo_sz-1]) ? buff[fifo_b-1:width*(fifo_sz-1)] : din;

      always @(*)
      begin: FIFOPROC
        n_elem = 33'b0;
        for (i = fifo_sz-1; i >= 0; i = i - 1)
        begin
          stat_behind = (i != 0) ? stat[i-1] : 1'b0;
          stat_ahead  = (i != (fifo_sz-1)) ? stat[i+1] : 1'b1;

          // Determine if this buffer element will have data
          stat_nxt = stat_ahead &                       // valid element ahead of this one (or head)
                       (stat_behind                     // valid element behind this one
                         | (stat[i] & (~dout_rdy))      // valid element and output not ready (in use and not shifted)
                         | (stat[i] & din_vld_int)      // valid element and input has data
                         | (din_vld_int & (~dout_rdy))  // input has data and output not ready
                       );
          stat_pre[i] = stat_nxt;

          // First empty elem when not shifting or last valid elem after shifting (assumes stat_behind == 0)
          stat_tail = stat_ahead & (((~stat[i]) & (~dout_rdy)) | (stat[i] & dout_rdy));

          if (dout_rdy & stat_behind)
          begin
            // shift valid element
            buff_nxt[0+:width] = buff[width*(i-1)+:width];
            en_l_var = 1'b1;
          end
          else if (din_vld_int & stat_tail)
          begin
            // update tail with input data
            buff_nxt = din;
            en_l_var = 1'b1;
          end
          else
          begin
            // no-op, disable register
            buff_nxt = din; // Don't care input to disabled flop
            en_l_var = 1'b0;
          end
          buff_pre[width*i+:width] = buff_nxt[0+:width];

          if (ph_en != 0) //spyglass disable W159
            en_l[i] = en & en_l_var;
          else
            en_l[i] = en | ~en_l_var;

          if ((stat_ahead == 1'b1) & (stat[i] == 1'b0))
            //found tail, update the number of elements for count
            n_elem = ($unsigned(fifo_sz) - 1) - $unsigned(i);
        end //for loop

        // Enable for stat registers (partitioned into banks of eight)
        // Take care of the head first
        if (ph_en != 0) //spyglass disable W159
          en_l_s[(((fifo_sz > 0) ? fifo_sz : 1)-1)/8] = en & active;
        else
          en_l_s[(((fifo_sz > 0) ? fifo_sz : 1)-1)/8] = en | ~active;

        // Now every eight
        for (i = fifo_sz-1; i >= 7; i = i - 1)
        begin
          if (($unsigned(i) % 32'd8) == 0)
          begin
            if (ph_en != 0) //spyglass disable W159
              en_l_s[(i/8)-1] = en & (stat[i]) & (active);
            else
              en_l_s[(i/8)-1] = (en) | (~stat[i]) | (~active);
          end
        end

        // Update count and peak
        if ( stat[fifo_sz-1] == 1'b0 )
          count_t = 32'b0;
        else if ( stat[0] == 1'b1 )
          count_t = fifo_sz;
        else
          count_t = n_elem[31:0];
        count = count_t;
        // synopsys translate_off
        peak = (peak < count) ? count : peak;
        // synopsys translate_on
      end //FIFOPROC

      // Handshake valid after reset
      ccs_genreg_v1
      #(
        .width   (1),
        .ph_clk  (ph_clk),
        .ph_en   (1),
        .ph_arst (ph_arst),
        .ph_srst (ph_srst),
        .has_en  (1'b0)
      )
      HS_INIT_REG
      (
        .clk     (clk),
        .en      (1'b1),
        .arst    (arst),
        .srst    (srst),
        .d       (1'b1),
        .z       (hs_init)
      );

      // Buffer and status registers
      for (eni = fifo_sz-1; eni >= 0; eni = eni - 1)
      begin: GEN_REGS
        ccs_genreg_v1
        #(
          .width   (1),
          .ph_clk  (ph_clk),
          .ph_en   (ph_en),
          .ph_arst (ph_arst),
          .ph_srst (ph_srst),
          .has_en  (1'b1)
        )
        STATREG
        (
          .clk     (clk),
          .en      (en_l_s[eni/8]),
          .arst    (arst),
          .srst    (srst),
          .d       (stat_pre[eni]),
          .z       (stat[eni])
        );

        ccs_genreg_v1
        #(
          .width   (width),
          .ph_clk  (ph_clk),
          .ph_en   (ph_en),
          .ph_arst (ph_arst),
          .ph_srst (ph_srst),
          .has_en  (1'b1)
        )
        BUFREG
        (
          .clk     (clk),
          .en      (en_l[eni]),
          .arst    (arst),
          .srst    (srst),
          .d       (buff_pre[width*eni+:width]),
          .z       (buff[width*eni+:width])
        );
      end

    end
    else
    begin: FEED_THRU
      assign din_rdy_drv  = dout_rdy;
      assign dout_vld_drv = din_vld;
      assign dout     = din;
      // non-blocking is not II=1 when fifo_sz=0
      assign sd = {{(sz_width-1){1'b0}}, (din_vld & ~dout_rdy)};
      assign is_idle_drv = ~(din_vld & dout_rdy);
    end
    endgenerate

`ifdef RDY_ASRT
    generate
    if (ph_clk==1)
    begin: POS_CLK_ASSERT

       property rdyAsrt ;
         @(posedge clk) (srst==ph_srst) |=> (din_rdy==0);
       endproperty
       a1Pos: assert property(rdyAsrt);

       property rdyAsrtASync ;
         @(posedge clk) (arst==ph_arst) |-> (din_rdy==0);
       endproperty
       a2Pos: assert property(rdyAsrtASync);

    end else if (ph_clk==0)
    begin: NEG_CLK_ASSERT

       property rdyAsrt ;
         @(negedge clk) ((srst==ph_srst) || (arst==ph_arst)) |=> (din_rdy==0);
       endproperty
       a1Neg: assert property(rdyAsrt);

       property rdyAsrtASync ;
         @(negedge clk) (arst==ph_arst) |-> (din_rdy==0);
       endproperty
       a2Neg: assert property(rdyAsrtASync);

    end
    endgenerate
`endif

endmodule

//------> /home/tools/siemens/catapult/Mgc_home/pkgs/siflibs/ccs_pipe_v6.v 
//------------------------------------------------------------------------------
// Catapult Synthesis - Sample I/O Port Library
//
// Copyright (c) 2003-2017 Mentor Graphics Corp.
//       All Rights Reserved
//
// This document may be used and distributed without restriction provided that
// this copyright statement is not removed from the file and that any derivative
// work contains this copyright notice.
//
// The design information contained in this file is intended to be an example
// of the functionality which the end user may study in preparation for creating
// their own custom interfaces. This design does not necessarily present a 
// complete implementation of the named protocol or standard.
//
//------------------------------------------------------------------------------
/*
 *
 *            _______________________________________________
 * WRITER    |                                              |          READER
 *           |                 ccs_pipe                     |
 *           |            ______________________            |
 *        --<| din_rdy --<|  ---------------- <|---dout_rdy<|---
 *           |            |       FIFO         |            |
 *        ---|>din_vld ---|> ----------------  |>--dout_vld |>--
 *        ---|>din -------|> ----------------  |> -----dout |>--
 *           |            |____________________|            |
 *           |______________________________________________|
 *
 *    din_rdy     - can be considered as a notFULL signal
 *    dout_vld    - can be considered as a notEMPTY signal
 *    write_stall - an internal debug signal formed from din_vld & !din_rdy
 *    read_stall  - an internal debug signal formed from dout_rdy & !dout_vld
 *    is_idle     - indicates the clock can be safely gated
 *    stall_ctrl  - Stall the pipe(fifo).  Used by STALL_FLAG_SV directive
 */

module ccs_pipe_v6 (clk, en, arst, srst, din_rdy, din_vld, din, dout_rdy, dout_vld, dout, 
                    sz, sz_req, is_idle);

    parameter integer rscid    = 0; // resource ID
    parameter integer width    = 8; // fifo width
    parameter integer sz_width = 8; // width of size of elements in fifo
    parameter integer fifo_sz  = 8; // fifo depth
    parameter integer log2_sz  = 3; // log2(fifo_sz)
    parameter integer ph_clk   = 1; // clock polarity 1=rising edge, 0=falling edge
    parameter integer ph_en    = 1; // clock enable polarity
    parameter integer ph_arst  = 1; // async reset polarity
    parameter integer ph_srst  = 1; // sync reset polarity

    // clock 
    input              clk;
    input              en;
    input              arst;
    input              srst;

    // writer
    output             din_rdy;
    input              din_vld;
    input  [width-1:0] din;

    // reader
    input              dout_rdy;
    output             dout_vld;
    output [width-1:0] dout;

    // size
    output [sz_width-1:0] sz;
    input                 sz_req;
    output                is_idle;

    localparam stallOff = 0; 
    wire                  stall_ctrl;
    assign stall_ctrl = stallOff;
   
    // synopsys translate_off
    wire   write_stall;
    wire   read_stall;
    assign write_stall = (din_vld & !din_rdy) | stall_ctrl;
    assign read_stall  = (dout_rdy & !dout_vld) | stall_ctrl;
    // synopsys translate_on

    wire    tmp_din_rdy;
    assign  din_rdy = tmp_din_rdy & !stall_ctrl;
    wire    tmp_dout_vld;
    assign  dout_vld = tmp_dout_vld & !stall_ctrl;
   
    ccs_fifo_wait_core_v5
    #(
        .rscid    (rscid),
        .width    (width),
        .sz_width (sz_width),
        .fifo_sz  (fifo_sz),
        .ph_clk   (ph_clk),
        .ph_en    (ph_en),
        .ph_arst  (ph_arst),
        .ph_srst  (ph_srst),
        .ph_log2  (log2_sz)
    )
    FIFO
    (
        .clk      (clk),
        .en       (en),
        .arst     (arst),
        .srst     (srst),
        .din_vld  (din_vld & !stall_ctrl),
        .din_rdy  (tmp_din_rdy),
        .din      (din),
        .dout_vld (tmp_dout_vld),
        .dout_rdy (dout_rdy & !stall_ctrl),
        .dout     (dout),
        .sd       (sz),
        .is_idle  (is_idle)
    );

endmodule


//------> out/project/myproject_prj/myproject.v1/rtl.v 
// ----------------------------------------------------------------------
//  HLS HDL:        Verilog Netlister
//  HLS Version:    2026.1_1/1274012 Production Release
//  HLS Date:       Thu Mar 12 18:35:35 PDT 2026
// 
//  Generated by:   jiajunh5@en4230429l
//  Generated date: Sun Nov 29 14:34:47 2026
// ----------------------------------------------------------------------

// 
// ------------------------------------------------------------------
//  Design Unit:    gemm_fc1_stage_core_core_fsm
//  FSM Module
// ------------------------------------------------------------------


module gemm_fc1_stage_core_core_fsm (
  clk, rst, core_wen, fsm_output, RUN_C_0_tr0
);
  input clk;
  input rst;
  input core_wen;
  output [1:0] fsm_output;
  reg [1:0] fsm_output;
  input RUN_C_0_tr0;


  // FSM State Type Declaration for gemm_fc1_stage_core_core_fsm_1
  parameter
    main_C_0 = 1'd0,
    RUN_C_0 = 1'd1;

  reg  state_var;
  reg  state_var_NS;


  // Interconnect Declarations for Component Instantiations 
  always @(*)
  begin : gemm_fc1_stage_core_core_fsm_1
    case (state_var)
      RUN_C_0 : begin
        fsm_output = 2'b10;
        if ( RUN_C_0_tr0 ) begin
          state_var_NS = main_C_0;
        end
        else begin
          state_var_NS = RUN_C_0;
        end
      end
      // main_C_0
      default : begin
        fsm_output = 2'b01;
        state_var_NS = RUN_C_0;
      end
    endcase
  end

  always @(posedge clk) begin
    if ( rst ) begin
      state_var <= main_C_0;
    end
    else if ( core_wen ) begin
      state_var <= state_var_NS;
    end
  end

endmodule

// ------------------------------------------------------------------
//  Design Unit:    gemm_fc1_stage_core_staller
// ------------------------------------------------------------------


module gemm_fc1_stage_core_staller (
  clk, rst, core_wen, core_wten, x_rsci_wen_comp, layer10_out_rsci_wen_comp
);
  input clk;
  input rst;
  output core_wen;
  output core_wten;
  input x_rsci_wen_comp;
  input layer10_out_rsci_wen_comp;


  // Interconnect Declarations
  reg core_wten_reg;


  // Interconnect Declarations for Component Instantiations 
  assign core_wen = x_rsci_wen_comp & layer10_out_rsci_wen_comp;
  assign core_wten = core_wten_reg;
  always @(posedge clk) begin
    if ( rst ) begin
      core_wten_reg <= 1'b0;
    end
    else begin
      core_wten_reg <= ~ core_wen;
    end
  end
endmodule

// ------------------------------------------------------------------
//  Design Unit:    gemm_fc1_stage_core_gemm_rsci_gemm_rsc_wait_dp
// ------------------------------------------------------------------


module gemm_fc1_stage_core_gemm_rsci_gemm_rsc_wait_dp (
  clk, rst, gemm_rsci_c_row_mxwt, gemm_rsci_out_valid_mxwt, gemm_rsci_biwt, gemm_rsci_bdwt,
      gemm_rsci_c_row, gemm_rsci_out_valid
);
  input clk;
  input rst;
  output [1279:0] gemm_rsci_c_row_mxwt;
  output gemm_rsci_out_valid_mxwt;
  input gemm_rsci_biwt;
  input gemm_rsci_bdwt;
  input [1279:0] gemm_rsci_c_row;
  input gemm_rsci_out_valid;


  // Interconnect Declarations
  reg gemm_rsci_bcwt;
  reg [1279:0] gemm_rsci_c_row_bfwt;
  reg gemm_rsci_out_valid_bfwt;


  // Interconnect Declarations for Component Instantiations 
  assign gemm_rsci_c_row_mxwt = MUX_v_1280_2_2(gemm_rsci_c_row, gemm_rsci_c_row_bfwt,
      gemm_rsci_bcwt);
  assign gemm_rsci_out_valid_mxwt = MUX_s_1_2_2(gemm_rsci_out_valid, gemm_rsci_out_valid_bfwt,
      gemm_rsci_bcwt);
  always @(posedge clk) begin
    if ( rst ) begin
      gemm_rsci_bcwt <= 1'b0;
    end
    else begin
      gemm_rsci_bcwt <= ~((~(gemm_rsci_bcwt | gemm_rsci_biwt)) | gemm_rsci_bdwt);
    end
  end
  always @(posedge clk) begin
    if ( gemm_rsci_biwt ) begin
      gemm_rsci_c_row_bfwt <= gemm_rsci_c_row;
      gemm_rsci_out_valid_bfwt <= gemm_rsci_out_valid;
    end
  end

  function automatic  MUX_s_1_2_2;
    input  input_0;
    input  input_1;
    input  sel;
    reg  result;
  begin
    case (sel)
      1'b0 : begin
        result = input_0;
      end
      default : begin
        result = input_1;
      end
    endcase
    MUX_s_1_2_2 = result;
  end
  endfunction


  function automatic [1279:0] MUX_v_1280_2_2;
    input [1279:0] input_0;
    input [1279:0] input_1;
    input  sel;
    reg [1279:0] result;
  begin
    case (sel)
      1'b0 : begin
        result = input_0;
      end
      default : begin
        result = input_1;
      end
    endcase
    MUX_v_1280_2_2 = result;
  end
  endfunction

endmodule

// ------------------------------------------------------------------
//  Design Unit:    gemm_fc1_stage_core_gemm_rsci_gemm_rsc_wait_ctrl
// ------------------------------------------------------------------


module gemm_fc1_stage_core_gemm_rsci_gemm_rsc_wait_ctrl (
  core_wen, core_wten, gemm_rsci_oswt, gemm_rsci_biwt, gemm_rsci_bdwt, gemm_rsci_biwt_pff,
      gemm_rsci_oswt_pff
);
  input core_wen;
  input core_wten;
  input gemm_rsci_oswt;
  output gemm_rsci_biwt;
  output gemm_rsci_bdwt;
  output gemm_rsci_biwt_pff;
  input gemm_rsci_oswt_pff;



  // Interconnect Declarations for Component Instantiations 
  assign gemm_rsci_bdwt = gemm_rsci_oswt & core_wen;
  assign gemm_rsci_biwt = (~ core_wten) & gemm_rsci_oswt;
  assign gemm_rsci_biwt_pff = core_wen & gemm_rsci_oswt_pff;
endmodule

// ------------------------------------------------------------------
//  Design Unit:    gemm_fc1_stage_core_wait_dp
// ------------------------------------------------------------------


module gemm_fc1_stage_core_wait_dp (
  clk, rst, layer10_out_rsci_irdy, layer10_out_rsci_irdy_oreg
);
  input clk;
  input rst;
  input layer10_out_rsci_irdy;
  output layer10_out_rsci_irdy_oreg;


  // Interconnect Declarations
  reg layer10_out_rsci_irdy_oreg_rneg;


  // Interconnect Declarations for Component Instantiations 
  assign layer10_out_rsci_irdy_oreg = ~ layer10_out_rsci_irdy_oreg_rneg;
  always @(posedge clk) begin
    if ( rst ) begin
      layer10_out_rsci_irdy_oreg_rneg <= 1'b0;
    end
    else begin
      layer10_out_rsci_irdy_oreg_rneg <= ~ layer10_out_rsci_irdy;
    end
  end
endmodule

// ------------------------------------------------------------------
//  Design Unit:    gemm_fc1_stage_core_layer10_out_rsci_layer10_out_wait_dp
// ------------------------------------------------------------------


module gemm_fc1_stage_core_layer10_out_rsci_layer10_out_wait_dp (
  clk, rst, layer10_out_rsci_oswt, layer10_out_rsci_wen_comp, layer10_out_rsci_biwt,
      layer10_out_rsci_bdwt, layer10_out_rsci_bcwt
);
  input clk;
  input rst;
  input layer10_out_rsci_oswt;
  output layer10_out_rsci_wen_comp;
  input layer10_out_rsci_biwt;
  input layer10_out_rsci_bdwt;
  output layer10_out_rsci_bcwt;
  reg layer10_out_rsci_bcwt;



  // Interconnect Declarations for Component Instantiations 
  assign layer10_out_rsci_wen_comp = (~ layer10_out_rsci_oswt) | layer10_out_rsci_biwt
      | layer10_out_rsci_bcwt;
  always @(posedge clk) begin
    if ( rst ) begin
      layer10_out_rsci_bcwt <= 1'b0;
    end
    else begin
      layer10_out_rsci_bcwt <= ~((~(layer10_out_rsci_bcwt | layer10_out_rsci_biwt))
          | layer10_out_rsci_bdwt);
    end
  end
endmodule

// ------------------------------------------------------------------
//  Design Unit:    gemm_fc1_stage_core_layer10_out_rsci_layer10_out_wait_ctrl
// ------------------------------------------------------------------


module gemm_fc1_stage_core_layer10_out_rsci_layer10_out_wait_ctrl (
  core_wen, layer10_out_rsci_oswt, layer10_out_rsci_irdy_oreg, layer10_out_rsci_biwt,
      layer10_out_rsci_bdwt, layer10_out_rsci_bcwt, layer10_out_rsci_ivld_core_sct
);
  input core_wen;
  input layer10_out_rsci_oswt;
  input layer10_out_rsci_irdy_oreg;
  output layer10_out_rsci_biwt;
  output layer10_out_rsci_bdwt;
  input layer10_out_rsci_bcwt;
  output layer10_out_rsci_ivld_core_sct;


  // Interconnect Declarations
  wire layer10_out_rsci_ogwt;


  // Interconnect Declarations for Component Instantiations 
  assign layer10_out_rsci_bdwt = layer10_out_rsci_oswt & core_wen;
  assign layer10_out_rsci_biwt = layer10_out_rsci_ogwt & layer10_out_rsci_irdy_oreg;
  assign layer10_out_rsci_ogwt = layer10_out_rsci_oswt & (~ layer10_out_rsci_bcwt);
  assign layer10_out_rsci_ivld_core_sct = layer10_out_rsci_ogwt;
endmodule

// ------------------------------------------------------------------
//  Design Unit:    gemm_fc1_stage_core_x_rsci_x_wait_dp
// ------------------------------------------------------------------


module gemm_fc1_stage_core_x_rsci_x_wait_dp (
  clk, rst, x_rsci_oswt, x_rsci_wen_comp, x_rsci_idat_mxwt, x_rsci_biwt, x_rsci_bdwt,
      x_rsci_bcwt, x_rsci_idat
);
  input clk;
  input rst;
  input x_rsci_oswt;
  output x_rsci_wen_comp;
  output [767:0] x_rsci_idat_mxwt;
  input x_rsci_biwt;
  input x_rsci_bdwt;
  output x_rsci_bcwt;
  reg x_rsci_bcwt;
  input [767:0] x_rsci_idat;


  // Interconnect Declarations
  reg [767:0] x_rsci_idat_bfwt;


  // Interconnect Declarations for Component Instantiations 
  assign x_rsci_wen_comp = (~ x_rsci_oswt) | x_rsci_biwt | x_rsci_bcwt;
  assign x_rsci_idat_mxwt = MUX_v_768_2_2(x_rsci_idat, x_rsci_idat_bfwt, x_rsci_bcwt);
  always @(posedge clk) begin
    if ( rst ) begin
      x_rsci_bcwt <= 1'b0;
    end
    else begin
      x_rsci_bcwt <= ~((~(x_rsci_bcwt | x_rsci_biwt)) | x_rsci_bdwt);
    end
  end
  always @(posedge clk) begin
    if ( x_rsci_biwt ) begin
      x_rsci_idat_bfwt <= x_rsci_idat;
    end
  end

  function automatic [767:0] MUX_v_768_2_2;
    input [767:0] input_0;
    input [767:0] input_1;
    input  sel;
    reg [767:0] result;
  begin
    case (sel)
      1'b0 : begin
        result = input_0;
      end
      default : begin
        result = input_1;
      end
    endcase
    MUX_v_768_2_2 = result;
  end
  endfunction

endmodule

// ------------------------------------------------------------------
//  Design Unit:    gemm_fc1_stage_core_x_rsci_x_wait_ctrl
// ------------------------------------------------------------------


module gemm_fc1_stage_core_x_rsci_x_wait_ctrl (
  core_wen, x_rsci_oswt, x_rsci_biwt, x_rsci_bdwt, x_rsci_bcwt, x_rsci_irdy_core_sct,
      x_rsci_ivld
);
  input core_wen;
  input x_rsci_oswt;
  output x_rsci_biwt;
  output x_rsci_bdwt;
  input x_rsci_bcwt;
  output x_rsci_irdy_core_sct;
  input x_rsci_ivld;


  // Interconnect Declarations
  wire x_rsci_ogwt;


  // Interconnect Declarations for Component Instantiations 
  assign x_rsci_bdwt = x_rsci_oswt & core_wen;
  assign x_rsci_biwt = x_rsci_ogwt & x_rsci_ivld;
  assign x_rsci_ogwt = x_rsci_oswt & (~ x_rsci_bcwt);
  assign x_rsci_irdy_core_sct = x_rsci_ogwt;
endmodule

// ------------------------------------------------------------------
//  Design Unit:    gemm_fc2_stage_core_core_fsm
//  FSM Module
// ------------------------------------------------------------------


module gemm_fc2_stage_core_core_fsm (
  clk, rst, core_wen, fsm_output, RUN_C_0_tr0
);
  input clk;
  input rst;
  input core_wen;
  output [1:0] fsm_output;
  reg [1:0] fsm_output;
  input RUN_C_0_tr0;


  // FSM State Type Declaration for gemm_fc2_stage_core_core_fsm_1
  parameter
    main_C_0 = 1'd0,
    RUN_C_0 = 1'd1;

  reg  state_var;
  reg  state_var_NS;


  // Interconnect Declarations for Component Instantiations 
  always @(*)
  begin : gemm_fc2_stage_core_core_fsm_1
    case (state_var)
      RUN_C_0 : begin
        fsm_output = 2'b10;
        if ( RUN_C_0_tr0 ) begin
          state_var_NS = main_C_0;
        end
        else begin
          state_var_NS = RUN_C_0;
        end
      end
      // main_C_0
      default : begin
        fsm_output = 2'b01;
        state_var_NS = RUN_C_0;
      end
    endcase
  end

  always @(posedge clk) begin
    if ( rst ) begin
      state_var <= main_C_0;
    end
    else if ( core_wen ) begin
      state_var <= state_var_NS;
    end
  end

endmodule

// ------------------------------------------------------------------
//  Design Unit:    gemm_fc2_stage_core_staller
// ------------------------------------------------------------------


module gemm_fc2_stage_core_staller (
  clk, rst, core_wen, core_wten, layer10_out_rsci_wen_comp, layer11_out_rsci_wen_comp,
      layer10_out_rsci_wen_comp_pff, layer11_out_rsci_wen_comp_pff
);
  input clk;
  input rst;
  output core_wen;
  output core_wten;
  input layer10_out_rsci_wen_comp;
  input layer11_out_rsci_wen_comp;
  input layer10_out_rsci_wen_comp_pff;
  input layer11_out_rsci_wen_comp_pff;


  // Interconnect Declarations
  reg core_wten_reg;


  // Interconnect Declarations for Component Instantiations 
  assign core_wten = core_wten_reg;
  assign core_wen = layer10_out_rsci_wen_comp_pff & layer11_out_rsci_wen_comp_pff;
  always @(posedge clk) begin
    if ( rst ) begin
      core_wten_reg <= 1'b0;
    end
    else begin
      core_wten_reg <= ~(layer10_out_rsci_wen_comp & layer11_out_rsci_wen_comp);
    end
  end
endmodule

// ------------------------------------------------------------------
//  Design Unit:    gemm_fc2_stage_core_gemm_rsci_gemm_rsc_wait_dp
// ------------------------------------------------------------------


module gemm_fc2_stage_core_gemm_rsci_gemm_rsc_wait_dp (
  clk, rst, gemm_rsci_c_row_mxwt, gemm_rsci_out_valid_mxwt, gemm_rsci_biwt, gemm_rsci_bdwt,
      gemm_rsci_c_row, gemm_rsci_out_valid
);
  input clk;
  input rst;
  output [383:0] gemm_rsci_c_row_mxwt;
  output gemm_rsci_out_valid_mxwt;
  input gemm_rsci_biwt;
  input gemm_rsci_bdwt;
  input [383:0] gemm_rsci_c_row;
  input gemm_rsci_out_valid;


  // Interconnect Declarations
  reg gemm_rsci_bcwt;
  reg [383:0] gemm_rsci_c_row_bfwt;
  reg gemm_rsci_out_valid_bfwt;


  // Interconnect Declarations for Component Instantiations 
  assign gemm_rsci_c_row_mxwt = MUX_v_384_2_2(gemm_rsci_c_row, gemm_rsci_c_row_bfwt,
      gemm_rsci_bcwt);
  assign gemm_rsci_out_valid_mxwt = MUX_s_1_2_2(gemm_rsci_out_valid, gemm_rsci_out_valid_bfwt,
      gemm_rsci_bcwt);
  always @(posedge clk) begin
    if ( rst ) begin
      gemm_rsci_bcwt <= 1'b0;
    end
    else begin
      gemm_rsci_bcwt <= ~((~(gemm_rsci_bcwt | gemm_rsci_biwt)) | gemm_rsci_bdwt);
    end
  end
  always @(posedge clk) begin
    if ( gemm_rsci_biwt ) begin
      gemm_rsci_c_row_bfwt <= gemm_rsci_c_row;
      gemm_rsci_out_valid_bfwt <= gemm_rsci_out_valid;
    end
  end

  function automatic  MUX_s_1_2_2;
    input  input_0;
    input  input_1;
    input  sel;
    reg  result;
  begin
    case (sel)
      1'b0 : begin
        result = input_0;
      end
      default : begin
        result = input_1;
      end
    endcase
    MUX_s_1_2_2 = result;
  end
  endfunction


  function automatic [383:0] MUX_v_384_2_2;
    input [383:0] input_0;
    input [383:0] input_1;
    input  sel;
    reg [383:0] result;
  begin
    case (sel)
      1'b0 : begin
        result = input_0;
      end
      default : begin
        result = input_1;
      end
    endcase
    MUX_v_384_2_2 = result;
  end
  endfunction

endmodule

// ------------------------------------------------------------------
//  Design Unit:    gemm_fc2_stage_core_gemm_rsci_gemm_rsc_wait_ctrl
// ------------------------------------------------------------------


module gemm_fc2_stage_core_gemm_rsci_gemm_rsc_wait_ctrl (
  core_wen, core_wten, gemm_rsci_oswt, gemm_rsci_biwt, gemm_rsci_bdwt, gemm_rsci_biwt_pff,
      gemm_rsci_oswt_pff
);
  input core_wen;
  input core_wten;
  input gemm_rsci_oswt;
  output gemm_rsci_biwt;
  output gemm_rsci_bdwt;
  output gemm_rsci_biwt_pff;
  input gemm_rsci_oswt_pff;



  // Interconnect Declarations for Component Instantiations 
  assign gemm_rsci_bdwt = gemm_rsci_oswt & core_wen;
  assign gemm_rsci_biwt = (~ core_wten) & gemm_rsci_oswt;
  assign gemm_rsci_biwt_pff = core_wen & gemm_rsci_oswt_pff;
endmodule

// ------------------------------------------------------------------
//  Design Unit:    gemm_fc2_stage_core_layer11_out_rsci_layer11_out_wait_dp
// ------------------------------------------------------------------


module gemm_fc2_stage_core_layer11_out_rsci_layer11_out_wait_dp (
  clk, rst, layer11_out_rsci_oswt, layer11_out_rsci_wen_comp, layer11_out_rsci_biwt,
      layer11_out_rsci_bdwt, layer11_out_rsci_bcwt, layer11_out_rsci_wen_comp_pff,
      layer11_out_rsci_oswt_pff, layer11_out_rsci_biwt_pff, layer11_out_rsci_bcwt_pff
);
  input clk;
  input rst;
  input layer11_out_rsci_oswt;
  output layer11_out_rsci_wen_comp;
  input layer11_out_rsci_biwt;
  input layer11_out_rsci_bdwt;
  output layer11_out_rsci_bcwt;
  output layer11_out_rsci_wen_comp_pff;
  input layer11_out_rsci_oswt_pff;
  input layer11_out_rsci_biwt_pff;
  output layer11_out_rsci_bcwt_pff;


  // Interconnect Declarations
  reg layer11_out_rsci_bcwt_reg;
  wire RUN_if_1_nor_rmff;


  // Interconnect Declarations for Component Instantiations 
  assign RUN_if_1_nor_rmff = ~((~(layer11_out_rsci_bcwt | layer11_out_rsci_biwt))
      | layer11_out_rsci_bdwt);
  assign layer11_out_rsci_wen_comp = (~ layer11_out_rsci_oswt) | layer11_out_rsci_biwt
      | layer11_out_rsci_bcwt;
  assign layer11_out_rsci_wen_comp_pff = (~ layer11_out_rsci_oswt_pff) | layer11_out_rsci_biwt_pff
      | layer11_out_rsci_bcwt_pff;
  assign layer11_out_rsci_bcwt = layer11_out_rsci_bcwt_reg;
  assign layer11_out_rsci_bcwt_pff = RUN_if_1_nor_rmff;
  always @(posedge clk) begin
    if ( rst ) begin
      layer11_out_rsci_bcwt_reg <= 1'b0;
    end
    else begin
      layer11_out_rsci_bcwt_reg <= RUN_if_1_nor_rmff;
    end
  end
endmodule

// ------------------------------------------------------------------
//  Design Unit:    gemm_fc2_stage_core_layer11_out_rsci_layer11_out_wait_ctrl
// ------------------------------------------------------------------


module gemm_fc2_stage_core_layer11_out_rsci_layer11_out_wait_ctrl (
  core_wen, layer11_out_rsci_oswt, layer11_out_rsci_irdy_oreg, layer11_out_rsci_biwt,
      layer11_out_rsci_bdwt, layer11_out_rsci_bcwt, layer11_out_rsci_ivld_core_sct,
      layer11_out_rsci_biwt_pff, layer11_out_rsci_oswt_pff, layer11_out_rsci_bcwt_pff,
      layer11_out_rsci_irdy_oreg_pff
);
  input core_wen;
  input layer11_out_rsci_oswt;
  input layer11_out_rsci_irdy_oreg;
  output layer11_out_rsci_biwt;
  output layer11_out_rsci_bdwt;
  input layer11_out_rsci_bcwt;
  output layer11_out_rsci_ivld_core_sct;
  output layer11_out_rsci_biwt_pff;
  input layer11_out_rsci_oswt_pff;
  input layer11_out_rsci_bcwt_pff;
  input layer11_out_rsci_irdy_oreg_pff;


  // Interconnect Declarations
  wire layer11_out_rsci_ogwt;


  // Interconnect Declarations for Component Instantiations 
  assign layer11_out_rsci_bdwt = layer11_out_rsci_oswt & core_wen;
  assign layer11_out_rsci_ogwt = layer11_out_rsci_oswt & (~ layer11_out_rsci_bcwt);
  assign layer11_out_rsci_ivld_core_sct = layer11_out_rsci_ogwt;
  assign layer11_out_rsci_biwt = layer11_out_rsci_ogwt & layer11_out_rsci_irdy_oreg;
  assign layer11_out_rsci_biwt_pff = layer11_out_rsci_oswt_pff & (~ layer11_out_rsci_bcwt_pff)
      & layer11_out_rsci_irdy_oreg_pff;
endmodule

// ------------------------------------------------------------------
//  Design Unit:    gemm_fc2_stage_core_wait_dp
// ------------------------------------------------------------------


module gemm_fc2_stage_core_wait_dp (
  clk, rst, layer10_out_rsci_ivld, layer10_out_rsci_ivld_oreg, layer11_out_rsci_irdy,
      layer11_out_rsci_irdy_oreg
);
  input clk;
  input rst;
  input layer10_out_rsci_ivld;
  output layer10_out_rsci_ivld_oreg;
  input layer11_out_rsci_irdy;
  output layer11_out_rsci_irdy_oreg;


  // Interconnect Declarations
  reg layer10_out_rsci_ivld_oreg_rneg;
  reg layer11_out_rsci_irdy_oreg_rneg;


  // Interconnect Declarations for Component Instantiations 
  assign layer10_out_rsci_ivld_oreg = ~ layer10_out_rsci_ivld_oreg_rneg;
  assign layer11_out_rsci_irdy_oreg = ~ layer11_out_rsci_irdy_oreg_rneg;
  always @(posedge clk) begin
    if ( rst ) begin
      layer10_out_rsci_ivld_oreg_rneg <= 1'b0;
      layer11_out_rsci_irdy_oreg_rneg <= 1'b0;
    end
    else begin
      layer10_out_rsci_ivld_oreg_rneg <= ~ layer10_out_rsci_ivld;
      layer11_out_rsci_irdy_oreg_rneg <= ~ layer11_out_rsci_irdy;
    end
  end
endmodule

// ------------------------------------------------------------------
//  Design Unit:    gemm_fc2_stage_core_layer10_out_rsci_layer10_out_wait_dp
// ------------------------------------------------------------------


module gemm_fc2_stage_core_layer10_out_rsci_layer10_out_wait_dp (
  clk, rst, layer10_out_rsci_oswt, layer10_out_rsci_wen_comp, layer10_out_rsci_idat_mxwt,
      layer10_out_rsci_biwt, layer10_out_rsci_bdwt, layer10_out_rsci_bcwt, layer10_out_rsci_idat,
      layer10_out_rsci_wen_comp_pff, layer10_out_rsci_oswt_pff, layer10_out_rsci_biwt_pff,
      layer10_out_rsci_bcwt_pff
);
  input clk;
  input rst;
  input layer10_out_rsci_oswt;
  output layer10_out_rsci_wen_comp;
  output [1279:0] layer10_out_rsci_idat_mxwt;
  input layer10_out_rsci_biwt;
  input layer10_out_rsci_bdwt;
  output layer10_out_rsci_bcwt;
  input [1279:0] layer10_out_rsci_idat;
  output layer10_out_rsci_wen_comp_pff;
  input layer10_out_rsci_oswt_pff;
  input layer10_out_rsci_biwt_pff;
  output layer10_out_rsci_bcwt_pff;


  // Interconnect Declarations
  reg [1279:0] layer10_out_rsci_idat_bfwt;
  reg layer10_out_rsci_bcwt_reg;
  wire RUN_if_nor_rmff;


  // Interconnect Declarations for Component Instantiations 
  assign RUN_if_nor_rmff = ~((~(layer10_out_rsci_bcwt | layer10_out_rsci_biwt)) |
      layer10_out_rsci_bdwt);
  assign layer10_out_rsci_idat_mxwt = MUX_v_1280_2_2(layer10_out_rsci_idat, layer10_out_rsci_idat_bfwt,
      layer10_out_rsci_bcwt);
  assign layer10_out_rsci_wen_comp = (~ layer10_out_rsci_oswt) | layer10_out_rsci_biwt
      | layer10_out_rsci_bcwt;
  assign layer10_out_rsci_wen_comp_pff = (~ layer10_out_rsci_oswt_pff) | layer10_out_rsci_biwt_pff
      | layer10_out_rsci_bcwt_pff;
  assign layer10_out_rsci_bcwt = layer10_out_rsci_bcwt_reg;
  assign layer10_out_rsci_bcwt_pff = RUN_if_nor_rmff;
  always @(posedge clk) begin
    if ( rst ) begin
      layer10_out_rsci_bcwt_reg <= 1'b0;
    end
    else begin
      layer10_out_rsci_bcwt_reg <= RUN_if_nor_rmff;
    end
  end
  always @(posedge clk) begin
    if ( layer10_out_rsci_biwt ) begin
      layer10_out_rsci_idat_bfwt <= layer10_out_rsci_idat;
    end
  end

  function automatic [1279:0] MUX_v_1280_2_2;
    input [1279:0] input_0;
    input [1279:0] input_1;
    input  sel;
    reg [1279:0] result;
  begin
    case (sel)
      1'b0 : begin
        result = input_0;
      end
      default : begin
        result = input_1;
      end
    endcase
    MUX_v_1280_2_2 = result;
  end
  endfunction

endmodule

// ------------------------------------------------------------------
//  Design Unit:    gemm_fc2_stage_core_layer10_out_rsci_layer10_out_wait_ctrl
// ------------------------------------------------------------------


module gemm_fc2_stage_core_layer10_out_rsci_layer10_out_wait_ctrl (
  core_wen, layer10_out_rsci_oswt, layer10_out_rsci_ivld_oreg, layer10_out_rsci_biwt,
      layer10_out_rsci_bdwt, layer10_out_rsci_bcwt, layer10_out_rsci_irdy_core_sct,
      layer10_out_rsci_biwt_pff, layer10_out_rsci_oswt_pff, layer10_out_rsci_bcwt_pff,
      layer10_out_rsci_ivld_oreg_pff
);
  input core_wen;
  input layer10_out_rsci_oswt;
  input layer10_out_rsci_ivld_oreg;
  output layer10_out_rsci_biwt;
  output layer10_out_rsci_bdwt;
  input layer10_out_rsci_bcwt;
  output layer10_out_rsci_irdy_core_sct;
  output layer10_out_rsci_biwt_pff;
  input layer10_out_rsci_oswt_pff;
  input layer10_out_rsci_bcwt_pff;
  input layer10_out_rsci_ivld_oreg_pff;


  // Interconnect Declarations
  wire layer10_out_rsci_ogwt;


  // Interconnect Declarations for Component Instantiations 
  assign layer10_out_rsci_bdwt = layer10_out_rsci_oswt & core_wen;
  assign layer10_out_rsci_ogwt = layer10_out_rsci_oswt & (~ layer10_out_rsci_bcwt);
  assign layer10_out_rsci_irdy_core_sct = layer10_out_rsci_ogwt;
  assign layer10_out_rsci_biwt = layer10_out_rsci_ogwt & layer10_out_rsci_ivld_oreg;
  assign layer10_out_rsci_biwt_pff = layer10_out_rsci_oswt_pff & (~ layer10_out_rsci_bcwt_pff)
      & layer10_out_rsci_ivld_oreg_pff;
endmodule

// ------------------------------------------------------------------
//  Design Unit:    relu2_stage_core_core_fsm
//  FSM Module
// ------------------------------------------------------------------


module relu2_stage_core_core_fsm (
  clk, rst, core_wen, fsm_output, ReLUActLoop_C_0_tr0
);
  input clk;
  input rst;
  input core_wen;
  output [1:0] fsm_output;
  reg [1:0] fsm_output;
  input ReLUActLoop_C_0_tr0;


  // FSM State Type Declaration for relu2_stage_core_core_fsm_1
  parameter
    main_C_0 = 1'd0,
    ReLUActLoop_C_0 = 1'd1;

  reg  state_var;
  reg  state_var_NS;


  // Interconnect Declarations for Component Instantiations 
  always @(*)
  begin : relu2_stage_core_core_fsm_1
    case (state_var)
      ReLUActLoop_C_0 : begin
        fsm_output = 2'b10;
        if ( ReLUActLoop_C_0_tr0 ) begin
          state_var_NS = main_C_0;
        end
        else begin
          state_var_NS = ReLUActLoop_C_0;
        end
      end
      // main_C_0
      default : begin
        fsm_output = 2'b01;
        state_var_NS = ReLUActLoop_C_0;
      end
    endcase
  end

  always @(posedge clk) begin
    if ( rst ) begin
      state_var <= main_C_0;
    end
    else if ( core_wen ) begin
      state_var <= state_var_NS;
    end
  end

endmodule

// ------------------------------------------------------------------
//  Design Unit:    relu2_stage_core_staller
// ------------------------------------------------------------------


module relu2_stage_core_staller (
  core_wen, layer11_out_rsci_wen_comp, layer7_out_rsci_wen_comp
);
  output core_wen;
  input layer11_out_rsci_wen_comp;
  input layer7_out_rsci_wen_comp;



  // Interconnect Declarations for Component Instantiations 
  assign core_wen = layer11_out_rsci_wen_comp & layer7_out_rsci_wen_comp;
endmodule

// ------------------------------------------------------------------
//  Design Unit:    relu2_stage_core_layer7_out_rsci_layer7_out_wait_dp
// ------------------------------------------------------------------


module relu2_stage_core_layer7_out_rsci_layer7_out_wait_dp (
  clk, rst, layer7_out_rsci_oswt, layer7_out_rsci_wen_comp, layer7_out_rsci_biwt,
      layer7_out_rsci_bdwt, layer7_out_rsci_bcwt, layer7_out_rsci_biwt_pff, layer7_out_rsci_bcwt_pff
);
  input clk;
  input rst;
  input layer7_out_rsci_oswt;
  output layer7_out_rsci_wen_comp;
  input layer7_out_rsci_biwt;
  input layer7_out_rsci_bdwt;
  output layer7_out_rsci_bcwt;
  input layer7_out_rsci_biwt_pff;
  output layer7_out_rsci_bcwt_pff;


  // Interconnect Declarations
  reg layer7_out_rsci_bcwt_reg;
  wire ReLUActLoop_nor_2_rmff;


  // Interconnect Declarations for Component Instantiations 
  assign ReLUActLoop_nor_2_rmff = ~((~(layer7_out_rsci_bcwt | layer7_out_rsci_biwt))
      | layer7_out_rsci_bdwt);
  assign layer7_out_rsci_wen_comp = (~ layer7_out_rsci_oswt) | layer7_out_rsci_biwt_pff
      | layer7_out_rsci_bcwt_pff;
  assign layer7_out_rsci_bcwt = layer7_out_rsci_bcwt_reg;
  assign layer7_out_rsci_bcwt_pff = ReLUActLoop_nor_2_rmff;
  always @(posedge clk) begin
    if ( rst ) begin
      layer7_out_rsci_bcwt_reg <= 1'b0;
    end
    else begin
      layer7_out_rsci_bcwt_reg <= ReLUActLoop_nor_2_rmff;
    end
  end
endmodule

// ------------------------------------------------------------------
//  Design Unit:    relu2_stage_core_layer7_out_rsci_layer7_out_wait_ctrl
// ------------------------------------------------------------------


module relu2_stage_core_layer7_out_rsci_layer7_out_wait_ctrl (
  core_wen, layer7_out_rsci_oswt, layer7_out_rsci_irdy_oreg, layer7_out_rsci_biwt,
      layer7_out_rsci_bdwt, layer7_out_rsci_bcwt, layer7_out_rsci_ivld_core_sct,
      layer7_out_rsci_biwt_pff, layer7_out_rsci_oswt_pff, layer7_out_rsci_bcwt_pff,
      layer7_out_rsci_irdy_oreg_pff
);
  input core_wen;
  input layer7_out_rsci_oswt;
  input layer7_out_rsci_irdy_oreg;
  output layer7_out_rsci_biwt;
  output layer7_out_rsci_bdwt;
  input layer7_out_rsci_bcwt;
  output layer7_out_rsci_ivld_core_sct;
  output layer7_out_rsci_biwt_pff;
  input layer7_out_rsci_oswt_pff;
  input layer7_out_rsci_bcwt_pff;
  input layer7_out_rsci_irdy_oreg_pff;


  // Interconnect Declarations
  wire layer7_out_rsci_ogwt;


  // Interconnect Declarations for Component Instantiations 
  assign layer7_out_rsci_bdwt = layer7_out_rsci_oswt & core_wen;
  assign layer7_out_rsci_ogwt = layer7_out_rsci_oswt & (~ layer7_out_rsci_bcwt);
  assign layer7_out_rsci_ivld_core_sct = layer7_out_rsci_ogwt;
  assign layer7_out_rsci_biwt = layer7_out_rsci_ogwt & layer7_out_rsci_irdy_oreg;
  assign layer7_out_rsci_biwt_pff = layer7_out_rsci_oswt_pff & (~ layer7_out_rsci_bcwt_pff)
      & layer7_out_rsci_irdy_oreg_pff;
endmodule

// ------------------------------------------------------------------
//  Design Unit:    relu2_stage_core_wait_dp
// ------------------------------------------------------------------


module relu2_stage_core_wait_dp (
  clk, rst, layer11_out_rsci_ivld, layer11_out_rsci_ivld_oreg, layer7_out_rsci_irdy,
      layer7_out_rsci_irdy_oreg
);
  input clk;
  input rst;
  input layer11_out_rsci_ivld;
  output layer11_out_rsci_ivld_oreg;
  input layer7_out_rsci_irdy;
  output layer7_out_rsci_irdy_oreg;


  // Interconnect Declarations
  reg layer11_out_rsci_ivld_oreg_rneg;
  reg layer7_out_rsci_irdy_oreg_rneg;


  // Interconnect Declarations for Component Instantiations 
  assign layer11_out_rsci_ivld_oreg = ~ layer11_out_rsci_ivld_oreg_rneg;
  assign layer7_out_rsci_irdy_oreg = ~ layer7_out_rsci_irdy_oreg_rneg;
  always @(posedge clk) begin
    if ( rst ) begin
      layer11_out_rsci_ivld_oreg_rneg <= 1'b0;
      layer7_out_rsci_irdy_oreg_rneg <= 1'b0;
    end
    else begin
      layer11_out_rsci_ivld_oreg_rneg <= ~ layer11_out_rsci_ivld;
      layer7_out_rsci_irdy_oreg_rneg <= ~ layer7_out_rsci_irdy;
    end
  end
endmodule

// ------------------------------------------------------------------
//  Design Unit:    relu2_stage_core_layer11_out_rsci_layer11_out_wait_dp
// ------------------------------------------------------------------


module relu2_stage_core_layer11_out_rsci_layer11_out_wait_dp (
  clk, rst, layer11_out_rsci_oswt, layer11_out_rsci_wen_comp, layer11_out_rsci_idat_mxwt,
      layer11_out_rsci_biwt, layer11_out_rsci_bdwt, layer11_out_rsci_bcwt, layer11_out_rsci_idat,
      layer11_out_rsci_biwt_pff, layer11_out_rsci_bcwt_pff
);
  input clk;
  input rst;
  input layer11_out_rsci_oswt;
  output layer11_out_rsci_wen_comp;
  output [383:0] layer11_out_rsci_idat_mxwt;
  input layer11_out_rsci_biwt;
  input layer11_out_rsci_bdwt;
  output layer11_out_rsci_bcwt;
  input [383:0] layer11_out_rsci_idat;
  input layer11_out_rsci_biwt_pff;
  output layer11_out_rsci_bcwt_pff;


  // Interconnect Declarations
  reg [383:0] layer11_out_rsci_idat_bfwt;
  reg layer11_out_rsci_bcwt_reg;
  wire ReLUActLoop_nor_rmff;


  // Interconnect Declarations for Component Instantiations 
  assign ReLUActLoop_nor_rmff = ~((~(layer11_out_rsci_bcwt | layer11_out_rsci_biwt))
      | layer11_out_rsci_bdwt);
  assign layer11_out_rsci_idat_mxwt = MUX_v_384_2_2(layer11_out_rsci_idat, layer11_out_rsci_idat_bfwt,
      layer11_out_rsci_bcwt);
  assign layer11_out_rsci_wen_comp = (~ layer11_out_rsci_oswt) | layer11_out_rsci_biwt_pff
      | layer11_out_rsci_bcwt_pff;
  assign layer11_out_rsci_bcwt = layer11_out_rsci_bcwt_reg;
  assign layer11_out_rsci_bcwt_pff = ReLUActLoop_nor_rmff;
  always @(posedge clk) begin
    if ( rst ) begin
      layer11_out_rsci_bcwt_reg <= 1'b0;
    end
    else begin
      layer11_out_rsci_bcwt_reg <= ReLUActLoop_nor_rmff;
    end
  end
  always @(posedge clk) begin
    if ( layer11_out_rsci_biwt ) begin
      layer11_out_rsci_idat_bfwt <= layer11_out_rsci_idat;
    end
  end

  function automatic [383:0] MUX_v_384_2_2;
    input [383:0] input_0;
    input [383:0] input_1;
    input  sel;
    reg [383:0] result;
  begin
    case (sel)
      1'b0 : begin
        result = input_0;
      end
      default : begin
        result = input_1;
      end
    endcase
    MUX_v_384_2_2 = result;
  end
  endfunction

endmodule

// ------------------------------------------------------------------
//  Design Unit:    relu2_stage_core_layer11_out_rsci_layer11_out_wait_ctrl
// ------------------------------------------------------------------


module relu2_stage_core_layer11_out_rsci_layer11_out_wait_ctrl (
  core_wen, layer11_out_rsci_oswt, layer11_out_rsci_ivld_oreg, layer11_out_rsci_biwt,
      layer11_out_rsci_bdwt, layer11_out_rsci_bcwt, layer11_out_rsci_irdy_core_sct,
      layer11_out_rsci_biwt_pff, layer11_out_rsci_oswt_pff, layer11_out_rsci_bcwt_pff,
      layer11_out_rsci_ivld_oreg_pff
);
  input core_wen;
  input layer11_out_rsci_oswt;
  input layer11_out_rsci_ivld_oreg;
  output layer11_out_rsci_biwt;
  output layer11_out_rsci_bdwt;
  input layer11_out_rsci_bcwt;
  output layer11_out_rsci_irdy_core_sct;
  output layer11_out_rsci_biwt_pff;
  input layer11_out_rsci_oswt_pff;
  input layer11_out_rsci_bcwt_pff;
  input layer11_out_rsci_ivld_oreg_pff;


  // Interconnect Declarations
  wire layer11_out_rsci_ogwt;


  // Interconnect Declarations for Component Instantiations 
  assign layer11_out_rsci_bdwt = layer11_out_rsci_oswt & core_wen;
  assign layer11_out_rsci_ogwt = layer11_out_rsci_oswt & (~ layer11_out_rsci_bcwt);
  assign layer11_out_rsci_irdy_core_sct = layer11_out_rsci_ogwt;
  assign layer11_out_rsci_biwt = layer11_out_rsci_ogwt & layer11_out_rsci_ivld_oreg;
  assign layer11_out_rsci_biwt_pff = layer11_out_rsci_oswt_pff & (~ layer11_out_rsci_bcwt_pff)
      & layer11_out_rsci_ivld_oreg_pff;
endmodule

// ------------------------------------------------------------------
//  Design Unit:    gemm_fc3_stage_core_core_fsm
//  FSM Module
// ------------------------------------------------------------------


module gemm_fc3_stage_core_core_fsm (
  clk, rst, core_wen, fsm_output, RUN_C_0_tr0
);
  input clk;
  input rst;
  input core_wen;
  output [1:0] fsm_output;
  reg [1:0] fsm_output;
  input RUN_C_0_tr0;


  // FSM State Type Declaration for gemm_fc3_stage_core_core_fsm_1
  parameter
    main_C_0 = 1'd0,
    RUN_C_0 = 1'd1;

  reg  state_var;
  reg  state_var_NS;


  // Interconnect Declarations for Component Instantiations 
  always @(*)
  begin : gemm_fc3_stage_core_core_fsm_1
    case (state_var)
      RUN_C_0 : begin
        fsm_output = 2'b10;
        if ( RUN_C_0_tr0 ) begin
          state_var_NS = main_C_0;
        end
        else begin
          state_var_NS = RUN_C_0;
        end
      end
      // main_C_0
      default : begin
        fsm_output = 2'b01;
        state_var_NS = RUN_C_0;
      end
    endcase
  end

  always @(posedge clk) begin
    if ( rst ) begin
      state_var <= main_C_0;
    end
    else if ( core_wen ) begin
      state_var <= state_var_NS;
    end
  end

endmodule

// ------------------------------------------------------------------
//  Design Unit:    gemm_fc3_stage_core_staller
// ------------------------------------------------------------------


module gemm_fc3_stage_core_staller (
  clk, rst, core_wen, core_wten, layer7_out_rsci_wen_comp, layer12_out_rsci_wen_comp
);
  input clk;
  input rst;
  output core_wen;
  output core_wten;
  input layer7_out_rsci_wen_comp;
  input layer12_out_rsci_wen_comp;


  // Interconnect Declarations
  reg core_wten_reg;


  // Interconnect Declarations for Component Instantiations 
  assign core_wen = layer7_out_rsci_wen_comp & layer12_out_rsci_wen_comp;
  assign core_wten = core_wten_reg;
  always @(posedge clk) begin
    if ( rst ) begin
      core_wten_reg <= 1'b0;
    end
    else begin
      core_wten_reg <= ~ core_wen;
    end
  end
endmodule

// ------------------------------------------------------------------
//  Design Unit:    gemm_fc3_stage_core_gemm_rsci_gemm_rsc_wait_dp
// ------------------------------------------------------------------


module gemm_fc3_stage_core_gemm_rsci_gemm_rsc_wait_dp (
  clk, rst, gemm_rsci_c_row_mxwt, gemm_rsci_out_valid_mxwt, gemm_rsci_biwt, gemm_rsci_bdwt,
      gemm_rsci_c_row, gemm_rsci_out_valid
);
  input clk;
  input rst;
  output [79:0] gemm_rsci_c_row_mxwt;
  output gemm_rsci_out_valid_mxwt;
  input gemm_rsci_biwt;
  input gemm_rsci_bdwt;
  input [79:0] gemm_rsci_c_row;
  input gemm_rsci_out_valid;


  // Interconnect Declarations
  reg gemm_rsci_bcwt;
  reg [79:0] gemm_rsci_c_row_bfwt;
  reg gemm_rsci_out_valid_bfwt;


  // Interconnect Declarations for Component Instantiations 
  assign gemm_rsci_c_row_mxwt = MUX_v_80_2_2(gemm_rsci_c_row, gemm_rsci_c_row_bfwt,
      gemm_rsci_bcwt);
  assign gemm_rsci_out_valid_mxwt = MUX_s_1_2_2(gemm_rsci_out_valid, gemm_rsci_out_valid_bfwt,
      gemm_rsci_bcwt);
  always @(posedge clk) begin
    if ( rst ) begin
      gemm_rsci_bcwt <= 1'b0;
    end
    else begin
      gemm_rsci_bcwt <= ~((~(gemm_rsci_bcwt | gemm_rsci_biwt)) | gemm_rsci_bdwt);
    end
  end
  always @(posedge clk) begin
    if ( gemm_rsci_biwt ) begin
      gemm_rsci_c_row_bfwt <= gemm_rsci_c_row;
      gemm_rsci_out_valid_bfwt <= gemm_rsci_out_valid;
    end
  end

  function automatic  MUX_s_1_2_2;
    input  input_0;
    input  input_1;
    input  sel;
    reg  result;
  begin
    case (sel)
      1'b0 : begin
        result = input_0;
      end
      default : begin
        result = input_1;
      end
    endcase
    MUX_s_1_2_2 = result;
  end
  endfunction


  function automatic [79:0] MUX_v_80_2_2;
    input [79:0] input_0;
    input [79:0] input_1;
    input  sel;
    reg [79:0] result;
  begin
    case (sel)
      1'b0 : begin
        result = input_0;
      end
      default : begin
        result = input_1;
      end
    endcase
    MUX_v_80_2_2 = result;
  end
  endfunction

endmodule

// ------------------------------------------------------------------
//  Design Unit:    gemm_fc3_stage_core_gemm_rsci_gemm_rsc_wait_ctrl
// ------------------------------------------------------------------


module gemm_fc3_stage_core_gemm_rsci_gemm_rsc_wait_ctrl (
  core_wen, core_wten, gemm_rsci_oswt, gemm_rsci_biwt, gemm_rsci_bdwt, gemm_rsci_biwt_pff,
      gemm_rsci_oswt_pff
);
  input core_wen;
  input core_wten;
  input gemm_rsci_oswt;
  output gemm_rsci_biwt;
  output gemm_rsci_bdwt;
  output gemm_rsci_biwt_pff;
  input gemm_rsci_oswt_pff;



  // Interconnect Declarations for Component Instantiations 
  assign gemm_rsci_bdwt = gemm_rsci_oswt & core_wen;
  assign gemm_rsci_biwt = (~ core_wten) & gemm_rsci_oswt;
  assign gemm_rsci_biwt_pff = core_wen & gemm_rsci_oswt_pff;
endmodule

// ------------------------------------------------------------------
//  Design Unit:    gemm_fc3_stage_core_layer12_out_rsci_layer12_out_wait_dp
// ------------------------------------------------------------------


module gemm_fc3_stage_core_layer12_out_rsci_layer12_out_wait_dp (
  clk, rst, layer12_out_rsci_oswt, layer12_out_rsci_wen_comp, layer12_out_rsci_biwt,
      layer12_out_rsci_bdwt, layer12_out_rsci_bcwt
);
  input clk;
  input rst;
  input layer12_out_rsci_oswt;
  output layer12_out_rsci_wen_comp;
  input layer12_out_rsci_biwt;
  input layer12_out_rsci_bdwt;
  output layer12_out_rsci_bcwt;
  reg layer12_out_rsci_bcwt;



  // Interconnect Declarations for Component Instantiations 
  assign layer12_out_rsci_wen_comp = (~ layer12_out_rsci_oswt) | layer12_out_rsci_biwt
      | layer12_out_rsci_bcwt;
  always @(posedge clk) begin
    if ( rst ) begin
      layer12_out_rsci_bcwt <= 1'b0;
    end
    else begin
      layer12_out_rsci_bcwt <= ~((~(layer12_out_rsci_bcwt | layer12_out_rsci_biwt))
          | layer12_out_rsci_bdwt);
    end
  end
endmodule

// ------------------------------------------------------------------
//  Design Unit:    gemm_fc3_stage_core_layer12_out_rsci_layer12_out_wait_ctrl
// ------------------------------------------------------------------


module gemm_fc3_stage_core_layer12_out_rsci_layer12_out_wait_ctrl (
  core_wen, layer12_out_rsci_oswt, layer12_out_rsci_biwt, layer12_out_rsci_bdwt,
      layer12_out_rsci_bcwt, layer12_out_rsci_irdy, layer12_out_rsci_ivld_core_sct
);
  input core_wen;
  input layer12_out_rsci_oswt;
  output layer12_out_rsci_biwt;
  output layer12_out_rsci_bdwt;
  input layer12_out_rsci_bcwt;
  input layer12_out_rsci_irdy;
  output layer12_out_rsci_ivld_core_sct;


  // Interconnect Declarations
  wire layer12_out_rsci_ogwt;


  // Interconnect Declarations for Component Instantiations 
  assign layer12_out_rsci_bdwt = layer12_out_rsci_oswt & core_wen;
  assign layer12_out_rsci_biwt = layer12_out_rsci_ogwt & layer12_out_rsci_irdy;
  assign layer12_out_rsci_ogwt = layer12_out_rsci_oswt & (~ layer12_out_rsci_bcwt);
  assign layer12_out_rsci_ivld_core_sct = layer12_out_rsci_ogwt;
endmodule

// ------------------------------------------------------------------
//  Design Unit:    gemm_fc3_stage_core_wait_dp
// ------------------------------------------------------------------


module gemm_fc3_stage_core_wait_dp (
  clk, rst, layer7_out_rsci_ivld, layer7_out_rsci_ivld_oreg
);
  input clk;
  input rst;
  input layer7_out_rsci_ivld;
  output layer7_out_rsci_ivld_oreg;


  // Interconnect Declarations
  reg layer7_out_rsci_ivld_oreg_rneg;


  // Interconnect Declarations for Component Instantiations 
  assign layer7_out_rsci_ivld_oreg = ~ layer7_out_rsci_ivld_oreg_rneg;
  always @(posedge clk) begin
    if ( rst ) begin
      layer7_out_rsci_ivld_oreg_rneg <= 1'b0;
    end
    else begin
      layer7_out_rsci_ivld_oreg_rneg <= ~ layer7_out_rsci_ivld;
    end
  end
endmodule

// ------------------------------------------------------------------
//  Design Unit:    gemm_fc3_stage_core_layer7_out_rsci_layer7_out_wait_dp
// ------------------------------------------------------------------


module gemm_fc3_stage_core_layer7_out_rsci_layer7_out_wait_dp (
  clk, rst, layer7_out_rsci_oswt, layer7_out_rsci_wen_comp, layer7_out_rsci_idat_mxwt,
      layer7_out_rsci_biwt, layer7_out_rsci_bdwt, layer7_out_rsci_bcwt, layer7_out_rsci_idat
);
  input clk;
  input rst;
  input layer7_out_rsci_oswt;
  output layer7_out_rsci_wen_comp;
  output [383:0] layer7_out_rsci_idat_mxwt;
  input layer7_out_rsci_biwt;
  input layer7_out_rsci_bdwt;
  output layer7_out_rsci_bcwt;
  reg layer7_out_rsci_bcwt;
  input [383:0] layer7_out_rsci_idat;


  // Interconnect Declarations
  reg [383:0] layer7_out_rsci_idat_bfwt;


  // Interconnect Declarations for Component Instantiations 
  assign layer7_out_rsci_wen_comp = (~ layer7_out_rsci_oswt) | layer7_out_rsci_biwt
      | layer7_out_rsci_bcwt;
  assign layer7_out_rsci_idat_mxwt = MUX_v_384_2_2(layer7_out_rsci_idat, layer7_out_rsci_idat_bfwt,
      layer7_out_rsci_bcwt);
  always @(posedge clk) begin
    if ( rst ) begin
      layer7_out_rsci_bcwt <= 1'b0;
    end
    else begin
      layer7_out_rsci_bcwt <= ~((~(layer7_out_rsci_bcwt | layer7_out_rsci_biwt))
          | layer7_out_rsci_bdwt);
    end
  end
  always @(posedge clk) begin
    if ( layer7_out_rsci_biwt ) begin
      layer7_out_rsci_idat_bfwt <= layer7_out_rsci_idat;
    end
  end

  function automatic [383:0] MUX_v_384_2_2;
    input [383:0] input_0;
    input [383:0] input_1;
    input  sel;
    reg [383:0] result;
  begin
    case (sel)
      1'b0 : begin
        result = input_0;
      end
      default : begin
        result = input_1;
      end
    endcase
    MUX_v_384_2_2 = result;
  end
  endfunction

endmodule

// ------------------------------------------------------------------
//  Design Unit:    gemm_fc3_stage_core_layer7_out_rsci_layer7_out_wait_ctrl
// ------------------------------------------------------------------


module gemm_fc3_stage_core_layer7_out_rsci_layer7_out_wait_ctrl (
  core_wen, layer7_out_rsci_oswt, layer7_out_rsci_ivld_oreg, layer7_out_rsci_biwt,
      layer7_out_rsci_bdwt, layer7_out_rsci_bcwt, layer7_out_rsci_irdy_core_sct
);
  input core_wen;
  input layer7_out_rsci_oswt;
  input layer7_out_rsci_ivld_oreg;
  output layer7_out_rsci_biwt;
  output layer7_out_rsci_bdwt;
  input layer7_out_rsci_bcwt;
  output layer7_out_rsci_irdy_core_sct;


  // Interconnect Declarations
  wire layer7_out_rsci_ogwt;


  // Interconnect Declarations for Component Instantiations 
  assign layer7_out_rsci_bdwt = layer7_out_rsci_oswt & core_wen;
  assign layer7_out_rsci_biwt = layer7_out_rsci_ogwt & layer7_out_rsci_ivld_oreg;
  assign layer7_out_rsci_ogwt = layer7_out_rsci_oswt & (~ layer7_out_rsci_bcwt);
  assign layer7_out_rsci_irdy_core_sct = layer7_out_rsci_ogwt;
endmodule

// ------------------------------------------------------------------
//  Design Unit:    gemm_fc1_stage_core_gemm_rsci
// ------------------------------------------------------------------


module gemm_fc1_stage_core_gemm_rsci (
  clk, rst, core_wen, core_wten, gemm_rsci_oswt, gemm_rsci_a_row_core, gemm_rsci_in_valid_core,
      gemm_rsci_c_row_mxwt, gemm_rsci_out_valid_mxwt, gemm_rsci_oswt_pff
);
  input clk;
  input rst;
  input core_wen;
  input core_wten;
  input gemm_rsci_oswt;
  input [767:0] gemm_rsci_a_row_core;
  input gemm_rsci_in_valid_core;
  output [1279:0] gemm_rsci_c_row_mxwt;
  output gemm_rsci_out_valid_mxwt;
  input gemm_rsci_oswt_pff;


  // Interconnect Declarations
  wire gemm_rsci_biwt;
  wire gemm_rsci_bdwt;
  wire [1279:0] gemm_rsci_c_row;
  wire gemm_rsci_out_valid;
  wire gemm_rsci_out_last;
  wire gemm_rsci_biwt_iff;


  // Interconnect Declarations for Component Instantiations 
  gemm_128x64_96_160 #(.M(32'sd1),
  .MODE(32'sd1),
  .WSET(32'sd0)) gemm_rsci (
      .a_row(gemm_rsci_a_row_core),
      .in_valid(gemm_rsci_in_valid_core),
      .c_row(gemm_rsci_c_row),
      .out_valid(gemm_rsci_out_valid),
      .out_last(gemm_rsci_out_last),
      .clk(clk),
      .rst(rst),
      .en(gemm_rsci_biwt_iff)
    );
  gemm_fc1_stage_core_gemm_rsci_gemm_rsc_wait_ctrl gemm_fc1_stage_core_gemm_rsci_gemm_rsc_wait_ctrl_inst
      (
      .core_wen(core_wen),
      .core_wten(core_wten),
      .gemm_rsci_oswt(gemm_rsci_oswt),
      .gemm_rsci_biwt(gemm_rsci_biwt),
      .gemm_rsci_bdwt(gemm_rsci_bdwt),
      .gemm_rsci_biwt_pff(gemm_rsci_biwt_iff),
      .gemm_rsci_oswt_pff(gemm_rsci_oswt_pff)
    );
  gemm_fc1_stage_core_gemm_rsci_gemm_rsc_wait_dp gemm_fc1_stage_core_gemm_rsci_gemm_rsc_wait_dp_inst
      (
      .clk(clk),
      .rst(rst),
      .gemm_rsci_c_row_mxwt(gemm_rsci_c_row_mxwt),
      .gemm_rsci_out_valid_mxwt(gemm_rsci_out_valid_mxwt),
      .gemm_rsci_biwt(gemm_rsci_biwt),
      .gemm_rsci_bdwt(gemm_rsci_bdwt),
      .gemm_rsci_c_row(gemm_rsci_c_row),
      .gemm_rsci_out_valid(gemm_rsci_out_valid)
    );
endmodule

// ------------------------------------------------------------------
//  Design Unit:    gemm_fc1_stage_core_layer10_out_rsci
// ------------------------------------------------------------------


module gemm_fc1_stage_core_layer10_out_rsci (
  clk, rst, layer10_out_rsc_dat, layer10_out_rsc_vld, layer10_out_rsc_rdy, core_wen,
      layer10_out_rsci_oswt, layer10_out_rsci_wen_comp, layer10_out_rsci_irdy, layer10_out_rsci_irdy_oreg,
      layer10_out_rsci_idat
);
  input clk;
  input rst;
  output [1279:0] layer10_out_rsc_dat;
  output layer10_out_rsc_vld;
  input layer10_out_rsc_rdy;
  input core_wen;
  input layer10_out_rsci_oswt;
  output layer10_out_rsci_wen_comp;
  output layer10_out_rsci_irdy;
  input layer10_out_rsci_irdy_oreg;
  input [1279:0] layer10_out_rsci_idat;


  // Interconnect Declarations
  wire layer10_out_rsci_biwt;
  wire layer10_out_rsci_bdwt;
  wire layer10_out_rsci_bcwt;
  wire layer10_out_rsci_ivld_core_sct;
  wire layer10_out_rsc_is_idle;


  // Interconnect Declarations for Component Instantiations 
  ccs_out_buf_wait_v5 #(.rscid(32'sd9),
  .width(32'sd1280),
  .ph_clk(32'sd1),
  .ph_en(32'sd0),
  .ph_arst(32'sd0),
  .ph_srst(32'sd1),
  .rst_val(32'sd0)) layer10_out_rsci (
      .clk(clk),
      .en(1'b0),
      .arst(1'b1),
      .srst(rst),
      .irdy(layer10_out_rsci_irdy),
      .ivld(layer10_out_rsci_ivld_core_sct),
      .idat(layer10_out_rsci_idat),
      .rdy(layer10_out_rsc_rdy),
      .vld(layer10_out_rsc_vld),
      .dat(layer10_out_rsc_dat),
      .is_idle(layer10_out_rsc_is_idle)
    );
  gemm_fc1_stage_core_layer10_out_rsci_layer10_out_wait_ctrl gemm_fc1_stage_core_layer10_out_rsci_layer10_out_wait_ctrl_inst
      (
      .core_wen(core_wen),
      .layer10_out_rsci_oswt(layer10_out_rsci_oswt),
      .layer10_out_rsci_irdy_oreg(layer10_out_rsci_irdy_oreg),
      .layer10_out_rsci_biwt(layer10_out_rsci_biwt),
      .layer10_out_rsci_bdwt(layer10_out_rsci_bdwt),
      .layer10_out_rsci_bcwt(layer10_out_rsci_bcwt),
      .layer10_out_rsci_ivld_core_sct(layer10_out_rsci_ivld_core_sct)
    );
  gemm_fc1_stage_core_layer10_out_rsci_layer10_out_wait_dp gemm_fc1_stage_core_layer10_out_rsci_layer10_out_wait_dp_inst
      (
      .clk(clk),
      .rst(rst),
      .layer10_out_rsci_oswt(layer10_out_rsci_oswt),
      .layer10_out_rsci_wen_comp(layer10_out_rsci_wen_comp),
      .layer10_out_rsci_biwt(layer10_out_rsci_biwt),
      .layer10_out_rsci_bdwt(layer10_out_rsci_bdwt),
      .layer10_out_rsci_bcwt(layer10_out_rsci_bcwt)
    );
endmodule

// ------------------------------------------------------------------
//  Design Unit:    gemm_fc1_stage_core_x_rsci
// ------------------------------------------------------------------


module gemm_fc1_stage_core_x_rsci (
  clk, rst, x_rsc_dat, x_rsc_vld, x_rsc_rdy, core_wen, x_rsci_oswt, x_rsci_wen_comp,
      x_rsci_idat_mxwt
);
  input clk;
  input rst;
  input [767:0] x_rsc_dat;
  input x_rsc_vld;
  output x_rsc_rdy;
  input core_wen;
  input x_rsci_oswt;
  output x_rsci_wen_comp;
  output [767:0] x_rsci_idat_mxwt;


  // Interconnect Declarations
  wire x_rsci_biwt;
  wire x_rsci_bdwt;
  wire x_rsci_bcwt;
  wire x_rsci_irdy_core_sct;
  wire x_rsci_ivld;
  wire [767:0] x_rsci_idat;


  // Interconnect Declarations for Component Instantiations 
  ccs_in_wait_v1 #(.rscid(32'sd8),
  .width(32'sd768)) x_rsci (
      .rdy(x_rsc_rdy),
      .vld(x_rsc_vld),
      .dat(x_rsc_dat),
      .irdy(x_rsci_irdy_core_sct),
      .ivld(x_rsci_ivld),
      .idat(x_rsci_idat)
    );
  gemm_fc1_stage_core_x_rsci_x_wait_ctrl gemm_fc1_stage_core_x_rsci_x_wait_ctrl_inst
      (
      .core_wen(core_wen),
      .x_rsci_oswt(x_rsci_oswt),
      .x_rsci_biwt(x_rsci_biwt),
      .x_rsci_bdwt(x_rsci_bdwt),
      .x_rsci_bcwt(x_rsci_bcwt),
      .x_rsci_irdy_core_sct(x_rsci_irdy_core_sct),
      .x_rsci_ivld(x_rsci_ivld)
    );
  gemm_fc1_stage_core_x_rsci_x_wait_dp gemm_fc1_stage_core_x_rsci_x_wait_dp_inst
      (
      .clk(clk),
      .rst(rst),
      .x_rsci_oswt(x_rsci_oswt),
      .x_rsci_wen_comp(x_rsci_wen_comp),
      .x_rsci_idat_mxwt(x_rsci_idat_mxwt),
      .x_rsci_biwt(x_rsci_biwt),
      .x_rsci_bdwt(x_rsci_bdwt),
      .x_rsci_bcwt(x_rsci_bcwt),
      .x_rsci_idat(x_rsci_idat)
    );
endmodule

// ------------------------------------------------------------------
//  Design Unit:    gemm_fc2_stage_core_gemm_rsci
// ------------------------------------------------------------------


module gemm_fc2_stage_core_gemm_rsci (
  clk, rst, core_wen, core_wten, gemm_rsci_oswt, gemm_rsci_a_row_core, gemm_rsci_in_valid_core,
      gemm_rsci_c_row_mxwt, gemm_rsci_out_valid_mxwt, gemm_rsci_oswt_pff
);
  input clk;
  input rst;
  input core_wen;
  input core_wten;
  input gemm_rsci_oswt;
  input [1279:0] gemm_rsci_a_row_core;
  input gemm_rsci_in_valid_core;
  output [383:0] gemm_rsci_c_row_mxwt;
  output gemm_rsci_out_valid_mxwt;
  input gemm_rsci_oswt_pff;


  // Interconnect Declarations
  wire gemm_rsci_biwt;
  wire gemm_rsci_bdwt;
  wire [383:0] gemm_rsci_c_row;
  wire gemm_rsci_out_valid;
  wire gemm_rsci_out_last;
  wire gemm_rsci_biwt_iff;


  // Interconnect Declarations for Component Instantiations 
  gemm_128x64_160_48 #(.M(32'sd1),
  .MODE(32'sd0),
  .WSET(32'sd1)) gemm_rsci (
      .a_row(gemm_rsci_a_row_core),
      .in_valid(gemm_rsci_in_valid_core),
      .c_row(gemm_rsci_c_row),
      .out_valid(gemm_rsci_out_valid),
      .out_last(gemm_rsci_out_last),
      .clk(clk),
      .rst(rst),
      .en(gemm_rsci_biwt_iff)
    );
  gemm_fc2_stage_core_gemm_rsci_gemm_rsc_wait_ctrl gemm_fc2_stage_core_gemm_rsci_gemm_rsc_wait_ctrl_inst
      (
      .core_wen(core_wen),
      .core_wten(core_wten),
      .gemm_rsci_oswt(gemm_rsci_oswt),
      .gemm_rsci_biwt(gemm_rsci_biwt),
      .gemm_rsci_bdwt(gemm_rsci_bdwt),
      .gemm_rsci_biwt_pff(gemm_rsci_biwt_iff),
      .gemm_rsci_oswt_pff(gemm_rsci_oswt_pff)
    );
  gemm_fc2_stage_core_gemm_rsci_gemm_rsc_wait_dp gemm_fc2_stage_core_gemm_rsci_gemm_rsc_wait_dp_inst
      (
      .clk(clk),
      .rst(rst),
      .gemm_rsci_c_row_mxwt(gemm_rsci_c_row_mxwt),
      .gemm_rsci_out_valid_mxwt(gemm_rsci_out_valid_mxwt),
      .gemm_rsci_biwt(gemm_rsci_biwt),
      .gemm_rsci_bdwt(gemm_rsci_bdwt),
      .gemm_rsci_c_row(gemm_rsci_c_row),
      .gemm_rsci_out_valid(gemm_rsci_out_valid)
    );
endmodule

// ------------------------------------------------------------------
//  Design Unit:    gemm_fc2_stage_core_layer11_out_rsci
// ------------------------------------------------------------------


module gemm_fc2_stage_core_layer11_out_rsci (
  clk, rst, layer11_out_rsc_dat, layer11_out_rsc_vld, layer11_out_rsc_rdy, core_wen,
      layer11_out_rsci_oswt, layer11_out_rsci_wen_comp, layer11_out_rsci_irdy, layer11_out_rsci_irdy_oreg,
      layer11_out_rsci_idat, layer11_out_rsci_wen_comp_pff, layer11_out_rsci_oswt_pff,
      layer11_out_rsci_irdy_oreg_pff
);
  input clk;
  input rst;
  output [383:0] layer11_out_rsc_dat;
  output layer11_out_rsc_vld;
  input layer11_out_rsc_rdy;
  input core_wen;
  input layer11_out_rsci_oswt;
  output layer11_out_rsci_wen_comp;
  output layer11_out_rsci_irdy;
  input layer11_out_rsci_irdy_oreg;
  input [383:0] layer11_out_rsci_idat;
  output layer11_out_rsci_wen_comp_pff;
  input layer11_out_rsci_oswt_pff;
  input layer11_out_rsci_irdy_oreg_pff;


  // Interconnect Declarations
  wire layer11_out_rsci_biwt;
  wire layer11_out_rsci_bdwt;
  wire layer11_out_rsci_bcwt;
  wire layer11_out_rsci_ivld_core_sct;
  wire layer11_out_rsc_is_idle;
  wire layer11_out_rsci_wen_comp_reg;
  wire layer11_out_rsci_wen_comp_iff;
  wire layer11_out_rsci_biwt_iff;
  wire layer11_out_rsci_bcwt_iff;


  // Interconnect Declarations for Component Instantiations 
  ccs_out_buf_wait_v5 #(.rscid(32'sd18),
  .width(32'sd384),
  .ph_clk(32'sd1),
  .ph_en(32'sd0),
  .ph_arst(32'sd0),
  .ph_srst(32'sd1),
  .rst_val(32'sd0)) layer11_out_rsci (
      .clk(clk),
      .en(1'b0),
      .arst(1'b1),
      .srst(rst),
      .irdy(layer11_out_rsci_irdy),
      .ivld(layer11_out_rsci_ivld_core_sct),
      .idat(layer11_out_rsci_idat),
      .rdy(layer11_out_rsc_rdy),
      .vld(layer11_out_rsc_vld),
      .dat(layer11_out_rsc_dat),
      .is_idle(layer11_out_rsc_is_idle)
    );
  gemm_fc2_stage_core_layer11_out_rsci_layer11_out_wait_ctrl gemm_fc2_stage_core_layer11_out_rsci_layer11_out_wait_ctrl_inst
      (
      .core_wen(core_wen),
      .layer11_out_rsci_oswt(layer11_out_rsci_oswt),
      .layer11_out_rsci_irdy_oreg(layer11_out_rsci_irdy_oreg),
      .layer11_out_rsci_biwt(layer11_out_rsci_biwt),
      .layer11_out_rsci_bdwt(layer11_out_rsci_bdwt),
      .layer11_out_rsci_bcwt(layer11_out_rsci_bcwt),
      .layer11_out_rsci_ivld_core_sct(layer11_out_rsci_ivld_core_sct),
      .layer11_out_rsci_biwt_pff(layer11_out_rsci_biwt_iff),
      .layer11_out_rsci_oswt_pff(layer11_out_rsci_oswt_pff),
      .layer11_out_rsci_bcwt_pff(layer11_out_rsci_bcwt_iff),
      .layer11_out_rsci_irdy_oreg_pff(layer11_out_rsci_irdy_oreg_pff)
    );
  gemm_fc2_stage_core_layer11_out_rsci_layer11_out_wait_dp gemm_fc2_stage_core_layer11_out_rsci_layer11_out_wait_dp_inst
      (
      .clk(clk),
      .rst(rst),
      .layer11_out_rsci_oswt(layer11_out_rsci_oswt),
      .layer11_out_rsci_wen_comp(layer11_out_rsci_wen_comp_reg),
      .layer11_out_rsci_biwt(layer11_out_rsci_biwt),
      .layer11_out_rsci_bdwt(layer11_out_rsci_bdwt),
      .layer11_out_rsci_bcwt(layer11_out_rsci_bcwt),
      .layer11_out_rsci_wen_comp_pff(layer11_out_rsci_wen_comp_iff),
      .layer11_out_rsci_oswt_pff(layer11_out_rsci_oswt_pff),
      .layer11_out_rsci_biwt_pff(layer11_out_rsci_biwt_iff),
      .layer11_out_rsci_bcwt_pff(layer11_out_rsci_bcwt_iff)
    );
  assign layer11_out_rsci_wen_comp = layer11_out_rsci_wen_comp_reg;
  assign layer11_out_rsci_wen_comp_pff = layer11_out_rsci_wen_comp_iff;
endmodule

// ------------------------------------------------------------------
//  Design Unit:    gemm_fc2_stage_core_layer10_out_rsci
// ------------------------------------------------------------------


module gemm_fc2_stage_core_layer10_out_rsci (
  clk, rst, layer10_out_rsc_dat, layer10_out_rsc_vld, layer10_out_rsc_rdy, core_wen,
      layer10_out_rsci_oswt, layer10_out_rsci_wen_comp, layer10_out_rsci_ivld, layer10_out_rsci_ivld_oreg,
      layer10_out_rsci_idat_mxwt, layer10_out_rsci_wen_comp_pff, layer10_out_rsci_oswt_pff,
      layer10_out_rsci_ivld_oreg_pff
);
  input clk;
  input rst;
  input [1279:0] layer10_out_rsc_dat;
  input layer10_out_rsc_vld;
  output layer10_out_rsc_rdy;
  input core_wen;
  input layer10_out_rsci_oswt;
  output layer10_out_rsci_wen_comp;
  output layer10_out_rsci_ivld;
  input layer10_out_rsci_ivld_oreg;
  output [1279:0] layer10_out_rsci_idat_mxwt;
  output layer10_out_rsci_wen_comp_pff;
  input layer10_out_rsci_oswt_pff;
  input layer10_out_rsci_ivld_oreg_pff;


  // Interconnect Declarations
  wire layer10_out_rsci_biwt;
  wire layer10_out_rsci_bdwt;
  wire layer10_out_rsci_bcwt;
  wire layer10_out_rsci_irdy_core_sct;
  wire [1279:0] layer10_out_rsci_idat;
  wire layer10_out_rsc_is_idle;
  wire layer10_out_rsci_wen_comp_reg;
  wire layer10_out_rsci_wen_comp_iff;
  wire layer10_out_rsci_biwt_iff;
  wire layer10_out_rsci_bcwt_iff;


  // Interconnect Declarations for Component Instantiations 
  ccs_ctrl_in_buf_wait_v4 #(.rscid(32'sd17),
  .width(32'sd1280),
  .ph_clk(32'sd1),
  .ph_en(32'sd0),
  .ph_arst(32'sd0),
  .ph_srst(32'sd1)) layer10_out_rsci (
      .clk(clk),
      .en(1'b0),
      .arst(1'b1),
      .srst(rst),
      .rdy(layer10_out_rsc_rdy),
      .vld(layer10_out_rsc_vld),
      .dat(layer10_out_rsc_dat),
      .irdy(layer10_out_rsci_irdy_core_sct),
      .ivld(layer10_out_rsci_ivld),
      .idat(layer10_out_rsci_idat),
      .is_idle(layer10_out_rsc_is_idle)
    );
  gemm_fc2_stage_core_layer10_out_rsci_layer10_out_wait_ctrl gemm_fc2_stage_core_layer10_out_rsci_layer10_out_wait_ctrl_inst
      (
      .core_wen(core_wen),
      .layer10_out_rsci_oswt(layer10_out_rsci_oswt),
      .layer10_out_rsci_ivld_oreg(layer10_out_rsci_ivld_oreg),
      .layer10_out_rsci_biwt(layer10_out_rsci_biwt),
      .layer10_out_rsci_bdwt(layer10_out_rsci_bdwt),
      .layer10_out_rsci_bcwt(layer10_out_rsci_bcwt),
      .layer10_out_rsci_irdy_core_sct(layer10_out_rsci_irdy_core_sct),
      .layer10_out_rsci_biwt_pff(layer10_out_rsci_biwt_iff),
      .layer10_out_rsci_oswt_pff(layer10_out_rsci_oswt_pff),
      .layer10_out_rsci_bcwt_pff(layer10_out_rsci_bcwt_iff),
      .layer10_out_rsci_ivld_oreg_pff(layer10_out_rsci_ivld_oreg_pff)
    );
  gemm_fc2_stage_core_layer10_out_rsci_layer10_out_wait_dp gemm_fc2_stage_core_layer10_out_rsci_layer10_out_wait_dp_inst
      (
      .clk(clk),
      .rst(rst),
      .layer10_out_rsci_oswt(layer10_out_rsci_oswt),
      .layer10_out_rsci_wen_comp(layer10_out_rsci_wen_comp_reg),
      .layer10_out_rsci_idat_mxwt(layer10_out_rsci_idat_mxwt),
      .layer10_out_rsci_biwt(layer10_out_rsci_biwt),
      .layer10_out_rsci_bdwt(layer10_out_rsci_bdwt),
      .layer10_out_rsci_bcwt(layer10_out_rsci_bcwt),
      .layer10_out_rsci_idat(layer10_out_rsci_idat),
      .layer10_out_rsci_wen_comp_pff(layer10_out_rsci_wen_comp_iff),
      .layer10_out_rsci_oswt_pff(layer10_out_rsci_oswt_pff),
      .layer10_out_rsci_biwt_pff(layer10_out_rsci_biwt_iff),
      .layer10_out_rsci_bcwt_pff(layer10_out_rsci_bcwt_iff)
    );
  assign layer10_out_rsci_wen_comp = layer10_out_rsci_wen_comp_reg;
  assign layer10_out_rsci_wen_comp_pff = layer10_out_rsci_wen_comp_iff;
endmodule

// ------------------------------------------------------------------
//  Design Unit:    relu2_stage_core_layer7_out_rsci
// ------------------------------------------------------------------


module relu2_stage_core_layer7_out_rsci (
  clk, rst, layer7_out_rsc_dat, layer7_out_rsc_vld, layer7_out_rsc_rdy, core_wen,
      layer7_out_rsci_oswt, layer7_out_rsci_wen_comp, layer7_out_rsci_irdy, layer7_out_rsci_irdy_oreg,
      layer7_out_rsci_idat, layer7_out_rsci_oswt_pff, layer7_out_rsci_irdy_oreg_pff
);
  input clk;
  input rst;
  output [383:0] layer7_out_rsc_dat;
  output layer7_out_rsc_vld;
  input layer7_out_rsc_rdy;
  input core_wen;
  input layer7_out_rsci_oswt;
  output layer7_out_rsci_wen_comp;
  output layer7_out_rsci_irdy;
  input layer7_out_rsci_irdy_oreg;
  input [383:0] layer7_out_rsci_idat;
  input layer7_out_rsci_oswt_pff;
  input layer7_out_rsci_irdy_oreg_pff;


  // Interconnect Declarations
  wire layer7_out_rsci_biwt;
  wire layer7_out_rsci_bdwt;
  wire layer7_out_rsci_bcwt;
  wire layer7_out_rsci_ivld_core_sct;
  wire layer7_out_rsc_is_idle;
  wire layer7_out_rsci_wen_comp_reg;
  wire layer7_out_rsci_biwt_iff;
  wire layer7_out_rsci_bcwt_iff;


  // Interconnect Declarations for Component Instantiations 
  wire [383:0] nl_layer7_out_rsci_idat;
  assign nl_layer7_out_rsci_idat = {1'b0 , (layer7_out_rsci_idat[382:376]) , 1'b0
      , (layer7_out_rsci_idat[374:368]) , 1'b0 , (layer7_out_rsci_idat[366:360])
      , 1'b0 , (layer7_out_rsci_idat[358:352]) , 1'b0 , (layer7_out_rsci_idat[350:344])
      , 1'b0 , (layer7_out_rsci_idat[342:336]) , 1'b0 , (layer7_out_rsci_idat[334:328])
      , 1'b0 , (layer7_out_rsci_idat[326:320]) , 1'b0 , (layer7_out_rsci_idat[318:312])
      , 1'b0 , (layer7_out_rsci_idat[310:304]) , 1'b0 , (layer7_out_rsci_idat[302:296])
      , 1'b0 , (layer7_out_rsci_idat[294:288]) , 1'b0 , (layer7_out_rsci_idat[286:280])
      , 1'b0 , (layer7_out_rsci_idat[278:272]) , 1'b0 , (layer7_out_rsci_idat[270:264])
      , 1'b0 , (layer7_out_rsci_idat[262:256]) , 1'b0 , (layer7_out_rsci_idat[254:248])
      , 1'b0 , (layer7_out_rsci_idat[246:240]) , 1'b0 , (layer7_out_rsci_idat[238:232])
      , 1'b0 , (layer7_out_rsci_idat[230:224]) , 1'b0 , (layer7_out_rsci_idat[222:216])
      , 1'b0 , (layer7_out_rsci_idat[214:208]) , 1'b0 , (layer7_out_rsci_idat[206:200])
      , 1'b0 , (layer7_out_rsci_idat[198:192]) , 1'b0 , (layer7_out_rsci_idat[190:184])
      , 1'b0 , (layer7_out_rsci_idat[182:176]) , 1'b0 , (layer7_out_rsci_idat[174:168])
      , 1'b0 , (layer7_out_rsci_idat[166:160]) , 1'b0 , (layer7_out_rsci_idat[158:152])
      , 1'b0 , (layer7_out_rsci_idat[150:144]) , 1'b0 , (layer7_out_rsci_idat[142:136])
      , 1'b0 , (layer7_out_rsci_idat[134:128]) , 1'b0 , (layer7_out_rsci_idat[126:120])
      , 1'b0 , (layer7_out_rsci_idat[118:112]) , 1'b0 , (layer7_out_rsci_idat[110:104])
      , 1'b0 , (layer7_out_rsci_idat[102:96]) , 1'b0 , (layer7_out_rsci_idat[94:88])
      , 1'b0 , (layer7_out_rsci_idat[86:80]) , 1'b0 , (layer7_out_rsci_idat[78:72])
      , 1'b0 , (layer7_out_rsci_idat[70:64]) , 1'b0 , (layer7_out_rsci_idat[62:56])
      , 1'b0 , (layer7_out_rsci_idat[54:48]) , 1'b0 , (layer7_out_rsci_idat[46:40])
      , 1'b0 , (layer7_out_rsci_idat[38:32]) , 1'b0 , (layer7_out_rsci_idat[30:24])
      , 1'b0 , (layer7_out_rsci_idat[22:16]) , 1'b0 , (layer7_out_rsci_idat[14:8])
      , 1'b0 , (layer7_out_rsci_idat[6:0])};
  ccs_out_buf_wait_v5 #(.rscid(32'sd22),
  .width(32'sd384),
  .ph_clk(32'sd1),
  .ph_en(32'sd0),
  .ph_arst(32'sd0),
  .ph_srst(32'sd1),
  .rst_val(32'sd0)) layer7_out_rsci (
      .clk(clk),
      .en(1'b0),
      .arst(1'b1),
      .srst(rst),
      .irdy(layer7_out_rsci_irdy),
      .ivld(layer7_out_rsci_ivld_core_sct),
      .idat(nl_layer7_out_rsci_idat[383:0]),
      .rdy(layer7_out_rsc_rdy),
      .vld(layer7_out_rsc_vld),
      .dat(layer7_out_rsc_dat),
      .is_idle(layer7_out_rsc_is_idle)
    );
  relu2_stage_core_layer7_out_rsci_layer7_out_wait_ctrl relu2_stage_core_layer7_out_rsci_layer7_out_wait_ctrl_inst
      (
      .core_wen(core_wen),
      .layer7_out_rsci_oswt(layer7_out_rsci_oswt),
      .layer7_out_rsci_irdy_oreg(layer7_out_rsci_irdy_oreg),
      .layer7_out_rsci_biwt(layer7_out_rsci_biwt),
      .layer7_out_rsci_bdwt(layer7_out_rsci_bdwt),
      .layer7_out_rsci_bcwt(layer7_out_rsci_bcwt),
      .layer7_out_rsci_ivld_core_sct(layer7_out_rsci_ivld_core_sct),
      .layer7_out_rsci_biwt_pff(layer7_out_rsci_biwt_iff),
      .layer7_out_rsci_oswt_pff(layer7_out_rsci_oswt_pff),
      .layer7_out_rsci_bcwt_pff(layer7_out_rsci_bcwt_iff),
      .layer7_out_rsci_irdy_oreg_pff(layer7_out_rsci_irdy_oreg_pff)
    );
  relu2_stage_core_layer7_out_rsci_layer7_out_wait_dp relu2_stage_core_layer7_out_rsci_layer7_out_wait_dp_inst
      (
      .clk(clk),
      .rst(rst),
      .layer7_out_rsci_oswt(layer7_out_rsci_oswt_pff),
      .layer7_out_rsci_wen_comp(layer7_out_rsci_wen_comp_reg),
      .layer7_out_rsci_biwt(layer7_out_rsci_biwt),
      .layer7_out_rsci_bdwt(layer7_out_rsci_bdwt),
      .layer7_out_rsci_bcwt(layer7_out_rsci_bcwt),
      .layer7_out_rsci_biwt_pff(layer7_out_rsci_biwt_iff),
      .layer7_out_rsci_bcwt_pff(layer7_out_rsci_bcwt_iff)
    );
  assign layer7_out_rsci_wen_comp = layer7_out_rsci_wen_comp_reg;
endmodule

// ------------------------------------------------------------------
//  Design Unit:    relu2_stage_core_layer11_out_rsci
// ------------------------------------------------------------------


module relu2_stage_core_layer11_out_rsci (
  clk, rst, layer11_out_rsc_dat, layer11_out_rsc_vld, layer11_out_rsc_rdy, core_wen,
      layer11_out_rsci_oswt, layer11_out_rsci_wen_comp, layer11_out_rsci_ivld, layer11_out_rsci_ivld_oreg,
      layer11_out_rsci_idat_mxwt, layer11_out_rsci_oswt_pff, layer11_out_rsci_ivld_oreg_pff
);
  input clk;
  input rst;
  input [383:0] layer11_out_rsc_dat;
  input layer11_out_rsc_vld;
  output layer11_out_rsc_rdy;
  input core_wen;
  input layer11_out_rsci_oswt;
  output layer11_out_rsci_wen_comp;
  output layer11_out_rsci_ivld;
  input layer11_out_rsci_ivld_oreg;
  output [383:0] layer11_out_rsci_idat_mxwt;
  input layer11_out_rsci_oswt_pff;
  input layer11_out_rsci_ivld_oreg_pff;


  // Interconnect Declarations
  wire layer11_out_rsci_biwt;
  wire layer11_out_rsci_bdwt;
  wire layer11_out_rsci_bcwt;
  wire layer11_out_rsci_irdy_core_sct;
  wire [383:0] layer11_out_rsci_idat;
  wire layer11_out_rsc_is_idle;
  wire layer11_out_rsci_wen_comp_reg;
  wire layer11_out_rsci_biwt_iff;
  wire layer11_out_rsci_bcwt_iff;


  // Interconnect Declarations for Component Instantiations 
  ccs_ctrl_in_buf_wait_v4 #(.rscid(32'sd21),
  .width(32'sd384),
  .ph_clk(32'sd1),
  .ph_en(32'sd0),
  .ph_arst(32'sd0),
  .ph_srst(32'sd1)) layer11_out_rsci (
      .clk(clk),
      .en(1'b0),
      .arst(1'b1),
      .srst(rst),
      .rdy(layer11_out_rsc_rdy),
      .vld(layer11_out_rsc_vld),
      .dat(layer11_out_rsc_dat),
      .irdy(layer11_out_rsci_irdy_core_sct),
      .ivld(layer11_out_rsci_ivld),
      .idat(layer11_out_rsci_idat),
      .is_idle(layer11_out_rsc_is_idle)
    );
  relu2_stage_core_layer11_out_rsci_layer11_out_wait_ctrl relu2_stage_core_layer11_out_rsci_layer11_out_wait_ctrl_inst
      (
      .core_wen(core_wen),
      .layer11_out_rsci_oswt(layer11_out_rsci_oswt),
      .layer11_out_rsci_ivld_oreg(layer11_out_rsci_ivld_oreg),
      .layer11_out_rsci_biwt(layer11_out_rsci_biwt),
      .layer11_out_rsci_bdwt(layer11_out_rsci_bdwt),
      .layer11_out_rsci_bcwt(layer11_out_rsci_bcwt),
      .layer11_out_rsci_irdy_core_sct(layer11_out_rsci_irdy_core_sct),
      .layer11_out_rsci_biwt_pff(layer11_out_rsci_biwt_iff),
      .layer11_out_rsci_oswt_pff(layer11_out_rsci_oswt_pff),
      .layer11_out_rsci_bcwt_pff(layer11_out_rsci_bcwt_iff),
      .layer11_out_rsci_ivld_oreg_pff(layer11_out_rsci_ivld_oreg_pff)
    );
  relu2_stage_core_layer11_out_rsci_layer11_out_wait_dp relu2_stage_core_layer11_out_rsci_layer11_out_wait_dp_inst
      (
      .clk(clk),
      .rst(rst),
      .layer11_out_rsci_oswt(layer11_out_rsci_oswt_pff),
      .layer11_out_rsci_wen_comp(layer11_out_rsci_wen_comp_reg),
      .layer11_out_rsci_idat_mxwt(layer11_out_rsci_idat_mxwt),
      .layer11_out_rsci_biwt(layer11_out_rsci_biwt),
      .layer11_out_rsci_bdwt(layer11_out_rsci_bdwt),
      .layer11_out_rsci_bcwt(layer11_out_rsci_bcwt),
      .layer11_out_rsci_idat(layer11_out_rsci_idat),
      .layer11_out_rsci_biwt_pff(layer11_out_rsci_biwt_iff),
      .layer11_out_rsci_bcwt_pff(layer11_out_rsci_bcwt_iff)
    );
  assign layer11_out_rsci_wen_comp = layer11_out_rsci_wen_comp_reg;
endmodule

// ------------------------------------------------------------------
//  Design Unit:    gemm_fc3_stage_core_gemm_rsci
// ------------------------------------------------------------------


module gemm_fc3_stage_core_gemm_rsci (
  clk, rst, core_wen, core_wten, gemm_rsci_oswt, gemm_rsci_a_row_core, gemm_rsci_in_valid_core,
      gemm_rsci_c_row_mxwt, gemm_rsci_out_valid_mxwt, gemm_rsci_oswt_pff
);
  input clk;
  input rst;
  input core_wen;
  input core_wten;
  input gemm_rsci_oswt;
  input [383:0] gemm_rsci_a_row_core;
  input gemm_rsci_in_valid_core;
  output [79:0] gemm_rsci_c_row_mxwt;
  output gemm_rsci_out_valid_mxwt;
  input gemm_rsci_oswt_pff;


  // Interconnect Declarations
  wire gemm_rsci_biwt;
  wire gemm_rsci_bdwt;
  wire [79:0] gemm_rsci_c_row;
  wire gemm_rsci_out_valid;
  wire gemm_rsci_out_last;
  wire gemm_rsci_biwt_iff;


  // Interconnect Declarations for Component Instantiations 
  gemm_128x64_48_10 #(.M(32'sd1),
  .MODE(32'sd0),
  .WSET(32'sd2)) gemm_rsci (
      .a_row(gemm_rsci_a_row_core),
      .in_valid(gemm_rsci_in_valid_core),
      .c_row(gemm_rsci_c_row),
      .out_valid(gemm_rsci_out_valid),
      .out_last(gemm_rsci_out_last),
      .clk(clk),
      .rst(rst),
      .en(gemm_rsci_biwt_iff)
    );
  gemm_fc3_stage_core_gemm_rsci_gemm_rsc_wait_ctrl gemm_fc3_stage_core_gemm_rsci_gemm_rsc_wait_ctrl_inst
      (
      .core_wen(core_wen),
      .core_wten(core_wten),
      .gemm_rsci_oswt(gemm_rsci_oswt),
      .gemm_rsci_biwt(gemm_rsci_biwt),
      .gemm_rsci_bdwt(gemm_rsci_bdwt),
      .gemm_rsci_biwt_pff(gemm_rsci_biwt_iff),
      .gemm_rsci_oswt_pff(gemm_rsci_oswt_pff)
    );
  gemm_fc3_stage_core_gemm_rsci_gemm_rsc_wait_dp gemm_fc3_stage_core_gemm_rsci_gemm_rsc_wait_dp_inst
      (
      .clk(clk),
      .rst(rst),
      .gemm_rsci_c_row_mxwt(gemm_rsci_c_row_mxwt),
      .gemm_rsci_out_valid_mxwt(gemm_rsci_out_valid_mxwt),
      .gemm_rsci_biwt(gemm_rsci_biwt),
      .gemm_rsci_bdwt(gemm_rsci_bdwt),
      .gemm_rsci_c_row(gemm_rsci_c_row),
      .gemm_rsci_out_valid(gemm_rsci_out_valid)
    );
endmodule

// ------------------------------------------------------------------
//  Design Unit:    gemm_fc3_stage_core_layer12_out_rsci
// ------------------------------------------------------------------


module gemm_fc3_stage_core_layer12_out_rsci (
  clk, rst, layer12_out_rsc_dat, layer12_out_rsc_vld, layer12_out_rsc_rdy, core_wen,
      layer12_out_rsci_oswt, layer12_out_rsci_wen_comp, layer12_out_rsci_idat
);
  input clk;
  input rst;
  output [79:0] layer12_out_rsc_dat;
  output layer12_out_rsc_vld;
  input layer12_out_rsc_rdy;
  input core_wen;
  input layer12_out_rsci_oswt;
  output layer12_out_rsci_wen_comp;
  input [79:0] layer12_out_rsci_idat;


  // Interconnect Declarations
  wire layer12_out_rsci_biwt;
  wire layer12_out_rsci_bdwt;
  wire layer12_out_rsci_bcwt;
  wire layer12_out_rsci_irdy;
  wire layer12_out_rsci_ivld_core_sct;


  // Interconnect Declarations for Component Instantiations 
  ccs_out_wait_v1 #(.rscid(32'sd31),
  .width(32'sd80)) layer12_out_rsci (
      .irdy(layer12_out_rsci_irdy),
      .ivld(layer12_out_rsci_ivld_core_sct),
      .idat(layer12_out_rsci_idat),
      .rdy(layer12_out_rsc_rdy),
      .vld(layer12_out_rsc_vld),
      .dat(layer12_out_rsc_dat)
    );
  gemm_fc3_stage_core_layer12_out_rsci_layer12_out_wait_ctrl gemm_fc3_stage_core_layer12_out_rsci_layer12_out_wait_ctrl_inst
      (
      .core_wen(core_wen),
      .layer12_out_rsci_oswt(layer12_out_rsci_oswt),
      .layer12_out_rsci_biwt(layer12_out_rsci_biwt),
      .layer12_out_rsci_bdwt(layer12_out_rsci_bdwt),
      .layer12_out_rsci_bcwt(layer12_out_rsci_bcwt),
      .layer12_out_rsci_irdy(layer12_out_rsci_irdy),
      .layer12_out_rsci_ivld_core_sct(layer12_out_rsci_ivld_core_sct)
    );
  gemm_fc3_stage_core_layer12_out_rsci_layer12_out_wait_dp gemm_fc3_stage_core_layer12_out_rsci_layer12_out_wait_dp_inst
      (
      .clk(clk),
      .rst(rst),
      .layer12_out_rsci_oswt(layer12_out_rsci_oswt),
      .layer12_out_rsci_wen_comp(layer12_out_rsci_wen_comp),
      .layer12_out_rsci_biwt(layer12_out_rsci_biwt),
      .layer12_out_rsci_bdwt(layer12_out_rsci_bdwt),
      .layer12_out_rsci_bcwt(layer12_out_rsci_bcwt)
    );
endmodule

// ------------------------------------------------------------------
//  Design Unit:    gemm_fc3_stage_core_layer7_out_rsci
// ------------------------------------------------------------------


module gemm_fc3_stage_core_layer7_out_rsci (
  clk, rst, layer7_out_rsc_dat, layer7_out_rsc_vld, layer7_out_rsc_rdy, core_wen,
      layer7_out_rsci_oswt, layer7_out_rsci_wen_comp, layer7_out_rsci_ivld, layer7_out_rsci_ivld_oreg,
      layer7_out_rsci_idat_mxwt
);
  input clk;
  input rst;
  input [383:0] layer7_out_rsc_dat;
  input layer7_out_rsc_vld;
  output layer7_out_rsc_rdy;
  input core_wen;
  input layer7_out_rsci_oswt;
  output layer7_out_rsci_wen_comp;
  output layer7_out_rsci_ivld;
  input layer7_out_rsci_ivld_oreg;
  output [383:0] layer7_out_rsci_idat_mxwt;


  // Interconnect Declarations
  wire layer7_out_rsci_biwt;
  wire layer7_out_rsci_bdwt;
  wire layer7_out_rsci_bcwt;
  wire layer7_out_rsci_irdy_core_sct;
  wire [383:0] layer7_out_rsci_idat;
  wire layer7_out_rsc_is_idle;


  // Interconnect Declarations for Component Instantiations 
  ccs_ctrl_in_buf_wait_v4 #(.rscid(32'sd30),
  .width(32'sd384),
  .ph_clk(32'sd1),
  .ph_en(32'sd0),
  .ph_arst(32'sd0),
  .ph_srst(32'sd1)) layer7_out_rsci (
      .clk(clk),
      .en(1'b0),
      .arst(1'b1),
      .srst(rst),
      .rdy(layer7_out_rsc_rdy),
      .vld(layer7_out_rsc_vld),
      .dat(layer7_out_rsc_dat),
      .irdy(layer7_out_rsci_irdy_core_sct),
      .ivld(layer7_out_rsci_ivld),
      .idat(layer7_out_rsci_idat),
      .is_idle(layer7_out_rsc_is_idle)
    );
  gemm_fc3_stage_core_layer7_out_rsci_layer7_out_wait_ctrl gemm_fc3_stage_core_layer7_out_rsci_layer7_out_wait_ctrl_inst
      (
      .core_wen(core_wen),
      .layer7_out_rsci_oswt(layer7_out_rsci_oswt),
      .layer7_out_rsci_ivld_oreg(layer7_out_rsci_ivld_oreg),
      .layer7_out_rsci_biwt(layer7_out_rsci_biwt),
      .layer7_out_rsci_bdwt(layer7_out_rsci_bdwt),
      .layer7_out_rsci_bcwt(layer7_out_rsci_bcwt),
      .layer7_out_rsci_irdy_core_sct(layer7_out_rsci_irdy_core_sct)
    );
  gemm_fc3_stage_core_layer7_out_rsci_layer7_out_wait_dp gemm_fc3_stage_core_layer7_out_rsci_layer7_out_wait_dp_inst
      (
      .clk(clk),
      .rst(rst),
      .layer7_out_rsci_oswt(layer7_out_rsci_oswt),
      .layer7_out_rsci_wen_comp(layer7_out_rsci_wen_comp),
      .layer7_out_rsci_idat_mxwt(layer7_out_rsci_idat_mxwt),
      .layer7_out_rsci_biwt(layer7_out_rsci_biwt),
      .layer7_out_rsci_bdwt(layer7_out_rsci_bdwt),
      .layer7_out_rsci_bcwt(layer7_out_rsci_bcwt),
      .layer7_out_rsci_idat(layer7_out_rsci_idat)
    );
endmodule

// ------------------------------------------------------------------
//  Design Unit:    gemm_fc1_stage_core
// ------------------------------------------------------------------


module gemm_fc1_stage_core (
  clk, rst, x_rsc_dat, x_rsc_vld, x_rsc_rdy, layer10_out_rsc_dat, layer10_out_rsc_vld,
      layer10_out_rsc_rdy
);
  input clk;
  input rst;
  input [767:0] x_rsc_dat;
  input x_rsc_vld;
  output x_rsc_rdy;
  output [1279:0] layer10_out_rsc_dat;
  output layer10_out_rsc_vld;
  input layer10_out_rsc_rdy;


  // Interconnect Declarations
  wire core_wen;
  wire core_wten;
  wire x_rsci_wen_comp;
  wire [767:0] x_rsci_idat_mxwt;
  wire layer10_out_rsci_wen_comp;
  wire layer10_out_rsci_irdy;
  wire layer10_out_rsci_irdy_oreg;
  reg [1279:0] layer10_out_rsci_idat;
  wire [1279:0] gemm_rsci_c_row_mxwt;
  wire gemm_rsci_out_valid_mxwt;
  wire [1:0] fsm_output;
  reg nnet_gemm_128x64_96_160_w0_stream_const_weights_x_t_layer10_t_config10_row_0_sva;
  wire RUN_feed_land_lpi_2_dfm_1;
  reg [3:0] nnet_gemm_128x64_96_160_w0_stream_const_weights_x_t_layer10_t_config10_phase_3_0_sva;
  reg RUN_stage_0;
  reg RUN_stage_0_3;
  reg RUN_stage_0_2;
  reg reg_x_rsci_oswt_cse;
  reg reg_layer10_out_rsci_oswt_cse;
  wire [4:0] RUN_step_4_0_sva_2;
  wire [5:0] nl_RUN_step_4_0_sva_2;
  reg RUN_feed_land_lpi_2_dfm_1_1;
  reg [4:0] RUN_step_4_0_sva;
  wire RUN_feed_aelse_RUN_feed_aelse_and_1_cse;

  wire[3:0] RUN_qelse_acc_nl;
  wire[4:0] nl_RUN_qelse_acc_nl;
  wire RUN_RUN_nand_nl;

  // Interconnect Declarations for Component Instantiations 
  wire [767:0] nl_gemm_fc1_stage_core_gemm_rsci_inst_gemm_rsci_a_row_core;
  assign nl_gemm_fc1_stage_core_gemm_rsci_inst_gemm_rsci_a_row_core = MUX_v_768_2_2(768'b000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000,
      x_rsci_idat_mxwt, RUN_feed_land_lpi_2_dfm_1_1);
  wire  nl_gemm_fc1_stage_core_core_fsm_inst_RUN_C_0_tr0;
  assign nl_gemm_fc1_stage_core_core_fsm_inst_RUN_C_0_tr0 = ~(RUN_stage_0 | RUN_stage_0_3
      | RUN_stage_0_2);
  gemm_fc1_stage_core_x_rsci gemm_fc1_stage_core_x_rsci_inst (
      .clk(clk),
      .rst(rst),
      .x_rsc_dat(x_rsc_dat),
      .x_rsc_vld(x_rsc_vld),
      .x_rsc_rdy(x_rsc_rdy),
      .core_wen(core_wen),
      .x_rsci_oswt(reg_x_rsci_oswt_cse),
      .x_rsci_wen_comp(x_rsci_wen_comp),
      .x_rsci_idat_mxwt(x_rsci_idat_mxwt)
    );
  gemm_fc1_stage_core_layer10_out_rsci gemm_fc1_stage_core_layer10_out_rsci_inst
      (
      .clk(clk),
      .rst(rst),
      .layer10_out_rsc_dat(layer10_out_rsc_dat),
      .layer10_out_rsc_vld(layer10_out_rsc_vld),
      .layer10_out_rsc_rdy(layer10_out_rsc_rdy),
      .core_wen(core_wen),
      .layer10_out_rsci_oswt(reg_layer10_out_rsci_oswt_cse),
      .layer10_out_rsci_wen_comp(layer10_out_rsci_wen_comp),
      .layer10_out_rsci_irdy(layer10_out_rsci_irdy),
      .layer10_out_rsci_irdy_oreg(layer10_out_rsci_irdy_oreg),
      .layer10_out_rsci_idat(layer10_out_rsci_idat)
    );
  gemm_fc1_stage_core_wait_dp gemm_fc1_stage_core_wait_dp_inst (
      .clk(clk),
      .rst(rst),
      .layer10_out_rsci_irdy(layer10_out_rsci_irdy),
      .layer10_out_rsci_irdy_oreg(layer10_out_rsci_irdy_oreg)
    );
  gemm_fc1_stage_core_gemm_rsci gemm_fc1_stage_core_gemm_rsci_inst (
      .clk(clk),
      .rst(rst),
      .core_wen(core_wen),
      .core_wten(core_wten),
      .gemm_rsci_oswt(RUN_stage_0_3),
      .gemm_rsci_a_row_core(nl_gemm_fc1_stage_core_gemm_rsci_inst_gemm_rsci_a_row_core[767:0]),
      .gemm_rsci_in_valid_core(RUN_feed_land_lpi_2_dfm_1_1),
      .gemm_rsci_c_row_mxwt(gemm_rsci_c_row_mxwt),
      .gemm_rsci_out_valid_mxwt(gemm_rsci_out_valid_mxwt),
      .gemm_rsci_oswt_pff(RUN_feed_aelse_RUN_feed_aelse_and_1_cse)
    );
  gemm_fc1_stage_core_staller gemm_fc1_stage_core_staller_inst (
      .clk(clk),
      .rst(rst),
      .core_wen(core_wen),
      .core_wten(core_wten),
      .x_rsci_wen_comp(x_rsci_wen_comp),
      .layer10_out_rsci_wen_comp(layer10_out_rsci_wen_comp)
    );
  gemm_fc1_stage_core_core_fsm gemm_fc1_stage_core_core_fsm_inst (
      .clk(clk),
      .rst(rst),
      .core_wen(core_wen),
      .fsm_output(fsm_output),
      .RUN_C_0_tr0(nl_gemm_fc1_stage_core_core_fsm_inst_RUN_C_0_tr0)
    );
  assign RUN_feed_aelse_RUN_feed_aelse_and_1_cse = RUN_stage_0_2 & (fsm_output[1]);
  assign nl_RUN_step_4_0_sva_2 = RUN_step_4_0_sva + 5'b00001;
  assign RUN_step_4_0_sva_2 = nl_RUN_step_4_0_sva_2[4:0];
  assign RUN_feed_land_lpi_2_dfm_1 = ~(nnet_gemm_128x64_96_160_w0_stream_const_weights_x_t_layer10_t_config10_row_0_sva
      | (nnet_gemm_128x64_96_160_w0_stream_const_weights_x_t_layer10_t_config10_phase_3_0_sva!=4'b0000));
  always @(posedge clk) begin
    if ( core_wen & (~((~(RUN_stage_0_3 & gemm_rsci_out_valid_mxwt)) | (fsm_output[0])))
        ) begin
      layer10_out_rsci_idat <= gemm_rsci_c_row_mxwt;
    end
  end
  always @(posedge clk) begin
    if ( rst ) begin
      RUN_stage_0 <= 1'b0;
    end
    else if ( core_wen & (~((~(RUN_stage_0 & (RUN_step_4_0_sva_2==5'b10101))) & (fsm_output[1])))
        ) begin
      RUN_stage_0 <= ~ (fsm_output[1]);
    end
  end
  always @(posedge clk) begin
    if ( core_wen ) begin
      RUN_step_4_0_sva <= MUX_v_5_2_2(5'b00000, RUN_step_4_0_sva_2, (fsm_output[1]));
    end
  end
  always @(posedge clk) begin
    if ( rst ) begin
      nnet_gemm_128x64_96_160_w0_stream_const_weights_x_t_layer10_t_config10_phase_3_0_sva
          <= 4'b0000;
      nnet_gemm_128x64_96_160_w0_stream_const_weights_x_t_layer10_t_config10_row_0_sva
          <= 1'b0;
      RUN_stage_0_2 <= 1'b0;
      RUN_stage_0_3 <= 1'b0;
      reg_x_rsci_oswt_cse <= 1'b0;
      reg_layer10_out_rsci_oswt_cse <= 1'b0;
      RUN_feed_land_lpi_2_dfm_1_1 <= 1'b0;
    end
    else if ( core_wen ) begin
      nnet_gemm_128x64_96_160_w0_stream_const_weights_x_t_layer10_t_config10_phase_3_0_sva
          <= RUN_qelse_acc_nl & (signext_4_1(RUN_RUN_nand_nl)) & (signext_4_1(fsm_output[1]));
      nnet_gemm_128x64_96_160_w0_stream_const_weights_x_t_layer10_t_config10_row_0_sva
          <= (nnet_gemm_128x64_96_160_w0_stream_const_weights_x_t_layer10_t_config10_row_0_sva
          | RUN_feed_land_lpi_2_dfm_1) & (fsm_output[1]);
      RUN_stage_0_2 <= RUN_stage_0 & (fsm_output[1]);
      RUN_stage_0_3 <= RUN_feed_aelse_RUN_feed_aelse_and_1_cse;
      reg_x_rsci_oswt_cse <= RUN_stage_0 & (~ nnet_gemm_128x64_96_160_w0_stream_const_weights_x_t_layer10_t_config10_row_0_sva)
          & (nnet_gemm_128x64_96_160_w0_stream_const_weights_x_t_layer10_t_config10_phase_3_0_sva==4'b0000)
          & (fsm_output[1]);
      reg_layer10_out_rsci_oswt_cse <= RUN_stage_0_3 & gemm_rsci_out_valid_mxwt &
          (fsm_output[1]);
      RUN_feed_land_lpi_2_dfm_1_1 <= RUN_feed_land_lpi_2_dfm_1;
    end
  end
  assign nl_RUN_qelse_acc_nl = nnet_gemm_128x64_96_160_w0_stream_const_weights_x_t_layer10_t_config10_phase_3_0_sva
      + 4'b0001;
  assign RUN_qelse_acc_nl = nl_RUN_qelse_acc_nl[3:0];
  assign RUN_RUN_nand_nl = ~((nnet_gemm_128x64_96_160_w0_stream_const_weights_x_t_layer10_t_config10_phase_3_0_sva==4'b1001));

  function automatic [4:0] MUX_v_5_2_2;
    input [4:0] input_0;
    input [4:0] input_1;
    input  sel;
    reg [4:0] result;
  begin
    case (sel)
      1'b0 : begin
        result = input_0;
      end
      default : begin
        result = input_1;
      end
    endcase
    MUX_v_5_2_2 = result;
  end
  endfunction


  function automatic [767:0] MUX_v_768_2_2;
    input [767:0] input_0;
    input [767:0] input_1;
    input  sel;
    reg [767:0] result;
  begin
    case (sel)
      1'b0 : begin
        result = input_0;
      end
      default : begin
        result = input_1;
      end
    endcase
    MUX_v_768_2_2 = result;
  end
  endfunction


  function automatic [3:0] signext_4_1;
    input  vector;
  begin
    signext_4_1= {{3{vector}}, vector};
  end
  endfunction

endmodule

// ------------------------------------------------------------------
//  Design Unit:    gemm_fc2_stage_core
// ------------------------------------------------------------------


module gemm_fc2_stage_core (
  clk, rst, layer10_out_rsc_dat, layer10_out_rsc_vld, layer10_out_rsc_rdy, layer11_out_rsc_dat,
      layer11_out_rsc_vld, layer11_out_rsc_rdy
);
  input clk;
  input rst;
  input [1279:0] layer10_out_rsc_dat;
  input layer10_out_rsc_vld;
  output layer10_out_rsc_rdy;
  output [383:0] layer11_out_rsc_dat;
  output layer11_out_rsc_vld;
  input layer11_out_rsc_rdy;


  // Interconnect Declarations
  reg core_wen;
  wire core_wten;
  wire layer10_out_rsci_wen_comp;
  wire layer10_out_rsci_ivld;
  wire layer10_out_rsci_ivld_oreg;
  wire [1279:0] layer10_out_rsci_idat_mxwt;
  wire layer11_out_rsci_wen_comp;
  wire layer11_out_rsci_irdy;
  wire layer11_out_rsci_irdy_oreg;
  reg [383:0] layer11_out_rsci_idat;
  wire [383:0] gemm_rsci_c_row_mxwt;
  wire gemm_rsci_out_valid_mxwt;
  wire [1:0] fsm_output;
  reg nnet_gemm_128x64_160_48_w1_stream_const_weights_layer10_t_layer11_t_config11_row_0_sva;
  wire RUN_feed_land_lpi_2_dfm_1;
  reg [3:0] nnet_gemm_128x64_160_48_w1_stream_const_weights_layer10_t_layer11_t_config11_phase_3_0_sva;
  reg RUN_stage_0;
  reg RUN_stage_0_3;
  reg RUN_stage_0_2;
  wire [4:0] RUN_step_4_0_sva_2;
  wire [5:0] nl_RUN_step_4_0_sva_2;
  reg RUN_feed_land_lpi_2_dfm_1_1;
  wire core_wen_rtff;
  reg reg_layer10_out_rsci_oswt_tmp;
  reg reg_layer11_out_rsci_oswt_tmp;
  wire layer10_out_rsci_wen_comp_iff;
  wire RUN_if_mux_rmff;
  wire layer11_out_rsci_wen_comp_iff;
  wire RUN_if_1_mux_rmff;
  reg [4:0] RUN_step_4_0_sva;
  wire nnet_gemm_stream_const_weights_layer10_t_layer11_t_config11_constexpr_if_if_nnet_gemm_stream_const_weights_layer10_t_layer11_t_config11_constexpr_if_if_and_1_cse;

  wire[3:0] RUN_qelse_acc_nl;
  wire[4:0] nl_RUN_qelse_acc_nl;
  wire RUN_RUN_nand_nl;
  wire and_16_nl;
  wire and_18_nl;

  // Interconnect Declarations for Component Instantiations 
  wire [1279:0] nl_gemm_fc2_stage_core_gemm_rsci_inst_gemm_rsci_a_row_core;
  assign nl_gemm_fc2_stage_core_gemm_rsci_inst_gemm_rsci_a_row_core = MUX_v_1280_2_2(1280'b00000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000,
      layer10_out_rsci_idat_mxwt, RUN_feed_land_lpi_2_dfm_1_1);
  wire  nl_gemm_fc2_stage_core_core_fsm_inst_RUN_C_0_tr0;
  assign nl_gemm_fc2_stage_core_core_fsm_inst_RUN_C_0_tr0 = ~(RUN_stage_0 | RUN_stage_0_3
      | RUN_stage_0_2);
  gemm_fc2_stage_core_layer10_out_rsci gemm_fc2_stage_core_layer10_out_rsci_inst
      (
      .clk(clk),
      .rst(rst),
      .layer10_out_rsc_dat(layer10_out_rsc_dat),
      .layer10_out_rsc_vld(layer10_out_rsc_vld),
      .layer10_out_rsc_rdy(layer10_out_rsc_rdy),
      .core_wen(core_wen),
      .layer10_out_rsci_oswt(reg_layer10_out_rsci_oswt_tmp),
      .layer10_out_rsci_wen_comp(layer10_out_rsci_wen_comp),
      .layer10_out_rsci_ivld(layer10_out_rsci_ivld),
      .layer10_out_rsci_ivld_oreg(layer10_out_rsci_ivld_oreg),
      .layer10_out_rsci_idat_mxwt(layer10_out_rsci_idat_mxwt),
      .layer10_out_rsci_wen_comp_pff(layer10_out_rsci_wen_comp_iff),
      .layer10_out_rsci_oswt_pff(RUN_if_mux_rmff),
      .layer10_out_rsci_ivld_oreg_pff(layer10_out_rsci_ivld)
    );
  gemm_fc2_stage_core_wait_dp gemm_fc2_stage_core_wait_dp_inst (
      .clk(clk),
      .rst(rst),
      .layer10_out_rsci_ivld(layer10_out_rsci_ivld),
      .layer10_out_rsci_ivld_oreg(layer10_out_rsci_ivld_oreg),
      .layer11_out_rsci_irdy(layer11_out_rsci_irdy),
      .layer11_out_rsci_irdy_oreg(layer11_out_rsci_irdy_oreg)
    );
  gemm_fc2_stage_core_layer11_out_rsci gemm_fc2_stage_core_layer11_out_rsci_inst
      (
      .clk(clk),
      .rst(rst),
      .layer11_out_rsc_dat(layer11_out_rsc_dat),
      .layer11_out_rsc_vld(layer11_out_rsc_vld),
      .layer11_out_rsc_rdy(layer11_out_rsc_rdy),
      .core_wen(core_wen),
      .layer11_out_rsci_oswt(reg_layer11_out_rsci_oswt_tmp),
      .layer11_out_rsci_wen_comp(layer11_out_rsci_wen_comp),
      .layer11_out_rsci_irdy(layer11_out_rsci_irdy),
      .layer11_out_rsci_irdy_oreg(layer11_out_rsci_irdy_oreg),
      .layer11_out_rsci_idat(layer11_out_rsci_idat),
      .layer11_out_rsci_wen_comp_pff(layer11_out_rsci_wen_comp_iff),
      .layer11_out_rsci_oswt_pff(RUN_if_1_mux_rmff),
      .layer11_out_rsci_irdy_oreg_pff(layer11_out_rsci_irdy)
    );
  gemm_fc2_stage_core_gemm_rsci gemm_fc2_stage_core_gemm_rsci_inst (
      .clk(clk),
      .rst(rst),
      .core_wen(core_wen),
      .core_wten(core_wten),
      .gemm_rsci_oswt(RUN_stage_0_3),
      .gemm_rsci_a_row_core(nl_gemm_fc2_stage_core_gemm_rsci_inst_gemm_rsci_a_row_core[1279:0]),
      .gemm_rsci_in_valid_core(RUN_feed_land_lpi_2_dfm_1_1),
      .gemm_rsci_c_row_mxwt(gemm_rsci_c_row_mxwt),
      .gemm_rsci_out_valid_mxwt(gemm_rsci_out_valid_mxwt),
      .gemm_rsci_oswt_pff(nnet_gemm_stream_const_weights_layer10_t_layer11_t_config11_constexpr_if_if_nnet_gemm_stream_const_weights_layer10_t_layer11_t_config11_constexpr_if_if_and_1_cse)
    );
  gemm_fc2_stage_core_staller gemm_fc2_stage_core_staller_inst (
      .clk(clk),
      .rst(rst),
      .core_wen(core_wen_rtff),
      .core_wten(core_wten),
      .layer10_out_rsci_wen_comp(layer10_out_rsci_wen_comp),
      .layer11_out_rsci_wen_comp(layer11_out_rsci_wen_comp),
      .layer10_out_rsci_wen_comp_pff(layer10_out_rsci_wen_comp_iff),
      .layer11_out_rsci_wen_comp_pff(layer11_out_rsci_wen_comp_iff)
    );
  gemm_fc2_stage_core_core_fsm gemm_fc2_stage_core_core_fsm_inst (
      .clk(clk),
      .rst(rst),
      .core_wen(core_wen),
      .fsm_output(fsm_output),
      .RUN_C_0_tr0(nl_gemm_fc2_stage_core_core_fsm_inst_RUN_C_0_tr0)
    );
  assign nnet_gemm_stream_const_weights_layer10_t_layer11_t_config11_constexpr_if_if_nnet_gemm_stream_const_weights_layer10_t_layer11_t_config11_constexpr_if_if_and_1_cse
      = RUN_stage_0_2 & (fsm_output[1]);
  assign and_16_nl = RUN_stage_0 & (~ nnet_gemm_128x64_160_48_w1_stream_const_weights_layer10_t_layer11_t_config11_row_0_sva)
      & (nnet_gemm_128x64_160_48_w1_stream_const_weights_layer10_t_layer11_t_config11_phase_3_0_sva==4'b0000)
      & (fsm_output[1]);
  assign RUN_if_mux_rmff = MUX_s_1_2_2(reg_layer10_out_rsci_oswt_tmp, and_16_nl,
      core_wen);
  assign and_18_nl = RUN_stage_0_3 & gemm_rsci_out_valid_mxwt & (fsm_output[1]);
  assign RUN_if_1_mux_rmff = MUX_s_1_2_2(reg_layer11_out_rsci_oswt_tmp, and_18_nl,
      core_wen);
  assign nl_RUN_step_4_0_sva_2 = RUN_step_4_0_sva + 5'b00001;
  assign RUN_step_4_0_sva_2 = nl_RUN_step_4_0_sva_2[4:0];
  assign RUN_feed_land_lpi_2_dfm_1 = ~(nnet_gemm_128x64_160_48_w1_stream_const_weights_layer10_t_layer11_t_config11_row_0_sva
      | (nnet_gemm_128x64_160_48_w1_stream_const_weights_layer10_t_layer11_t_config11_phase_3_0_sva!=4'b0000));
  always @(posedge clk) begin
    if ( core_wen & (~((~(RUN_stage_0_3 & gemm_rsci_out_valid_mxwt)) | (fsm_output[0])))
        ) begin
      layer11_out_rsci_idat <= gemm_rsci_c_row_mxwt;
    end
  end
  always @(posedge clk) begin
    if ( rst ) begin
      RUN_stage_0 <= 1'b0;
    end
    else if ( core_wen & (~((~(RUN_stage_0 & (RUN_step_4_0_sva_2[4:1]==4'b1011)))
        & (fsm_output[1]))) ) begin
      RUN_stage_0 <= ~ (fsm_output[1]);
    end
  end
  always @(posedge clk) begin
    if ( core_wen ) begin
      RUN_step_4_0_sva <= MUX_v_5_2_2(5'b00000, RUN_step_4_0_sva_2, (fsm_output[1]));
    end
  end
  always @(posedge clk) begin
    if ( rst ) begin
      nnet_gemm_128x64_160_48_w1_stream_const_weights_layer10_t_layer11_t_config11_phase_3_0_sva
          <= 4'b0000;
      nnet_gemm_128x64_160_48_w1_stream_const_weights_layer10_t_layer11_t_config11_row_0_sva
          <= 1'b0;
      RUN_stage_0_2 <= 1'b0;
      RUN_stage_0_3 <= 1'b0;
      RUN_feed_land_lpi_2_dfm_1_1 <= 1'b0;
    end
    else if ( core_wen ) begin
      nnet_gemm_128x64_160_48_w1_stream_const_weights_layer10_t_layer11_t_config11_phase_3_0_sva
          <= RUN_qelse_acc_nl & (signext_4_1(RUN_RUN_nand_nl)) & (signext_4_1(fsm_output[1]));
      nnet_gemm_128x64_160_48_w1_stream_const_weights_layer10_t_layer11_t_config11_row_0_sva
          <= (nnet_gemm_128x64_160_48_w1_stream_const_weights_layer10_t_layer11_t_config11_row_0_sva
          | RUN_feed_land_lpi_2_dfm_1) & (fsm_output[1]);
      RUN_stage_0_2 <= RUN_stage_0 & (fsm_output[1]);
      RUN_stage_0_3 <= nnet_gemm_stream_const_weights_layer10_t_layer11_t_config11_constexpr_if_if_nnet_gemm_stream_const_weights_layer10_t_layer11_t_config11_constexpr_if_if_and_1_cse;
      RUN_feed_land_lpi_2_dfm_1_1 <= RUN_feed_land_lpi_2_dfm_1;
    end
  end
  always @(posedge clk) begin
    if ( rst ) begin
      reg_layer10_out_rsci_oswt_tmp <= 1'b0;
      reg_layer11_out_rsci_oswt_tmp <= 1'b0;
      core_wen <= 1'b1;
    end
    else begin
      reg_layer10_out_rsci_oswt_tmp <= RUN_if_mux_rmff;
      reg_layer11_out_rsci_oswt_tmp <= RUN_if_1_mux_rmff;
      core_wen <= core_wen_rtff;
    end
  end
  assign nl_RUN_qelse_acc_nl = nnet_gemm_128x64_160_48_w1_stream_const_weights_layer10_t_layer11_t_config11_phase_3_0_sva
      + 4'b0001;
  assign RUN_qelse_acc_nl = nl_RUN_qelse_acc_nl[3:0];
  assign RUN_RUN_nand_nl = ~((nnet_gemm_128x64_160_48_w1_stream_const_weights_layer10_t_layer11_t_config11_phase_3_0_sva==4'b1001));

  function automatic  MUX_s_1_2_2;
    input  input_0;
    input  input_1;
    input  sel;
    reg  result;
  begin
    case (sel)
      1'b0 : begin
        result = input_0;
      end
      default : begin
        result = input_1;
      end
    endcase
    MUX_s_1_2_2 = result;
  end
  endfunction


  function automatic [1279:0] MUX_v_1280_2_2;
    input [1279:0] input_0;
    input [1279:0] input_1;
    input  sel;
    reg [1279:0] result;
  begin
    case (sel)
      1'b0 : begin
        result = input_0;
      end
      default : begin
        result = input_1;
      end
    endcase
    MUX_v_1280_2_2 = result;
  end
  endfunction


  function automatic [4:0] MUX_v_5_2_2;
    input [4:0] input_0;
    input [4:0] input_1;
    input  sel;
    reg [4:0] result;
  begin
    case (sel)
      1'b0 : begin
        result = input_0;
      end
      default : begin
        result = input_1;
      end
    endcase
    MUX_v_5_2_2 = result;
  end
  endfunction


  function automatic [3:0] signext_4_1;
    input  vector;
  begin
    signext_4_1= {{3{vector}}, vector};
  end
  endfunction

endmodule

// ------------------------------------------------------------------
//  Design Unit:    relu2_stage_core
// ------------------------------------------------------------------


module relu2_stage_core (
  clk, rst, layer11_out_rsc_dat, layer11_out_rsc_vld, layer11_out_rsc_rdy, layer7_out_rsc_dat,
      layer7_out_rsc_vld, layer7_out_rsc_rdy
);
  input clk;
  input rst;
  input [383:0] layer11_out_rsc_dat;
  input layer11_out_rsc_vld;
  output layer11_out_rsc_rdy;
  output [383:0] layer7_out_rsc_dat;
  output layer7_out_rsc_vld;
  input layer7_out_rsc_rdy;


  // Interconnect Declarations
  reg core_wen;
  wire layer11_out_rsci_wen_comp;
  wire layer11_out_rsci_ivld;
  wire layer11_out_rsci_ivld_oreg;
  wire [383:0] layer11_out_rsci_idat_mxwt;
  wire layer7_out_rsci_wen_comp;
  wire layer7_out_rsci_irdy;
  wire layer7_out_rsci_irdy_oreg;
  reg [6:0] layer7_out_rsci_idat_382_376;
  reg [6:0] layer7_out_rsci_idat_374_368;
  reg [6:0] layer7_out_rsci_idat_366_360;
  reg [6:0] layer7_out_rsci_idat_358_352;
  reg [6:0] layer7_out_rsci_idat_350_344;
  reg [6:0] layer7_out_rsci_idat_342_336;
  reg [6:0] layer7_out_rsci_idat_334_328;
  reg [6:0] layer7_out_rsci_idat_326_320;
  reg [6:0] layer7_out_rsci_idat_318_312;
  reg [6:0] layer7_out_rsci_idat_310_304;
  reg [6:0] layer7_out_rsci_idat_302_296;
  reg [6:0] layer7_out_rsci_idat_294_288;
  reg [6:0] layer7_out_rsci_idat_286_280;
  reg [6:0] layer7_out_rsci_idat_278_272;
  reg [6:0] layer7_out_rsci_idat_270_264;
  reg [6:0] layer7_out_rsci_idat_262_256;
  reg [6:0] layer7_out_rsci_idat_254_248;
  reg [6:0] layer7_out_rsci_idat_246_240;
  reg [6:0] layer7_out_rsci_idat_238_232;
  reg [6:0] layer7_out_rsci_idat_230_224;
  reg [6:0] layer7_out_rsci_idat_222_216;
  reg [6:0] layer7_out_rsci_idat_214_208;
  reg [6:0] layer7_out_rsci_idat_206_200;
  reg [6:0] layer7_out_rsci_idat_198_192;
  reg [6:0] layer7_out_rsci_idat_190_184;
  reg [6:0] layer7_out_rsci_idat_182_176;
  reg [6:0] layer7_out_rsci_idat_174_168;
  reg [6:0] layer7_out_rsci_idat_166_160;
  reg [6:0] layer7_out_rsci_idat_158_152;
  reg [6:0] layer7_out_rsci_idat_150_144;
  reg [6:0] layer7_out_rsci_idat_142_136;
  reg [6:0] layer7_out_rsci_idat_134_128;
  reg [6:0] layer7_out_rsci_idat_126_120;
  reg [6:0] layer7_out_rsci_idat_118_112;
  reg [6:0] layer7_out_rsci_idat_110_104;
  reg [6:0] layer7_out_rsci_idat_102_96;
  reg [6:0] layer7_out_rsci_idat_94_88;
  reg [6:0] layer7_out_rsci_idat_86_80;
  reg [6:0] layer7_out_rsci_idat_78_72;
  reg [6:0] layer7_out_rsci_idat_70_64;
  reg [6:0] layer7_out_rsci_idat_62_56;
  reg [6:0] layer7_out_rsci_idat_54_48;
  reg [6:0] layer7_out_rsci_idat_46_40;
  reg [6:0] layer7_out_rsci_idat_38_32;
  reg [6:0] layer7_out_rsci_idat_30_24;
  reg [6:0] layer7_out_rsci_idat_22_16;
  reg [6:0] layer7_out_rsci_idat_14_8;
  reg [6:0] layer7_out_rsci_idat_6_0;
  wire [1:0] fsm_output;
  wire ReLUActLoop_and_cse;
  wire core_wen_rtff;
  reg reg_layer11_out_rsci_oswt_tmp;
  reg reg_layer7_out_rsci_oswt_tmp;
  wire ReLUActLoop_mux_rmff;
  wire ReLUActLoop_mux_48_rmff;


  // Interconnect Declarations for Component Instantiations 
  wire [383:0] nl_relu2_stage_core_layer7_out_rsci_inst_layer7_out_rsci_idat;
  assign nl_relu2_stage_core_layer7_out_rsci_inst_layer7_out_rsci_idat = {1'b0 ,
      layer7_out_rsci_idat_382_376 , 1'b0 , layer7_out_rsci_idat_374_368 , 1'b0 ,
      layer7_out_rsci_idat_366_360 , 1'b0 , layer7_out_rsci_idat_358_352 , 1'b0 ,
      layer7_out_rsci_idat_350_344 , 1'b0 , layer7_out_rsci_idat_342_336 , 1'b0 ,
      layer7_out_rsci_idat_334_328 , 1'b0 , layer7_out_rsci_idat_326_320 , 1'b0 ,
      layer7_out_rsci_idat_318_312 , 1'b0 , layer7_out_rsci_idat_310_304 , 1'b0 ,
      layer7_out_rsci_idat_302_296 , 1'b0 , layer7_out_rsci_idat_294_288 , 1'b0 ,
      layer7_out_rsci_idat_286_280 , 1'b0 , layer7_out_rsci_idat_278_272 , 1'b0 ,
      layer7_out_rsci_idat_270_264 , 1'b0 , layer7_out_rsci_idat_262_256 , 1'b0 ,
      layer7_out_rsci_idat_254_248 , 1'b0 , layer7_out_rsci_idat_246_240 , 1'b0 ,
      layer7_out_rsci_idat_238_232 , 1'b0 , layer7_out_rsci_idat_230_224 , 1'b0 ,
      layer7_out_rsci_idat_222_216 , 1'b0 , layer7_out_rsci_idat_214_208 , 1'b0 ,
      layer7_out_rsci_idat_206_200 , 1'b0 , layer7_out_rsci_idat_198_192 , 1'b0 ,
      layer7_out_rsci_idat_190_184 , 1'b0 , layer7_out_rsci_idat_182_176 , 1'b0 ,
      layer7_out_rsci_idat_174_168 , 1'b0 , layer7_out_rsci_idat_166_160 , 1'b0 ,
      layer7_out_rsci_idat_158_152 , 1'b0 , layer7_out_rsci_idat_150_144 , 1'b0 ,
      layer7_out_rsci_idat_142_136 , 1'b0 , layer7_out_rsci_idat_134_128 , 1'b0 ,
      layer7_out_rsci_idat_126_120 , 1'b0 , layer7_out_rsci_idat_118_112 , 1'b0 ,
      layer7_out_rsci_idat_110_104 , 1'b0 , layer7_out_rsci_idat_102_96 , 1'b0 ,
      layer7_out_rsci_idat_94_88 , 1'b0 , layer7_out_rsci_idat_86_80 , 1'b0 , layer7_out_rsci_idat_78_72
      , 1'b0 , layer7_out_rsci_idat_70_64 , 1'b0 , layer7_out_rsci_idat_62_56 , 1'b0
      , layer7_out_rsci_idat_54_48 , 1'b0 , layer7_out_rsci_idat_46_40 , 1'b0 , layer7_out_rsci_idat_38_32
      , 1'b0 , layer7_out_rsci_idat_30_24 , 1'b0 , layer7_out_rsci_idat_22_16 , 1'b0
      , layer7_out_rsci_idat_14_8 , 1'b0 , layer7_out_rsci_idat_6_0};
  wire  nl_relu2_stage_core_core_fsm_inst_ReLUActLoop_C_0_tr0;
  assign nl_relu2_stage_core_core_fsm_inst_ReLUActLoop_C_0_tr0 = ~ reg_layer11_out_rsci_oswt_tmp;
  relu2_stage_core_layer11_out_rsci relu2_stage_core_layer11_out_rsci_inst (
      .clk(clk),
      .rst(rst),
      .layer11_out_rsc_dat(layer11_out_rsc_dat),
      .layer11_out_rsc_vld(layer11_out_rsc_vld),
      .layer11_out_rsc_rdy(layer11_out_rsc_rdy),
      .core_wen(core_wen),
      .layer11_out_rsci_oswt(reg_layer11_out_rsci_oswt_tmp),
      .layer11_out_rsci_wen_comp(layer11_out_rsci_wen_comp),
      .layer11_out_rsci_ivld(layer11_out_rsci_ivld),
      .layer11_out_rsci_ivld_oreg(layer11_out_rsci_ivld_oreg),
      .layer11_out_rsci_idat_mxwt(layer11_out_rsci_idat_mxwt),
      .layer11_out_rsci_oswt_pff(ReLUActLoop_mux_rmff),
      .layer11_out_rsci_ivld_oreg_pff(layer11_out_rsci_ivld)
    );
  relu2_stage_core_wait_dp relu2_stage_core_wait_dp_inst (
      .clk(clk),
      .rst(rst),
      .layer11_out_rsci_ivld(layer11_out_rsci_ivld),
      .layer11_out_rsci_ivld_oreg(layer11_out_rsci_ivld_oreg),
      .layer7_out_rsci_irdy(layer7_out_rsci_irdy),
      .layer7_out_rsci_irdy_oreg(layer7_out_rsci_irdy_oreg)
    );
  relu2_stage_core_layer7_out_rsci relu2_stage_core_layer7_out_rsci_inst (
      .clk(clk),
      .rst(rst),
      .layer7_out_rsc_dat(layer7_out_rsc_dat),
      .layer7_out_rsc_vld(layer7_out_rsc_vld),
      .layer7_out_rsc_rdy(layer7_out_rsc_rdy),
      .core_wen(core_wen),
      .layer7_out_rsci_oswt(reg_layer7_out_rsci_oswt_tmp),
      .layer7_out_rsci_wen_comp(layer7_out_rsci_wen_comp),
      .layer7_out_rsci_irdy(layer7_out_rsci_irdy),
      .layer7_out_rsci_irdy_oreg(layer7_out_rsci_irdy_oreg),
      .layer7_out_rsci_idat(nl_relu2_stage_core_layer7_out_rsci_inst_layer7_out_rsci_idat[383:0]),
      .layer7_out_rsci_oswt_pff(ReLUActLoop_mux_48_rmff),
      .layer7_out_rsci_irdy_oreg_pff(layer7_out_rsci_irdy)
    );
  relu2_stage_core_staller relu2_stage_core_staller_inst (
      .core_wen(core_wen_rtff),
      .layer11_out_rsci_wen_comp(layer11_out_rsci_wen_comp),
      .layer7_out_rsci_wen_comp(layer7_out_rsci_wen_comp)
    );
  relu2_stage_core_core_fsm relu2_stage_core_core_fsm_inst (
      .clk(clk),
      .rst(rst),
      .core_wen(core_wen),
      .fsm_output(fsm_output),
      .ReLUActLoop_C_0_tr0(nl_relu2_stage_core_core_fsm_inst_ReLUActLoop_C_0_tr0)
    );
  assign ReLUActLoop_mux_rmff = MUX_s_1_2_2(reg_layer11_out_rsci_oswt_tmp, (~ (fsm_output[1])),
      core_wen);
  assign ReLUActLoop_and_cse = core_wen & reg_layer11_out_rsci_oswt_tmp;
  assign ReLUActLoop_mux_48_rmff = MUX_s_1_2_2(reg_layer7_out_rsci_oswt_tmp, reg_layer11_out_rsci_oswt_tmp,
      core_wen);
  always @(posedge clk) begin
    if ( rst ) begin
      reg_layer11_out_rsci_oswt_tmp <= 1'b0;
      reg_layer7_out_rsci_oswt_tmp <= 1'b0;
      core_wen <= 1'b1;
    end
    else begin
      reg_layer11_out_rsci_oswt_tmp <= ReLUActLoop_mux_rmff;
      reg_layer7_out_rsci_oswt_tmp <= ReLUActLoop_mux_48_rmff;
      core_wen <= core_wen_rtff;
    end
  end
  always @(posedge clk) begin
    if ( ReLUActLoop_and_cse ) begin
      layer7_out_rsci_idat_6_0 <= MUX_v_7_2_2(7'b0000000, (layer11_out_rsci_idat_mxwt[6:0]),
          ($signed(8'b00000000) < $signed((layer11_out_rsci_idat_mxwt[7:0]))));
      layer7_out_rsci_idat_382_376 <= MUX_v_7_2_2(7'b0000000, (layer11_out_rsci_idat_mxwt[382:376]),
          ($signed(8'b00000000) < $signed((layer11_out_rsci_idat_mxwt[383:376]))));
      layer7_out_rsci_idat_14_8 <= MUX_v_7_2_2(7'b0000000, (layer11_out_rsci_idat_mxwt[14:8]),
          ($signed(8'b00000000) < $signed((layer11_out_rsci_idat_mxwt[15:8]))));
      layer7_out_rsci_idat_374_368 <= MUX_v_7_2_2(7'b0000000, (layer11_out_rsci_idat_mxwt[374:368]),
          ($signed(8'b00000000) < $signed((layer11_out_rsci_idat_mxwt[375:368]))));
      layer7_out_rsci_idat_22_16 <= MUX_v_7_2_2(7'b0000000, (layer11_out_rsci_idat_mxwt[22:16]),
          ($signed(8'b00000000) < $signed((layer11_out_rsci_idat_mxwt[23:16]))));
      layer7_out_rsci_idat_366_360 <= MUX_v_7_2_2(7'b0000000, (layer11_out_rsci_idat_mxwt[366:360]),
          ($signed(8'b00000000) < $signed((layer11_out_rsci_idat_mxwt[367:360]))));
      layer7_out_rsci_idat_30_24 <= MUX_v_7_2_2(7'b0000000, (layer11_out_rsci_idat_mxwt[30:24]),
          ($signed(8'b00000000) < $signed((layer11_out_rsci_idat_mxwt[31:24]))));
      layer7_out_rsci_idat_358_352 <= MUX_v_7_2_2(7'b0000000, (layer11_out_rsci_idat_mxwt[358:352]),
          ($signed(8'b00000000) < $signed((layer11_out_rsci_idat_mxwt[359:352]))));
      layer7_out_rsci_idat_38_32 <= MUX_v_7_2_2(7'b0000000, (layer11_out_rsci_idat_mxwt[38:32]),
          ($signed(8'b00000000) < $signed((layer11_out_rsci_idat_mxwt[39:32]))));
      layer7_out_rsci_idat_350_344 <= MUX_v_7_2_2(7'b0000000, (layer11_out_rsci_idat_mxwt[350:344]),
          ($signed(8'b00000000) < $signed((layer11_out_rsci_idat_mxwt[351:344]))));
      layer7_out_rsci_idat_46_40 <= MUX_v_7_2_2(7'b0000000, (layer11_out_rsci_idat_mxwt[46:40]),
          ($signed(8'b00000000) < $signed((layer11_out_rsci_idat_mxwt[47:40]))));
      layer7_out_rsci_idat_342_336 <= MUX_v_7_2_2(7'b0000000, (layer11_out_rsci_idat_mxwt[342:336]),
          ($signed(8'b00000000) < $signed((layer11_out_rsci_idat_mxwt[343:336]))));
      layer7_out_rsci_idat_54_48 <= MUX_v_7_2_2(7'b0000000, (layer11_out_rsci_idat_mxwt[54:48]),
          ($signed(8'b00000000) < $signed((layer11_out_rsci_idat_mxwt[55:48]))));
      layer7_out_rsci_idat_334_328 <= MUX_v_7_2_2(7'b0000000, (layer11_out_rsci_idat_mxwt[334:328]),
          ($signed(8'b00000000) < $signed((layer11_out_rsci_idat_mxwt[335:328]))));
      layer7_out_rsci_idat_62_56 <= MUX_v_7_2_2(7'b0000000, (layer11_out_rsci_idat_mxwt[62:56]),
          ($signed(8'b00000000) < $signed((layer11_out_rsci_idat_mxwt[63:56]))));
      layer7_out_rsci_idat_326_320 <= MUX_v_7_2_2(7'b0000000, (layer11_out_rsci_idat_mxwt[326:320]),
          ($signed(8'b00000000) < $signed((layer11_out_rsci_idat_mxwt[327:320]))));
      layer7_out_rsci_idat_70_64 <= MUX_v_7_2_2(7'b0000000, (layer11_out_rsci_idat_mxwt[70:64]),
          ($signed(8'b00000000) < $signed((layer11_out_rsci_idat_mxwt[71:64]))));
      layer7_out_rsci_idat_318_312 <= MUX_v_7_2_2(7'b0000000, (layer11_out_rsci_idat_mxwt[318:312]),
          ($signed(8'b00000000) < $signed((layer11_out_rsci_idat_mxwt[319:312]))));
      layer7_out_rsci_idat_78_72 <= MUX_v_7_2_2(7'b0000000, (layer11_out_rsci_idat_mxwt[78:72]),
          ($signed(8'b00000000) < $signed((layer11_out_rsci_idat_mxwt[79:72]))));
      layer7_out_rsci_idat_310_304 <= MUX_v_7_2_2(7'b0000000, (layer11_out_rsci_idat_mxwt[310:304]),
          ($signed(8'b00000000) < $signed((layer11_out_rsci_idat_mxwt[311:304]))));
      layer7_out_rsci_idat_86_80 <= MUX_v_7_2_2(7'b0000000, (layer11_out_rsci_idat_mxwt[86:80]),
          ($signed(8'b00000000) < $signed((layer11_out_rsci_idat_mxwt[87:80]))));
      layer7_out_rsci_idat_302_296 <= MUX_v_7_2_2(7'b0000000, (layer11_out_rsci_idat_mxwt[302:296]),
          ($signed(8'b00000000) < $signed((layer11_out_rsci_idat_mxwt[303:296]))));
      layer7_out_rsci_idat_94_88 <= MUX_v_7_2_2(7'b0000000, (layer11_out_rsci_idat_mxwt[94:88]),
          ($signed(8'b00000000) < $signed((layer11_out_rsci_idat_mxwt[95:88]))));
      layer7_out_rsci_idat_294_288 <= MUX_v_7_2_2(7'b0000000, (layer11_out_rsci_idat_mxwt[294:288]),
          ($signed(8'b00000000) < $signed((layer11_out_rsci_idat_mxwt[295:288]))));
      layer7_out_rsci_idat_102_96 <= MUX_v_7_2_2(7'b0000000, (layer11_out_rsci_idat_mxwt[102:96]),
          ($signed(8'b00000000) < $signed((layer11_out_rsci_idat_mxwt[103:96]))));
      layer7_out_rsci_idat_286_280 <= MUX_v_7_2_2(7'b0000000, (layer11_out_rsci_idat_mxwt[286:280]),
          ($signed(8'b00000000) < $signed((layer11_out_rsci_idat_mxwt[287:280]))));
      layer7_out_rsci_idat_110_104 <= MUX_v_7_2_2(7'b0000000, (layer11_out_rsci_idat_mxwt[110:104]),
          ($signed(8'b00000000) < $signed((layer11_out_rsci_idat_mxwt[111:104]))));
      layer7_out_rsci_idat_278_272 <= MUX_v_7_2_2(7'b0000000, (layer11_out_rsci_idat_mxwt[278:272]),
          ($signed(8'b00000000) < $signed((layer11_out_rsci_idat_mxwt[279:272]))));
      layer7_out_rsci_idat_118_112 <= MUX_v_7_2_2(7'b0000000, (layer11_out_rsci_idat_mxwt[118:112]),
          ($signed(8'b00000000) < $signed((layer11_out_rsci_idat_mxwt[119:112]))));
      layer7_out_rsci_idat_270_264 <= MUX_v_7_2_2(7'b0000000, (layer11_out_rsci_idat_mxwt[270:264]),
          ($signed(8'b00000000) < $signed((layer11_out_rsci_idat_mxwt[271:264]))));
      layer7_out_rsci_idat_126_120 <= MUX_v_7_2_2(7'b0000000, (layer11_out_rsci_idat_mxwt[126:120]),
          ($signed(8'b00000000) < $signed((layer11_out_rsci_idat_mxwt[127:120]))));
      layer7_out_rsci_idat_262_256 <= MUX_v_7_2_2(7'b0000000, (layer11_out_rsci_idat_mxwt[262:256]),
          ($signed(8'b00000000) < $signed((layer11_out_rsci_idat_mxwt[263:256]))));
      layer7_out_rsci_idat_134_128 <= MUX_v_7_2_2(7'b0000000, (layer11_out_rsci_idat_mxwt[134:128]),
          ($signed(8'b00000000) < $signed((layer11_out_rsci_idat_mxwt[135:128]))));
      layer7_out_rsci_idat_254_248 <= MUX_v_7_2_2(7'b0000000, (layer11_out_rsci_idat_mxwt[254:248]),
          ($signed(8'b00000000) < $signed((layer11_out_rsci_idat_mxwt[255:248]))));
      layer7_out_rsci_idat_142_136 <= MUX_v_7_2_2(7'b0000000, (layer11_out_rsci_idat_mxwt[142:136]),
          ($signed(8'b00000000) < $signed((layer11_out_rsci_idat_mxwt[143:136]))));
      layer7_out_rsci_idat_246_240 <= MUX_v_7_2_2(7'b0000000, (layer11_out_rsci_idat_mxwt[246:240]),
          ($signed(8'b00000000) < $signed((layer11_out_rsci_idat_mxwt[247:240]))));
      layer7_out_rsci_idat_150_144 <= MUX_v_7_2_2(7'b0000000, (layer11_out_rsci_idat_mxwt[150:144]),
          ($signed(8'b00000000) < $signed((layer11_out_rsci_idat_mxwt[151:144]))));
      layer7_out_rsci_idat_238_232 <= MUX_v_7_2_2(7'b0000000, (layer11_out_rsci_idat_mxwt[238:232]),
          ($signed(8'b00000000) < $signed((layer11_out_rsci_idat_mxwt[239:232]))));
      layer7_out_rsci_idat_158_152 <= MUX_v_7_2_2(7'b0000000, (layer11_out_rsci_idat_mxwt[158:152]),
          ($signed(8'b00000000) < $signed((layer11_out_rsci_idat_mxwt[159:152]))));
      layer7_out_rsci_idat_230_224 <= MUX_v_7_2_2(7'b0000000, (layer11_out_rsci_idat_mxwt[230:224]),
          ($signed(8'b00000000) < $signed((layer11_out_rsci_idat_mxwt[231:224]))));
      layer7_out_rsci_idat_166_160 <= MUX_v_7_2_2(7'b0000000, (layer11_out_rsci_idat_mxwt[166:160]),
          ($signed(8'b00000000) < $signed((layer11_out_rsci_idat_mxwt[167:160]))));
      layer7_out_rsci_idat_222_216 <= MUX_v_7_2_2(7'b0000000, (layer11_out_rsci_idat_mxwt[222:216]),
          ($signed(8'b00000000) < $signed((layer11_out_rsci_idat_mxwt[223:216]))));
      layer7_out_rsci_idat_174_168 <= MUX_v_7_2_2(7'b0000000, (layer11_out_rsci_idat_mxwt[174:168]),
          ($signed(8'b00000000) < $signed((layer11_out_rsci_idat_mxwt[175:168]))));
      layer7_out_rsci_idat_214_208 <= MUX_v_7_2_2(7'b0000000, (layer11_out_rsci_idat_mxwt[214:208]),
          ($signed(8'b00000000) < $signed((layer11_out_rsci_idat_mxwt[215:208]))));
      layer7_out_rsci_idat_182_176 <= MUX_v_7_2_2(7'b0000000, (layer11_out_rsci_idat_mxwt[182:176]),
          ($signed(8'b00000000) < $signed((layer11_out_rsci_idat_mxwt[183:176]))));
      layer7_out_rsci_idat_206_200 <= MUX_v_7_2_2(7'b0000000, (layer11_out_rsci_idat_mxwt[206:200]),
          ($signed(8'b00000000) < $signed((layer11_out_rsci_idat_mxwt[207:200]))));
      layer7_out_rsci_idat_190_184 <= MUX_v_7_2_2(7'b0000000, (layer11_out_rsci_idat_mxwt[190:184]),
          ($signed(8'b00000000) < $signed((layer11_out_rsci_idat_mxwt[191:184]))));
      layer7_out_rsci_idat_198_192 <= MUX_v_7_2_2(7'b0000000, (layer11_out_rsci_idat_mxwt[198:192]),
          ($signed(8'b00000000) < $signed((layer11_out_rsci_idat_mxwt[199:192]))));
    end
  end

  function automatic  MUX_s_1_2_2;
    input  input_0;
    input  input_1;
    input  sel;
    reg  result;
  begin
    case (sel)
      1'b0 : begin
        result = input_0;
      end
      default : begin
        result = input_1;
      end
    endcase
    MUX_s_1_2_2 = result;
  end
  endfunction


  function automatic [6:0] MUX_v_7_2_2;
    input [6:0] input_0;
    input [6:0] input_1;
    input  sel;
    reg [6:0] result;
  begin
    case (sel)
      1'b0 : begin
        result = input_0;
      end
      default : begin
        result = input_1;
      end
    endcase
    MUX_v_7_2_2 = result;
  end
  endfunction

endmodule

// ------------------------------------------------------------------
//  Design Unit:    gemm_fc3_stage_core
// ------------------------------------------------------------------


module gemm_fc3_stage_core (
  clk, rst, layer7_out_rsc_dat, layer7_out_rsc_vld, layer7_out_rsc_rdy, layer12_out_rsc_dat,
      layer12_out_rsc_vld, layer12_out_rsc_rdy
);
  input clk;
  input rst;
  input [383:0] layer7_out_rsc_dat;
  input layer7_out_rsc_vld;
  output layer7_out_rsc_rdy;
  output [79:0] layer12_out_rsc_dat;
  output layer12_out_rsc_vld;
  input layer12_out_rsc_rdy;


  // Interconnect Declarations
  wire core_wen;
  wire core_wten;
  wire layer7_out_rsci_wen_comp;
  wire layer7_out_rsci_ivld;
  wire layer7_out_rsci_ivld_oreg;
  wire [383:0] layer7_out_rsci_idat_mxwt;
  wire layer12_out_rsci_wen_comp;
  reg [79:0] layer12_out_rsci_idat;
  wire [79:0] gemm_rsci_c_row_mxwt;
  wire gemm_rsci_out_valid_mxwt;
  wire [1:0] fsm_output;
  reg nnet_gemm_128x64_48_10_w2_stream_const_weights_relu2_t_result_t_config12_row_0_sva;
  wire RUN_feed_land_lpi_2_dfm_1;
  reg [3:0] nnet_gemm_128x64_48_10_w2_stream_const_weights_relu2_t_result_t_config12_phase_3_0_sva;
  reg RUN_stage_0;
  reg RUN_stage_0_3;
  reg RUN_stage_0_2;
  reg reg_layer7_out_rsci_oswt_cse;
  reg reg_layer12_out_rsci_oswt_cse;
  wire [4:0] RUN_step_4_0_sva_2;
  wire [5:0] nl_RUN_step_4_0_sva_2;
  reg RUN_feed_land_lpi_2_dfm_1_1;
  reg [4:0] RUN_step_4_0_sva;
  wire nnet_gemm_stream_const_weights_relu2_t_result_t_config12_constexpr_if_if_nnet_gemm_stream_const_weights_relu2_t_result_t_config12_constexpr_if_if_and_1_cse;

  wire[3:0] RUN_qelse_acc_nl;
  wire[4:0] nl_RUN_qelse_acc_nl;
  wire RUN_RUN_nand_nl;

  // Interconnect Declarations for Component Instantiations 
  wire [383:0] nl_gemm_fc3_stage_core_gemm_rsci_inst_gemm_rsci_a_row_core;
  assign nl_gemm_fc3_stage_core_gemm_rsci_inst_gemm_rsci_a_row_core = MUX_v_384_2_2(384'b000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000,
      layer7_out_rsci_idat_mxwt, RUN_feed_land_lpi_2_dfm_1_1);
  wire  nl_gemm_fc3_stage_core_core_fsm_inst_RUN_C_0_tr0;
  assign nl_gemm_fc3_stage_core_core_fsm_inst_RUN_C_0_tr0 = ~(RUN_stage_0 | RUN_stage_0_3
      | RUN_stage_0_2);
  gemm_fc3_stage_core_layer7_out_rsci gemm_fc3_stage_core_layer7_out_rsci_inst (
      .clk(clk),
      .rst(rst),
      .layer7_out_rsc_dat(layer7_out_rsc_dat),
      .layer7_out_rsc_vld(layer7_out_rsc_vld),
      .layer7_out_rsc_rdy(layer7_out_rsc_rdy),
      .core_wen(core_wen),
      .layer7_out_rsci_oswt(reg_layer7_out_rsci_oswt_cse),
      .layer7_out_rsci_wen_comp(layer7_out_rsci_wen_comp),
      .layer7_out_rsci_ivld(layer7_out_rsci_ivld),
      .layer7_out_rsci_ivld_oreg(layer7_out_rsci_ivld_oreg),
      .layer7_out_rsci_idat_mxwt(layer7_out_rsci_idat_mxwt)
    );
  gemm_fc3_stage_core_wait_dp gemm_fc3_stage_core_wait_dp_inst (
      .clk(clk),
      .rst(rst),
      .layer7_out_rsci_ivld(layer7_out_rsci_ivld),
      .layer7_out_rsci_ivld_oreg(layer7_out_rsci_ivld_oreg)
    );
  gemm_fc3_stage_core_layer12_out_rsci gemm_fc3_stage_core_layer12_out_rsci_inst
      (
      .clk(clk),
      .rst(rst),
      .layer12_out_rsc_dat(layer12_out_rsc_dat),
      .layer12_out_rsc_vld(layer12_out_rsc_vld),
      .layer12_out_rsc_rdy(layer12_out_rsc_rdy),
      .core_wen(core_wen),
      .layer12_out_rsci_oswt(reg_layer12_out_rsci_oswt_cse),
      .layer12_out_rsci_wen_comp(layer12_out_rsci_wen_comp),
      .layer12_out_rsci_idat(layer12_out_rsci_idat)
    );
  gemm_fc3_stage_core_gemm_rsci gemm_fc3_stage_core_gemm_rsci_inst (
      .clk(clk),
      .rst(rst),
      .core_wen(core_wen),
      .core_wten(core_wten),
      .gemm_rsci_oswt(RUN_stage_0_3),
      .gemm_rsci_a_row_core(nl_gemm_fc3_stage_core_gemm_rsci_inst_gemm_rsci_a_row_core[383:0]),
      .gemm_rsci_in_valid_core(RUN_feed_land_lpi_2_dfm_1_1),
      .gemm_rsci_c_row_mxwt(gemm_rsci_c_row_mxwt),
      .gemm_rsci_out_valid_mxwt(gemm_rsci_out_valid_mxwt),
      .gemm_rsci_oswt_pff(nnet_gemm_stream_const_weights_relu2_t_result_t_config12_constexpr_if_if_nnet_gemm_stream_const_weights_relu2_t_result_t_config12_constexpr_if_if_and_1_cse)
    );
  gemm_fc3_stage_core_staller gemm_fc3_stage_core_staller_inst (
      .clk(clk),
      .rst(rst),
      .core_wen(core_wen),
      .core_wten(core_wten),
      .layer7_out_rsci_wen_comp(layer7_out_rsci_wen_comp),
      .layer12_out_rsci_wen_comp(layer12_out_rsci_wen_comp)
    );
  gemm_fc3_stage_core_core_fsm gemm_fc3_stage_core_core_fsm_inst (
      .clk(clk),
      .rst(rst),
      .core_wen(core_wen),
      .fsm_output(fsm_output),
      .RUN_C_0_tr0(nl_gemm_fc3_stage_core_core_fsm_inst_RUN_C_0_tr0)
    );
  assign nnet_gemm_stream_const_weights_relu2_t_result_t_config12_constexpr_if_if_nnet_gemm_stream_const_weights_relu2_t_result_t_config12_constexpr_if_if_and_1_cse
      = RUN_stage_0_2 & (fsm_output[1]);
  assign nl_RUN_step_4_0_sva_2 = RUN_step_4_0_sva + 5'b00001;
  assign RUN_step_4_0_sva_2 = nl_RUN_step_4_0_sva_2[4:0];
  assign RUN_feed_land_lpi_2_dfm_1 = ~(nnet_gemm_128x64_48_10_w2_stream_const_weights_relu2_t_result_t_config12_row_0_sva
      | (nnet_gemm_128x64_48_10_w2_stream_const_weights_relu2_t_result_t_config12_phase_3_0_sva!=4'b0000));
  always @(posedge clk) begin
    if ( core_wen & (~((~(RUN_stage_0_3 & gemm_rsci_out_valid_mxwt)) | (fsm_output[0])))
        ) begin
      layer12_out_rsci_idat <= gemm_rsci_c_row_mxwt;
    end
  end
  always @(posedge clk) begin
    if ( rst ) begin
      RUN_stage_0 <= 1'b0;
    end
    else if ( core_wen & (~((~(RUN_stage_0 & (RUN_step_4_0_sva_2==5'b10101))) & (fsm_output[1])))
        ) begin
      RUN_stage_0 <= ~ (fsm_output[1]);
    end
  end
  always @(posedge clk) begin
    if ( core_wen ) begin
      RUN_step_4_0_sva <= MUX_v_5_2_2(5'b00000, RUN_step_4_0_sva_2, (fsm_output[1]));
    end
  end
  always @(posedge clk) begin
    if ( rst ) begin
      nnet_gemm_128x64_48_10_w2_stream_const_weights_relu2_t_result_t_config12_phase_3_0_sva
          <= 4'b0000;
      nnet_gemm_128x64_48_10_w2_stream_const_weights_relu2_t_result_t_config12_row_0_sva
          <= 1'b0;
      RUN_stage_0_2 <= 1'b0;
      RUN_stage_0_3 <= 1'b0;
      reg_layer7_out_rsci_oswt_cse <= 1'b0;
      reg_layer12_out_rsci_oswt_cse <= 1'b0;
      RUN_feed_land_lpi_2_dfm_1_1 <= 1'b0;
    end
    else if ( core_wen ) begin
      nnet_gemm_128x64_48_10_w2_stream_const_weights_relu2_t_result_t_config12_phase_3_0_sva
          <= RUN_qelse_acc_nl & (signext_4_1(RUN_RUN_nand_nl)) & (signext_4_1(fsm_output[1]));
      nnet_gemm_128x64_48_10_w2_stream_const_weights_relu2_t_result_t_config12_row_0_sva
          <= (nnet_gemm_128x64_48_10_w2_stream_const_weights_relu2_t_result_t_config12_row_0_sva
          | RUN_feed_land_lpi_2_dfm_1) & (fsm_output[1]);
      RUN_stage_0_2 <= RUN_stage_0 & (fsm_output[1]);
      RUN_stage_0_3 <= nnet_gemm_stream_const_weights_relu2_t_result_t_config12_constexpr_if_if_nnet_gemm_stream_const_weights_relu2_t_result_t_config12_constexpr_if_if_and_1_cse;
      reg_layer7_out_rsci_oswt_cse <= RUN_stage_0 & (~ nnet_gemm_128x64_48_10_w2_stream_const_weights_relu2_t_result_t_config12_row_0_sva)
          & (nnet_gemm_128x64_48_10_w2_stream_const_weights_relu2_t_result_t_config12_phase_3_0_sva==4'b0000)
          & (fsm_output[1]);
      reg_layer12_out_rsci_oswt_cse <= RUN_stage_0_3 & gemm_rsci_out_valid_mxwt &
          (fsm_output[1]);
      RUN_feed_land_lpi_2_dfm_1_1 <= RUN_feed_land_lpi_2_dfm_1;
    end
  end
  assign nl_RUN_qelse_acc_nl = nnet_gemm_128x64_48_10_w2_stream_const_weights_relu2_t_result_t_config12_phase_3_0_sva
      + 4'b0001;
  assign RUN_qelse_acc_nl = nl_RUN_qelse_acc_nl[3:0];
  assign RUN_RUN_nand_nl = ~((nnet_gemm_128x64_48_10_w2_stream_const_weights_relu2_t_result_t_config12_phase_3_0_sva==4'b1001));

  function automatic [383:0] MUX_v_384_2_2;
    input [383:0] input_0;
    input [383:0] input_1;
    input  sel;
    reg [383:0] result;
  begin
    case (sel)
      1'b0 : begin
        result = input_0;
      end
      default : begin
        result = input_1;
      end
    endcase
    MUX_v_384_2_2 = result;
  end
  endfunction


  function automatic [4:0] MUX_v_5_2_2;
    input [4:0] input_0;
    input [4:0] input_1;
    input  sel;
    reg [4:0] result;
  begin
    case (sel)
      1'b0 : begin
        result = input_0;
      end
      default : begin
        result = input_1;
      end
    endcase
    MUX_v_5_2_2 = result;
  end
  endfunction


  function automatic [3:0] signext_4_1;
    input  vector;
  begin
    signext_4_1= {{3{vector}}, vector};
  end
  endfunction

endmodule

// ------------------------------------------------------------------
//  Design Unit:    gemm_fc1_stage
// ------------------------------------------------------------------


module gemm_fc1_stage (
  clk, rst, x_rsc_dat, x_rsc_vld, x_rsc_rdy, layer10_out_rsc_dat, layer10_out_rsc_vld,
      layer10_out_rsc_rdy
);
  input clk;
  input rst;
  input [767:0] x_rsc_dat;
  input x_rsc_vld;
  output x_rsc_rdy;
  output [1279:0] layer10_out_rsc_dat;
  output layer10_out_rsc_vld;
  input layer10_out_rsc_rdy;



  // Interconnect Declarations for Component Instantiations 
  gemm_fc1_stage_core gemm_fc1_stage_core_inst (
      .clk(clk),
      .rst(rst),
      .x_rsc_dat(x_rsc_dat),
      .x_rsc_vld(x_rsc_vld),
      .x_rsc_rdy(x_rsc_rdy),
      .layer10_out_rsc_dat(layer10_out_rsc_dat),
      .layer10_out_rsc_vld(layer10_out_rsc_vld),
      .layer10_out_rsc_rdy(layer10_out_rsc_rdy)
    );
endmodule

// ------------------------------------------------------------------
//  Design Unit:    gemm_fc2_stage
// ------------------------------------------------------------------


module gemm_fc2_stage (
  clk, rst, layer10_out_rsc_dat, layer10_out_rsc_vld, layer10_out_rsc_rdy, layer11_out_rsc_dat,
      layer11_out_rsc_vld, layer11_out_rsc_rdy
);
  input clk;
  input rst;
  input [1279:0] layer10_out_rsc_dat;
  input layer10_out_rsc_vld;
  output layer10_out_rsc_rdy;
  output [383:0] layer11_out_rsc_dat;
  output layer11_out_rsc_vld;
  input layer11_out_rsc_rdy;



  // Interconnect Declarations for Component Instantiations 
  gemm_fc2_stage_core gemm_fc2_stage_core_inst (
      .clk(clk),
      .rst(rst),
      .layer10_out_rsc_dat(layer10_out_rsc_dat),
      .layer10_out_rsc_vld(layer10_out_rsc_vld),
      .layer10_out_rsc_rdy(layer10_out_rsc_rdy),
      .layer11_out_rsc_dat(layer11_out_rsc_dat),
      .layer11_out_rsc_vld(layer11_out_rsc_vld),
      .layer11_out_rsc_rdy(layer11_out_rsc_rdy)
    );
endmodule

// ------------------------------------------------------------------
//  Design Unit:    relu2_stage
// ------------------------------------------------------------------


module relu2_stage (
  clk, rst, layer11_out_rsc_dat, layer11_out_rsc_vld, layer11_out_rsc_rdy, layer7_out_rsc_dat,
      layer7_out_rsc_vld, layer7_out_rsc_rdy
);
  input clk;
  input rst;
  input [383:0] layer11_out_rsc_dat;
  input layer11_out_rsc_vld;
  output layer11_out_rsc_rdy;
  output [383:0] layer7_out_rsc_dat;
  output layer7_out_rsc_vld;
  input layer7_out_rsc_rdy;



  // Interconnect Declarations for Component Instantiations 
  relu2_stage_core relu2_stage_core_inst (
      .clk(clk),
      .rst(rst),
      .layer11_out_rsc_dat(layer11_out_rsc_dat),
      .layer11_out_rsc_vld(layer11_out_rsc_vld),
      .layer11_out_rsc_rdy(layer11_out_rsc_rdy),
      .layer7_out_rsc_dat(layer7_out_rsc_dat),
      .layer7_out_rsc_vld(layer7_out_rsc_vld),
      .layer7_out_rsc_rdy(layer7_out_rsc_rdy)
    );
endmodule

// ------------------------------------------------------------------
//  Design Unit:    gemm_fc3_stage
// ------------------------------------------------------------------


module gemm_fc3_stage (
  clk, rst, layer7_out_rsc_dat, layer7_out_rsc_vld, layer7_out_rsc_rdy, layer12_out_rsc_dat,
      layer12_out_rsc_vld, layer12_out_rsc_rdy
);
  input clk;
  input rst;
  input [383:0] layer7_out_rsc_dat;
  input layer7_out_rsc_vld;
  output layer7_out_rsc_rdy;
  output [79:0] layer12_out_rsc_dat;
  output layer12_out_rsc_vld;
  input layer12_out_rsc_rdy;



  // Interconnect Declarations for Component Instantiations 
  gemm_fc3_stage_core gemm_fc3_stage_core_inst (
      .clk(clk),
      .rst(rst),
      .layer7_out_rsc_dat(layer7_out_rsc_dat),
      .layer7_out_rsc_vld(layer7_out_rsc_vld),
      .layer7_out_rsc_rdy(layer7_out_rsc_rdy),
      .layer12_out_rsc_dat(layer12_out_rsc_dat),
      .layer12_out_rsc_vld(layer12_out_rsc_vld),
      .layer12_out_rsc_rdy(layer12_out_rsc_rdy)
    );
endmodule

// ------------------------------------------------------------------
//  Design Unit:    myproject_struct
// ------------------------------------------------------------------


module myproject_struct (
  clk, rst, x_rsc_dat_data, x_rsc_vld, x_rsc_rdy, layer12_out_rsc_dat_data, layer12_out_rsc_vld,
      layer12_out_rsc_rdy
);
  input clk;
  input rst;
  input [767:0] x_rsc_dat_data;
  input x_rsc_vld;
  output x_rsc_rdy;
  output [79:0] layer12_out_rsc_dat_data;
  output layer12_out_rsc_vld;
  input layer12_out_rsc_rdy;


  // Interconnect Declarations
  wire [1279:0] layer10_out_rsc_dat_n_gemm_fc1_stage_inst;
  wire layer10_out_rsc_rdy_n_gemm_fc1_stage_inst;
  wire [1279:0] layer10_out_rsc_dat_n_gemm_fc2_stage_inst;
  wire layer10_out_rsc_vld_n_gemm_fc2_stage_inst;
  wire [383:0] layer11_out_rsc_dat_n_gemm_fc2_stage_inst;
  wire layer11_out_rsc_rdy_n_gemm_fc2_stage_inst;
  wire [383:0] layer11_out_rsc_dat_n_relu2_stage_inst;
  wire layer11_out_rsc_vld_n_relu2_stage_inst;
  wire [383:0] layer7_out_rsc_dat_n_relu2_stage_inst;
  wire layer7_out_rsc_rdy_n_relu2_stage_inst;
  wire [383:0] layer7_out_rsc_dat_n_gemm_fc3_stage_inst;
  wire layer7_out_rsc_vld_n_gemm_fc3_stage_inst;
  wire [79:0] layer12_out_rsc_dat_n_gemm_fc3_stage_inst;
  wire x_rsc_rdy_n_gemm_fc1_stage_inst_bud;
  wire layer10_out_rsc_vld_n_gemm_fc1_stage_inst_bud;
  wire layer10_out_rsc_rdy_n_gemm_fc2_stage_inst_bud;
  wire layer11_out_rsc_vld_n_gemm_fc2_stage_inst_bud;
  wire layer11_out_rsc_rdy_n_relu2_stage_inst_bud;
  wire layer7_out_rsc_vld_n_relu2_stage_inst_bud;
  wire layer7_out_rsc_rdy_n_gemm_fc3_stage_inst_bud;
  wire layer12_out_rsc_vld_n_gemm_fc3_stage_inst_bud;
  wire layer10_out_unc_2;
  wire layer10_out_idle;
  wire layer11_out_unc_2;
  wire layer11_out_idle;
  wire layer7_out_unc_2;
  wire layer7_out_idle;


  // Interconnect Declarations for Component Instantiations 
  ccs_pipe_v6 #(.rscid(32'sd34),
  .width(32'sd1280),
  .sz_width(32'sd1),
  .fifo_sz(32'sd1),
  .log2_sz(32'sd0),
  .ph_clk(32'sd1),
  .ph_en(32'sd0),
  .ph_arst(32'sd0),
  .ph_srst(32'sd1)) layer10_out_cns_pipe (
      .clk(clk),
      .en(1'b0),
      .arst(1'b1),
      .srst(rst),
      .din_rdy(layer10_out_rsc_rdy_n_gemm_fc1_stage_inst),
      .din_vld(layer10_out_rsc_vld_n_gemm_fc1_stage_inst_bud),
      .din(layer10_out_rsc_dat_n_gemm_fc1_stage_inst),
      .dout_rdy(layer10_out_rsc_rdy_n_gemm_fc2_stage_inst_bud),
      .dout_vld(layer10_out_rsc_vld_n_gemm_fc2_stage_inst),
      .dout(layer10_out_rsc_dat_n_gemm_fc2_stage_inst),
      .sz(layer10_out_unc_2),
      .sz_req(1'b0),
      .is_idle(layer10_out_idle)
    );
  ccs_pipe_v6 #(.rscid(32'sd35),
  .width(32'sd384),
  .sz_width(32'sd1),
  .fifo_sz(32'sd1),
  .log2_sz(32'sd0),
  .ph_clk(32'sd1),
  .ph_en(32'sd0),
  .ph_arst(32'sd0),
  .ph_srst(32'sd1)) layer11_out_cns_pipe (
      .clk(clk),
      .en(1'b0),
      .arst(1'b1),
      .srst(rst),
      .din_rdy(layer11_out_rsc_rdy_n_gemm_fc2_stage_inst),
      .din_vld(layer11_out_rsc_vld_n_gemm_fc2_stage_inst_bud),
      .din(layer11_out_rsc_dat_n_gemm_fc2_stage_inst),
      .dout_rdy(layer11_out_rsc_rdy_n_relu2_stage_inst_bud),
      .dout_vld(layer11_out_rsc_vld_n_relu2_stage_inst),
      .dout(layer11_out_rsc_dat_n_relu2_stage_inst),
      .sz(layer11_out_unc_2),
      .sz_req(1'b0),
      .is_idle(layer11_out_idle)
    );
  ccs_pipe_v6 #(.rscid(32'sd36),
  .width(32'sd384),
  .sz_width(32'sd1),
  .fifo_sz(32'sd1),
  .log2_sz(32'sd0),
  .ph_clk(32'sd1),
  .ph_en(32'sd0),
  .ph_arst(32'sd0),
  .ph_srst(32'sd1)) layer7_out_cns_pipe (
      .clk(clk),
      .en(1'b0),
      .arst(1'b1),
      .srst(rst),
      .din_rdy(layer7_out_rsc_rdy_n_relu2_stage_inst),
      .din_vld(layer7_out_rsc_vld_n_relu2_stage_inst_bud),
      .din(layer7_out_rsc_dat_n_relu2_stage_inst),
      .dout_rdy(layer7_out_rsc_rdy_n_gemm_fc3_stage_inst_bud),
      .dout_vld(layer7_out_rsc_vld_n_gemm_fc3_stage_inst),
      .dout(layer7_out_rsc_dat_n_gemm_fc3_stage_inst),
      .sz(layer7_out_unc_2),
      .sz_req(1'b0),
      .is_idle(layer7_out_idle)
    );
  gemm_fc1_stage gemm_fc1_stage_inst (
      .clk(clk),
      .rst(rst),
      .x_rsc_dat(x_rsc_dat_data),
      .x_rsc_vld(x_rsc_vld),
      .x_rsc_rdy(x_rsc_rdy_n_gemm_fc1_stage_inst_bud),
      .layer10_out_rsc_dat(layer10_out_rsc_dat_n_gemm_fc1_stage_inst),
      .layer10_out_rsc_vld(layer10_out_rsc_vld_n_gemm_fc1_stage_inst_bud),
      .layer10_out_rsc_rdy(layer10_out_rsc_rdy_n_gemm_fc1_stage_inst)
    );
  gemm_fc2_stage gemm_fc2_stage_inst (
      .clk(clk),
      .rst(rst),
      .layer10_out_rsc_dat(layer10_out_rsc_dat_n_gemm_fc2_stage_inst),
      .layer10_out_rsc_vld(layer10_out_rsc_vld_n_gemm_fc2_stage_inst),
      .layer10_out_rsc_rdy(layer10_out_rsc_rdy_n_gemm_fc2_stage_inst_bud),
      .layer11_out_rsc_dat(layer11_out_rsc_dat_n_gemm_fc2_stage_inst),
      .layer11_out_rsc_vld(layer11_out_rsc_vld_n_gemm_fc2_stage_inst_bud),
      .layer11_out_rsc_rdy(layer11_out_rsc_rdy_n_gemm_fc2_stage_inst)
    );
  relu2_stage relu2_stage_inst (
      .clk(clk),
      .rst(rst),
      .layer11_out_rsc_dat(layer11_out_rsc_dat_n_relu2_stage_inst),
      .layer11_out_rsc_vld(layer11_out_rsc_vld_n_relu2_stage_inst),
      .layer11_out_rsc_rdy(layer11_out_rsc_rdy_n_relu2_stage_inst_bud),
      .layer7_out_rsc_dat(layer7_out_rsc_dat_n_relu2_stage_inst),
      .layer7_out_rsc_vld(layer7_out_rsc_vld_n_relu2_stage_inst_bud),
      .layer7_out_rsc_rdy(layer7_out_rsc_rdy_n_relu2_stage_inst)
    );
  gemm_fc3_stage gemm_fc3_stage_inst (
      .clk(clk),
      .rst(rst),
      .layer7_out_rsc_dat(layer7_out_rsc_dat_n_gemm_fc3_stage_inst),
      .layer7_out_rsc_vld(layer7_out_rsc_vld_n_gemm_fc3_stage_inst),
      .layer7_out_rsc_rdy(layer7_out_rsc_rdy_n_gemm_fc3_stage_inst_bud),
      .layer12_out_rsc_dat(layer12_out_rsc_dat_n_gemm_fc3_stage_inst),
      .layer12_out_rsc_vld(layer12_out_rsc_vld_n_gemm_fc3_stage_inst_bud),
      .layer12_out_rsc_rdy(layer12_out_rsc_rdy)
    );
  assign x_rsc_rdy = x_rsc_rdy_n_gemm_fc1_stage_inst_bud;
  assign layer12_out_rsc_dat_data = layer12_out_rsc_dat_n_gemm_fc3_stage_inst;
  assign layer12_out_rsc_vld = layer12_out_rsc_vld_n_gemm_fc3_stage_inst_bud;
endmodule

// ------------------------------------------------------------------
//  Design Unit:    myproject
// ------------------------------------------------------------------


module myproject (
  clk, rst, x_rsc_dat, x_rsc_vld, x_rsc_rdy, layer12_out_rsc_dat, layer12_out_rsc_vld,
      layer12_out_rsc_rdy
);
  input clk;
  input rst;
  input [767:0] x_rsc_dat;
  input x_rsc_vld;
  output x_rsc_rdy;
  output [79:0] layer12_out_rsc_dat;
  output layer12_out_rsc_vld;
  input layer12_out_rsc_rdy;


  // Interconnect Declarations
  wire [79:0] layer12_out_rsc_dat_data;


  // Interconnect Declarations for Component Instantiations 
  myproject_struct myproject_struct_inst (
      .clk(clk),
      .rst(rst),
      .x_rsc_dat_data(x_rsc_dat),
      .x_rsc_vld(x_rsc_vld),
      .x_rsc_rdy(x_rsc_rdy),
      .layer12_out_rsc_dat_data(layer12_out_rsc_dat_data),
      .layer12_out_rsc_vld(layer12_out_rsc_vld),
      .layer12_out_rsc_rdy(layer12_out_rsc_rdy)
    );
  assign layer12_out_rsc_dat = layer12_out_rsc_dat_data;
endmodule




//------> gemm_pkg/rtl_sim/gemm_top.v 
// ============================================================================
// gemm_top.v — GEMM: V x H `dpe` tiles in lock-step, a bit-serial mod-256 tree over the V row tiles of each column,
// and an output register. Simulation twin.
//
// Contract: v3/ip/gemm/spec.md (the bit-plane pass, 2026-10-22/23). Rewritten 2026-10-23 from the v2-derived module
// (git show 8acf73c:v3/ip/gemm/rtl/sim/gemm_top.v): the values are v2's (Y = the low byte of the sum of the V tiles'
// REGULAR bytes), the interface and the timing are the bit-plane ones.
//
//     Y[M,N] = trunc8(X[M,K] W[K,N]);  V = ceil(K/R) row tiles, H = ceil(N/C) column tiles
//
// Ports (spec §3):
//   act_in [V*ROWS_USED]   a row's burst: 8 plane words, LSB first, gapless, started in a cycle with MSB_SA_Ready;
//                          lane v = rows v*R .. v*R + ROWS_USED - 1 of the row (each tile's rows >= ROWS_USED are 0)
//   act_en                 the plane strobe, high in each of the burst's 8 cycles
//   weight_in, weight_en   one int8 weight per strobe, simulation twin only (the testbenches preload instead, R8)
//   MSB_SA_Ready           the AND of the tiles' ready (the burst port's credit)
//   data_out [H*COLS_USED] lane h = columns h*C .. of the row's result, 8 plane words; out_valid is the word valid
//   dpe_done               a pulse one cycle after the row's last output plane;  reg_full: a busy flag
//
// Timing (spec §5): output plane b of a row at drain_start + L_W + b, L_W = TREE_PIPE + 1 (the tree's registered
// levels, then the output register); dpe_done one cycle after plane 7. Back to back, a row every 10 cycles.
//
// The tree: per column, ceil(log2 V) registered levels of bit-serial full adders. A node adds its two input planes
// with its carry flip-flop; the carry is cleared at plane 0, and the carry out of plane 7 is dropped (mod 256). An odd
// input passes through, registered. The plane-0 marker travels with the planes, one register per level.
//
// The probe names `gen_v[v].gen_h[h].u_dpe` (weights, mode_q) are what the testbenches preload; keep them.
// ============================================================================

`timescale 1ns / 1ps

module gemm_top #(
    parameter K   = 128,   // reduction length
    parameter N   = 128,   // output width
    parameter R   = 256,   // dpe rows
    parameter C   = 256,   // dpe columns
    parameter P   = 8,     // bits per element = plane words per window
    // P29 pass extent: ROWS_USED = R, or K <= ROWS_USED <= R when V == 1; COLS_USED = C, or N <= COLS_USED <= C when
    // H == 1
    parameter ROWS_USED = R,
    parameter COLS_USED = C
) (
    input  wire clk,
    input  wire reset,
    input  wire [((K + R - 1) / R) * ROWS_USED - 1:0] act_in,
    input  wire act_en,
    input  wire [7:0] weight_in,
    input  wire weight_en,
    output wire MSB_SA_Ready,
    output wire [((N + C - 1) / C) * COLS_USED - 1:0] data_out,
    output reg  dpe_done,
    output reg  reg_full,
    output reg  out_valid
);

    localparam V  = (K + R - 1) / R;
    localparam H  = (N + C - 1) / C;
    localparam RU = ROWS_USED;
    localparam CU = COLS_USED;
    function integer clog2_fn;
        input integer val;
        integer i;
        begin
            clog2_fn = 0;
            for (i = val - 1; i > 0; i = i >> 1) clog2_fn = clog2_fn + 1;
        end
    endfunction
    localparam TREE_PIPE = (V > 1) ? clog2_fn(V) : 0;   // registered tree levels
    localparam NTILES    = V * H;
    localparam PW        = clog2_fn(P);                 // plane counter width

    // P29 extent guards (an elaboration error outside the allowed extents)
    generate
        if (ROWS_USED < 1 || ROWS_USED > R || COLS_USED < 1 || COLS_USED > C
            || (V > 1 && ROWS_USED != R) || (V == 1 && ROWS_USED < K)
            || (H > 1 && COLS_USED != C) || (H == 1 && COLS_USED < N))
        begin : g_bad_extent
            gemm_top_pass_extent_outside_domain u_bad ();
        end
    endgenerate

    // ------------------------------------------------------------------
    // 1 — weight demux (simulation twin only): one int8 weight per strobe; order v-major, then h, then row-major
    // ------------------------------------------------------------------
    wire [NTILES-1:0] tile_workload;
    integer wr_tile, wr_cnt;
    always @(posedge clk) begin
        if (reset) begin
            wr_tile <= 0;
            wr_cnt  <= 0;
        end else if (weight_en) begin
            if (wr_cnt == R * C - 1) begin
                wr_cnt  <= 0;
                wr_tile <= (wr_tile == NTILES - 1) ? 0 : wr_tile + 1;
            end else begin
                wr_cnt <= wr_cnt + 1;
            end
        end
    end

    genvar t;
    generate
        for (t = 0; t < NTILES; t = t + 1) begin : gen_wl
            assign tile_workload[t] = weight_en && (wr_tile == t);
        end
    endgenerate

    // ------------------------------------------------------------------
    // 2 — the tiles: lane v's planes go straight into the H tiles of row v
    // ------------------------------------------------------------------
    wire [C-1:0]      tile_dout [0:NTILES-1];
    wire [NTILES-1:0] tile_ready;
    wire [NTILES-1:0] tile_done;
    wire [NTILES-1:0] tile_regfull;
    wire [NTILES-1:0] tile_sad;
    wire [NTILES-1:0] tile_sabc;

    genvar gv, gh;
    generate
        for (gv = 0; gv < V; gv = gv + 1) begin : gen_v
            for (gh = 0; gh < H; gh = gh + 1) begin : gen_h
                wire [R-1:0] dpe_data_in = tile_workload[gv*H + gh] ? {{(R-8){1'b0}}, weight_in}
                                                                   : act_in[gv*RU +: RU];   // rows >= RU read 0
                dpe #(
                    .KERNEL_WIDTH(R),
                    .NUM_COLS(C),
                    .PRECISION(P),
                    .ROWS_USED(ROWS_USED),
                    .COLS_USED(COLS_USED)
                ) u_dpe (
                    .clk(clk),
                    .reset(reset),
                    .data_in(dpe_data_in),
                    .nl_dpe_control(2'b00),          // REGULAR
                    .shift_add_control(1'b0),
                    .w_buf_en(act_en),
                    .shift_add_bypass(1'b0),
                    .load_output_reg(1'b0),
                    .load_input_reg(tile_workload[gv*H + gh]),
                    .MSB_SA_Ready(tile_ready[gv*H + gh]),
                    .data_out(tile_dout[gv*H + gh]),
                    .dpe_done(tile_done[gv*H + gh]),
                    .reg_full(tile_regfull[gv*H + gh]),
                    .shift_add_done(tile_sad[gv*H + gh]),
                    .shift_add_bypass_ctrl(tile_sabc[gv*H + gh])
                );
            end
        end
    endgenerate

    assign MSB_SA_Ready = &tile_ready;

    // ------------------------------------------------------------------
    // 3 — the drain markers: the plane valid, plane 0 and the pass end, delayed one register per tree level
    // ------------------------------------------------------------------
    wire plane_v  = &tile_regfull;       // the tiles drain one plane per cycle, in lock-step
    wire pass_end = &tile_done;          // the cycle after the last drain plane
    reg  [PW-1:0] pcnt;                  // the drain plane's index
    always @(posedge clk) begin
        if (reset)        pcnt <= 0;
        else if (plane_v) pcnt <= pcnt + 1'b1;
    end
    wire plane_0 = plane_v && (pcnt == 0);

    wire [TREE_PIPE:0] valid_d, first_d, end_d;    // [s]: the markers at the output of tree level s (0: the tiles)
    assign valid_d[0] = plane_v;
    assign first_d[0] = plane_0;
    assign end_d[0]   = pass_end;
    genvar ms;
    generate
        for (ms = 1; ms <= TREE_PIPE; ms = ms + 1) begin : gen_mark
            reg v_q, f_q, e_q;
            always @(posedge clk) begin
                v_q <= reset ? 1'b0 : valid_d[ms-1];
                f_q <= reset ? 1'b0 : first_d[ms-1];
                e_q <= reset ? 1'b0 : end_d[ms-1];
            end
            assign valid_d[ms] = v_q;
            assign first_d[ms] = f_q;
            assign end_d[ms]   = e_q;
        end
    endgenerate

    // ------------------------------------------------------------------
    // 4 — the bit-serial mod-256 tree and the output register, per lane h: level s node k adds level s-1 nodes 2k and
    //     2k+1; tsum holds every level's node planes, level s node k at bits ((s*V + k)*CU) +: CU (level 0 = the tiles)
    // ------------------------------------------------------------------
    genvar th, ts, tk;
    generate
        for (th = 0; th < H; th = th + 1) begin : gen_lane
            wire [(TREE_PIPE+1)*V*CU-1:0] tsum;
            for (tk = 0; tk < V; tk = tk + 1) begin : gen_leaf
                assign tsum[tk*CU +: CU] = tile_dout[tk*H + th][CU-1:0];
            end
            for (ts = 1; ts <= TREE_PIPE; ts = ts + 1) begin : gen_lvl
                localparam integer NIN  = (V + (1 << (ts-1)) - 1) >> (ts-1);   // nodes at level ts-1
                localparam integer NOUT = (NIN + 1) >> 1;                       // nodes at level ts
                for (tk = 0; tk < NOUT; tk = tk + 1) begin : gen_node
                    reg [CU-1:0] s_q, c_q;               // the node's sum plane and its carries
                    wire [CU-1:0] a = tsum[((ts-1)*V + 2*tk)*CU +: CU];
                    if (2*tk + 1 < NIN) begin : gen_add
                        wire [CU-1:0] b   = tsum[((ts-1)*V + 2*tk + 1)*CU +: CU];
                        wire [CU-1:0] cin = first_d[ts-1] ? {CU{1'b0}} : c_q;   // cleared at plane 0
                        always @(posedge clk) begin
                            s_q <= a ^ b ^ cin;
                            c_q <= (a & b) | (a & cin) | (b & cin);
                        end
                    end else begin : gen_pass
                        always @(posedge clk) begin
                            s_q <= a;
                            c_q <= {CU{1'b0}};
                        end
                    end
                    assign tsum[(ts*V + tk)*CU +: CU] = s_q;
                end
                for (tk = NOUT; tk < V; tk = tk + 1) begin : gen_unused
                    assign tsum[(ts*V + tk)*CU +: CU] = {CU{1'b0}};
                end
            end
            // the output register: the root's plane (level TREE_PIPE, node 0); idle lanes read zero
            reg [CU-1:0] oq;
            always @(posedge clk) begin
                if (reset) oq <= {CU{1'b0}};
                else       oq <= valid_d[TREE_PIPE] ? tsum[(TREE_PIPE*V)*CU +: CU] : {CU{1'b0}};
            end
            assign data_out[th*CU +: CU] = oq;
        end
    endgenerate

    // ------------------------------------------------------------------
    // 5 — the output valid (the output register itself is in each lane's block above)
    // ------------------------------------------------------------------
    always @(posedge clk) out_valid <= reset ? 1'b0 : valid_d[TREE_PIPE];

    // ------------------------------------------------------------------
    // 6 — the pass end: dpe_done one cycle after the last output plane; reg_full from the first plane to it
    // ------------------------------------------------------------------
    always @(posedge clk) begin
        if (reset) begin
            dpe_done <= 1'b0;
            reg_full <= 1'b0;
        end else begin
            dpe_done <= end_d[TREE_PIPE];
            if (out_valid) reg_full <= 1'b1;
            if (dpe_done)  reg_full <= 1'b0;
        end
    end

endmodule

//------> gemm_pkg/rtl_sim/dpe_nldpe.v 
// ============================================================================
// dpe_nldpe.v — NL-DPE crossbar primitive, behavior model (simulation twin)
//
// Contract: v3/ip/xbar/spec.md (the row-parallel bit-plane interface, user 2026-10-21/22). Forked 2026-10-23 from
// v2's clean-room model (git show v2-final:v2/sim/rtl/dpe_nldpe.v; its sha256 is in tools/copies.lock and the
// LEDGER): the numeric contract is v2's, the interface and the timing are new.
//
// Ports (spec §3):
//   data_in [R]   during a burst, bit r = bit b of x_r, plane b in the burst's cycle b (LSB first, gapless)
//   w_buf_en      the plane strobe: high in each of a burst's P cycles; the first only with MSB_SA_Ready high
//   data_out [C]  during the drain, bit c = bit b of output byte c, plane b in the drain's cycle b
//   reg_full      high in each of the drain's P cycles (the drain's word valid)
//   MSB_SA_Ready  high from reset and during a burst; low from load_start + P to the ACAM; high again from ACAM + 1
//   dpe_done      a pulse one cycle after the drain's last plane;  shift_add_done: one cycle after the MSB fire
//   load_input_reg + data_in[7:0]: the weight strobe (one int8 weight per cycle, row-major), simulation twin only;
//   nl_dpe_control is latched into mode_q on the weight strobes. The testbenches preload `weights` and `mode_q`
//   through the hierarchy instead (PLAN R8); those two names are frozen.
//
// Pass (spec §4), for a burst whose plane 0 arrives at ls:
//   planes ls .. ls+7; plane b fires at ls+1+b (acc += s_b << b, the MSB subtracted); msb_fire = ls+8;
//   ACAM at ls+9 (obuf <= the mode form of acc); drain planes ls+10 .. ls+17; dpe_done at ls+18;
//   MSB_SA_Ready low at ls+8 and ls+9, high from ls+10: back to back, a pass every P + 2 = 10 cycles.
// The output register never binds under the burst rule (the next ACAM is at least 10 cycles later); a drain still
// running at an ACAM sets `err`.
//
// Numeric contract (v2): int8 weights and activations, an exact integer MAC into a 32-bit accumulator, the integer
// ACAM forms (REGULAR, ACTIVATION, EXP = 1 + y + floor(y^2/2) with the int32 clamp, LOG = y - 1), then trunc8.
// P29 extent: rows >= ROWS_USED read as zero; columns >= COLS_USED drain as zero.
//
// `err` (simulation only, sticky): a strobe that starts a burst while MSB_SA_Ready is low, a gap inside a burst, or a
// drain still running at an ACAM. The testbenches check it.
// ============================================================================

`timescale 1ns / 1ps

module dpe #(
    parameter KERNEL_WIDTH   = 256,   // R
    parameter NUM_COLS       = 256,   // C
    parameter PRECISION      = 8,     // P
    parameter ROWS_USED      = KERNEL_WIDTH,
    parameter COLS_USED      = NUM_COLS
)(
    input  wire                       clk,
    input  wire                       reset,
    input  wire [KERNEL_WIDTH-1:0]    data_in,
    input  wire [1:0]                 nl_dpe_control,
    input  wire                       shift_add_control,
    input  wire                       w_buf_en,
    input  wire                       shift_add_bypass,
    input  wire                       load_output_reg,
    input  wire                       load_input_reg,
    output reg                        MSB_SA_Ready,
    output reg  [NUM_COLS-1:0]        data_out,
    output reg                        dpe_done,
    output reg                        reg_full,
    output reg                        shift_add_done,
    output reg                        shift_add_bypass_ctrl
);

    localparam R  = KERNEL_WIDTH;
    localparam C  = NUM_COLS;
    localparam P  = PRECISION;
    localparam RU = ROWS_USED;
    localparam CU = COLS_USED;
    localparam BW = $clog2(P);                          // plane index width

    // extent guard: 1 <= ROWS_USED <= R, 1 <= COLS_USED <= C
    initial begin
        if (RU < 1 || RU > R || CU < 1 || CU > C) begin
            $display("ERROR dpe: pass extent ROWS_USED=%0d COLS_USED=%0d outside 1..%0d / 1..%0d", RU, CU, R, C);
            $finish;
        end
    end

    // ------------------------------------------------------------------
    // 1 — weights + mode_q (the weight strobe; simulation twin only)
    // ------------------------------------------------------------------
    reg signed [P-1:0] weights [0:R*C-1];
    reg [1:0] mode_q;
    integer wr_ptr;
    always @(posedge clk) begin
        if (reset) begin
            wr_ptr <= 0;
            mode_q <= 0;
        end else if (load_input_reg) begin
            weights[wr_ptr] <= data_in[P-1:0];
            wr_ptr <= (wr_ptr == R * C - 1) ? 0 : wr_ptr + 1;
            mode_q <= nl_dpe_control;
        end
    end

    // ------------------------------------------------------------------
    // 2 — the burst: one plane register; plane b fires the cycle after it arrives
    // ------------------------------------------------------------------
    reg [R-1:0]  plane_q;                // the plane that fires this cycle
    reg          fire_v;                 // plane_q fires this cycle
    reg [BW-1:0] fire_b;                 // its bit index
    reg [BW:0]   ld_cnt;                 // planes received in the current burst (0 = no burst in progress)
    reg          err;                    // sticky producer / model error (simulation only)
    reg          acam_fire;              // the ACAM: one cycle after the MSB fire
    reg          draining;               // the drain of the output register is running
    integer      r1;

    always @(posedge clk) begin
        if (reset) begin
            ld_cnt <= 0;
            fire_v <= 1'b0;
            fire_b <= 0;
            err    <= 1'b0;
        end else begin
            fire_v <= w_buf_en;
            if (w_buf_en) begin
                if (ld_cnt == 0 && !MSB_SA_Ready) err <= 1'b1;      // a burst started while not ready
                for (r1 = 0; r1 < R; r1 = r1 + 1)
                    plane_q[r1] <= (r1 < RU) ? data_in[r1] : 1'b0;  // rows >= ROWS_USED read as zero
                fire_b <= ld_cnt[BW-1:0];
                ld_cnt <= (ld_cnt == P - 1) ? 0 : ld_cnt + 1;
            end else if (ld_cnt != 0) begin
                err <= 1'b1;                                         // a gap inside a burst
            end
            if (acam_fire && draining) err <= 1'b1;                  // the output register would bind
        end
    end

    wire fire_msb = fire_v & (fire_b == P - 1);

    // ------------------------------------------------------------------
    // 3 — the shift-add accumulator: s_b[c] = sum_r plane_b[r] ? W[r][c] : 0; plane 0 loads, the MSB subtracts
    // ------------------------------------------------------------------
    reg signed [31:0] acc [0:C-1];
    integer c2, r2, s_local;
    always @(posedge clk) begin
        if (fire_v) begin
            for (c2 = 0; c2 < C; c2 = c2 + 1) begin
                s_local = 0;
                for (r2 = 0; r2 < RU; r2 = r2 + 1)
                    if (plane_q[r2]) s_local = s_local + weights[r2 * C + c2];
                if (fire_b == 0)          acc[c2] <= s_local;
                else if (fire_b == P - 1) acc[c2] <= acc[c2] - (s_local << (P - 1));
                else                      acc[c2] <= acc[c2] + (s_local << fire_b);
            end
        end
    end

    // ------------------------------------------------------------------
    // 4 — the ACAM (the cycle after the MSB fire): the mode form, then trunc8, into the output register
    // ------------------------------------------------------------------
    localparam [1:0] STD = 0, ACT = 1, EXP = 2, LOG = 3;
    reg signed [7:0]  y8 [0:C-1];
    reg signed [63:0] e64;
    integer c3;
    always @(*) begin
        for (c3 = 0; c3 < C; c3 = c3 + 1) begin
            case (mode_q)
                STD: y8[c3] = acc[c3][7:0];
                ACT: y8[c3] = acc[c3][31] ? 8'b0 : acc[c3][7:0];
                EXP: begin
                    e64 = 1 + acc[c3] + ((acc[c3] * acc[c3]) >>> 1);
                    if      (e64 >  64'sd2147483647) e64 =  64'sd2147483647;    // the int32 clamp
                    else if (e64 < -64'sd2147483648) e64 = -64'sd2147483648;
                    y8[c3] = e64[7:0];
                end
                LOG: y8[c3] = acc[c3][7:0] - 8'd1;
                default: y8[c3] = 8'sd0;
            endcase
        end
    end

    reg [P-1:0] obuf [0:C-1];
    integer c4;
    always @(posedge clk) begin
        if (acam_fire)
            for (c4 = 0; c4 < C; c4 = c4 + 1) obuf[c4] <= (c4 < CU) ? y8[c4] : 8'd0;   // columns >= COLS_USED drain 0
    end

    // ------------------------------------------------------------------
    // 5 — control: ACAM, MSB_SA_Ready, the drain of P planes, dpe_done
    // ------------------------------------------------------------------
    reg [BW-1:0] drain_b;
    always @(posedge clk) begin
        if (reset) begin
            acam_fire      <= 1'b0;
            shift_add_done <= 1'b0;
            MSB_SA_Ready   <= 1'b1;
            draining       <= 1'b0;
            drain_b        <= 0;
            reg_full       <= 1'b0;
            dpe_done       <= 1'b0;
            shift_add_bypass_ctrl <= 1'b0;                              // reserved output, tied 0 (v2)
        end else begin
            shift_add_bypass_ctrl <= 1'b0;
            acam_fire      <= fire_msb;
            shift_add_done <= fire_msb;
            dpe_done       <= 1'b0;
            if (w_buf_en && ld_cnt == P - 1) MSB_SA_Ready <= 1'b0;      // low from load_start + P
            if (acam_fire) MSB_SA_Ready <= 1'b1;                        // high again from ACAM + 1
            if (acam_fire) begin
                draining <= 1'b1;
                drain_b  <= 0;
                reg_full <= 1'b1;
            end else if (draining) begin
                if (drain_b == P - 1) begin
                    draining <= 1'b0;
                    reg_full <= 1'b0;
                    dpe_done <= 1'b1;
                end else begin
                    drain_b <= drain_b + 1;
                end
            end
        end
    end

    integer c5;
    always @(*) begin
        for (c5 = 0; c5 < C; c5 = c5 + 1) data_out[c5] = draining ? obuf[c5][drain_b] : 1'b0;
    end


endmodule
