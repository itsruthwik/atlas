// Self-checking testbench for the cnn cmvu design.
//
// A single `always @(posedge clk)` block drives every tb->DUT signal with nonblocking assignments,
// deciding next-cycle values from THIS edge's PRE-edge sampled in_rdy/out_vld.  The testbench may
// withdraw the input valid before a handshake (the data is held); the DUT must tolerate that.
//
// One frame = 144 input beats (12x12x4 raster pixels, one pixel/cycle when not stalled) -> 1 output
// beat (6 x int15); frames overlap in the dataflow pipeline.
//
//   default (neither PERF nor LONG_BP) : hostile, independently re-rolled input AND output
//   +define+PERF          : stall-free, continuous feed / rdy held high
//   +define+LONG_BP       : long output-backpressure stretch (input side free-running otherwise),
//                           stalls every stage end to end

`timescale 1ns/1ps

module tb;
    localparam integer BEATS_PER_FRAME = 144;
    localparam integer MAXFRAMES = 128;
    localparam integer MAXBEATS  = MAXFRAMES * BEATS_PER_FRAME;

    reg clk = 0;
    reg rst = 1;

    reg  [31:0] cnn_in_rsc_dat;
    reg         cnn_in_rsc_vld;
    wire        cnn_in_rsc_rdy;

    wire [89:0] layer14_out_rsc_dat;
    wire        layer14_out_rsc_vld;
    reg         layer14_out_rsc_rdy;

    myproject dut (
        .clk(clk),
        .rst(rst),
        .cnn_in_rsc_dat(cnn_in_rsc_dat),
        .cnn_in_rsc_vld(cnn_in_rsc_vld),
        .cnn_in_rsc_rdy(cnn_in_rsc_rdy),
        .layer14_out_rsc_dat(layer14_out_rsc_dat),
        .layer14_out_rsc_vld(layer14_out_rsc_vld),
        .layer14_out_rsc_rdy(layer14_out_rsc_rdy)
    );

    reg [31:0] in_mem  [0:MAXBEATS-1];
    reg [89:0] exp_mem [0:MAXFRAMES-1];
    reg [89:0] got_mem [0:MAXFRAMES-1];
    integer accept_cyc [0:MAXFRAMES-1];  // cycle of frame's FIRST accepted beat
    integer out_cyc    [0:MAXFRAMES-1];
    integer nvec;
    integer total_beats;
    integer total_rows;

    always #1 clk = ~clk;

    integer cyc = 0;
    always @(posedge clk) begin
        if (rst) cyc <= 0;
        else     cyc <= cyc + 1;
    end

    integer in_idx = 0;
    integer out_idx = 0;
    integer errors = 0;
    integer fd;
    integer i;
    // longest run of consecutive cycles with output data offered but not accepted
    integer bp_run = 0, bp_run_max = 0;
    always @(posedge clk) if (!rst) begin
        bp_run = (layer14_out_rsc_vld && !layer14_out_rsc_rdy) ? bp_run + 1 : 0;
        if (bp_run > bp_run_max) bp_run_max = bp_run;
    end
`ifdef LONG_BP
    // Long output-backpressure stretch: once a quarter of the frames are out, hold
    // layer14_out_rsc_rdy low until the output has been offered but not accepted for 300
    // consecutive cycles (about twice the 144-cycle frame interval), so every stage stalls end to
    // end.  Anchored to progress rather than an absolute cycle and ended by the measured stall: only
    // one output beat is produced per frame, so a fixed-length window could close before the next
    // frame is even offered.
    integer bp_start = -1;
    reg bp_done = 0;
    wire in_long_bp = (bp_start >= 0) && !bp_done;
    always @(posedge clk) begin
        if (bp_start < 0 && !rst && out_idx >= nvec/4) bp_start = cyc;
        if (bp_run >= 300) bp_done = 1;
    end
`endif

    // ---- the ONE clocked process driving every tb->DUT signal ----
    always @(posedge clk) begin
        if (rst) begin
            cnn_in_rsc_vld <= 1'b0;
            cnn_in_rsc_dat <= in_mem[0];
            in_idx                <= 0;
            layer14_out_rsc_rdy   <= 1'b0;
            out_idx               <= 0;
        end else begin
            // ---- input side: decide from PRE-edge in_vld/in_rdy ----
            if (cnn_in_rsc_vld && cnn_in_rsc_rdy) begin
                if (in_idx % BEATS_PER_FRAME == 0)
                    accept_cyc[in_idx / BEATS_PER_FRAME] <= cyc;
                if (in_idx + 1 < total_beats) begin
                    cnn_in_rsc_dat <= in_mem[in_idx + 1];
`ifdef PERF
                    cnn_in_rsc_vld <= 1'b1;
`else
                    cnn_in_rsc_vld <= $urandom_range(1, 0);
`endif
                end else begin
                    cnn_in_rsc_vld <= 1'b0;
                end
                in_idx <= in_idx + 1;
            end else if (in_idx < total_beats) begin
`ifdef PERF
                cnn_in_rsc_vld <= 1'b1;
`else
                cnn_in_rsc_vld <= $urandom_range(1, 0);
`endif
            end

            // ---- output side: decide from PRE-edge out_vld/out_rdy ----
            if (layer14_out_rsc_vld && layer14_out_rsc_rdy) begin
                out_cyc[out_idx] <= cyc;
                if (out_idx < nvec) begin
                    got_mem[out_idx] <= layer14_out_rsc_dat;
                    if (layer14_out_rsc_dat !== exp_mem[out_idx]) begin
                        errors <= errors + 1;
                        $display("MISMATCH frame %0d: got %023h exp %023h", out_idx,
                                 layer14_out_rsc_dat, exp_mem[out_idx]);
                    end
                end
                out_idx <= out_idx + 1;
                if (out_idx + 1 < total_rows) begin
`ifdef PERF
                    layer14_out_rsc_rdy <= 1'b1;
`elsif LONG_BP
                    layer14_out_rsc_rdy <= in_long_bp ? 1'b0 : $urandom_range(1, 0);
`else
                    layer14_out_rsc_rdy <= $urandom_range(1, 0);
`endif
                end else begin
                    layer14_out_rsc_rdy <= 1'b0;
                end
            end else if (out_idx < total_rows) begin
`ifdef PERF
                layer14_out_rsc_rdy <= 1'b1;
`elsif LONG_BP
                layer14_out_rsc_rdy <= in_long_bp ? 1'b0 : $urandom_range(1, 0);
`else
                layer14_out_rsc_rdy <= $urandom_range(1, 0);
`endif
            end
        end
    end

    // ---- setup: load vectors, hold reset, then let the clocked process run ----
    initial begin
        $readmemh("tb_data/test_input.dat", in_mem);
        $readmemh("tb_data/expected_core.dat", exp_mem);
        if (in_mem[0] === {32{1'bx}} || exp_mem[0] === {90{1'bx}}) begin
            $display("FAIL: tb_data vectors not loaded (run tools/tb_data.py)");
            $finish;
        end
`ifdef TB_VECTORS
        nvec = `TB_VECTORS;
`else
        nvec = 64;
`endif
        if (nvec > MAXFRAMES) begin
            $display("FAIL: %0d vectors exceed the testbench capacity (MAXFRAMES = %0d)", nvec, MAXFRAMES);
            $finish;
        end
        total_beats = nvec * BEATS_PER_FRAME;
        total_rows  = nvec;
        rst = 1;
        repeat (4) @(posedge clk);
        @(negedge clk);
        rst = 0;
    end

    // ---- finish once the output side has drained ----
    integer lat_sum, lat_min, lat_max, lat_i;
    integer ivl_sum, ivl_n, ivl_i;
    initial begin
        @(negedge rst);
        wait (out_idx >= total_rows);
        @(negedge clk);
        $display("RESULT frames=%0d rows=%0d errors=%0d", nvec, total_rows, errors);
        // (a) cold single-frame latency: design is idle before frame0, so
        // frame0's own first-accepted-input -> its output span is the cold
        // latency.
        $display("RESULT cold single-frame latency cycles = %0d",
                  out_cyc[0] - accept_cyc[0] + 1);
        // (b) queued-frame latency avg/min/max across all nvec frames.
        if (nvec > 0) begin
            lat_sum = 0; lat_min = 32'h7fffffff; lat_max = 0;
            for (lat_i = 0; lat_i < nvec; lat_i = lat_i + 1) begin
                lat_sum = lat_sum + (out_cyc[lat_i] - accept_cyc[lat_i] + 1);
                if (out_cyc[lat_i] - accept_cyc[lat_i] + 1 < lat_min) lat_min = out_cyc[lat_i] - accept_cyc[lat_i] + 1;
                if (out_cyc[lat_i] - accept_cyc[lat_i] + 1 > lat_max) lat_max = out_cyc[lat_i] - accept_cyc[lat_i] + 1;
            end
            $display("RESULT avg queued-frame latency cycles = %0d (sum=%0d n=%0d)",
                      lat_sum / nvec, lat_sum, nvec);
            $display("RESULT min queued-frame latency cycles = %0d", lat_min);
            $display("RESULT max queued-frame latency cycles = %0d", lat_max);
        end
        // (c) batch total: first input beat of frame0's accept to last
        // output beat of the final frame.
        if (nvec > 0) begin
            $display("RESULT %0d-frame batch cycles = %0d", nvec,
                      out_cyc[nvec-1] - accept_cyc[0] + 1);
        end
        // Steady-state interval: average accept-to-accept / out-to-out
        // spacing over the back half of the run.
        if (nvec > 16) begin
            ivl_sum = 0; ivl_n = 0;
            for (ivl_i = nvec/2; ivl_i < nvec - 1; ivl_i = ivl_i + 1) begin
                ivl_sum = ivl_sum + (out_cyc[ivl_i + 1] - out_cyc[ivl_i]);
                ivl_n = ivl_n + 1;
            end
            $display("RESULT steady-state interval (output side, avg) = %0d cycles",
                      ivl_sum / ivl_n);
            ivl_sum = 0; ivl_n = 0;
            for (ivl_i = nvec/2; ivl_i < nvec - 1; ivl_i = ivl_i + 1) begin
                ivl_sum = ivl_sum + (accept_cyc[ivl_i + 1] - accept_cyc[ivl_i]);
                ivl_n = ivl_n + 1;
            end
            $display("RESULT steady-state interval (input side, avg) = %0d cycles",
                      ivl_sum / ivl_n);
        end
        if (nvec > 1) begin
            $display("RESULT interval frame0->1 (input side) = %0d",
                      accept_cyc[1] - accept_cyc[0]);
            $display("RESULT interval frame0->1 (output side) = %0d",
                      out_cyc[1] - out_cyc[0]);
        end
        fd = $fopen("output_axis.dat", "w");
        for (i = 0; i < total_rows; i = i + 1) $fwrite(fd, "%023h\n", got_mem[i]);
        $fclose(fd);
`ifndef PERF
        if (bp_run_max == 0) begin errors = errors + 1; $display("backpressure never exercised"); end
`endif
`ifdef LONG_BP
        if (bp_run_max < 200) begin errors = errors + 1; $display("long backpressure stretch not exercised (longest stall %0d cycles)", bp_run_max); end
`endif
        if (errors == 0) $display("PASS: %0d frames bit-exact (longest offered-but-unaccepted output stall %0d cycles)", total_rows, bp_run_max);
        else $display("FAIL: %0d errors", errors);
        $finish;
    end

    initial begin
        repeat (2000000) @(posedge clk);
        $display("FAIL: WATCHDOG timeout");
        $finish;
    end
endmodule
