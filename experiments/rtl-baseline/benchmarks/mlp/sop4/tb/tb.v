// Self-checking testbench for the mlp designs (rsc dat/vld/rdy ports): a single `always @(posedge clk)`
// process drives every tb->DUT signal from this edge's pre-edge sampled in_rdy/out_vld.
//
//   default (no `define) : hostile, independently re-rolled input AND output stalls
//   +define+PERF          : stall-free, continuous feed / rdy held high
//   +define+LONG_BP        : random stalls plus a 300-cycle output-backpressure stretch that starts once a
//                            quarter of the frames are out
//
// Only the design top is driven here; outputs are compared against the model golden vectors.

`timescale 1ns/1ps

module tb;
    localparam integer MAXV = 128;
    localparam integer FLUSH = 1;   // one extra zero frame fed after the last vector; its output is not checked

    reg clk = 0;
    reg rst = 1;

    reg  [511:0] mlp_in_rsc_dat;
    reg          mlp_in_rsc_vld;
    wire         mlp_in_rsc_rdy;

    wire [119:0] layer15_out_rsc_dat;
    wire         layer15_out_rsc_vld;
    reg          layer15_out_rsc_rdy;

    myproject dut (
        .clk(clk),
        .rst(rst),
        .mlp_in_rsc_dat(mlp_in_rsc_dat),
        .mlp_in_rsc_vld(mlp_in_rsc_vld),
        .mlp_in_rsc_rdy(mlp_in_rsc_rdy),
        .layer15_out_rsc_dat(layer15_out_rsc_dat),
        .layer15_out_rsc_vld(layer15_out_rsc_vld),
        .layer15_out_rsc_rdy(layer15_out_rsc_rdy)
    );

    reg [511:0] in_mem  [0:MAXV-1];
    reg [119:0] exp_mem [0:MAXV-1];
    reg [119:0] got_mem [0:MAXV-1];
    integer accept_cyc [0:MAXV-1];
    integer out_cyc    [0:MAXV-1];
    integer nvec;
    integer total_feed;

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
`ifdef LONG_BP
    // Long output-backpressure stretch: once a quarter of the frames are out, hold
    // layer15_out_rsc_rdy low for 300 cycles, so every inter-layer FIFO fills and upstream
    // admission must stall end to end. Anchored to progress, not to an absolute cycle, so it
    // engages however fast the design is.
    integer bp_start = -1;
    wire in_long_bp = (bp_start >= 0) && (cyc < bp_start + 300);
    always @(posedge clk) if (bp_start < 0 && !rst && out_idx >= nvec/4) bp_start = cyc;
`endif
    // longest run of consecutive cycles with output data offered but not accepted
    integer bp_run = 0, bp_run_max = 0;
    always @(posedge clk) if (!rst) begin
        bp_run = (layer15_out_rsc_vld && !layer15_out_rsc_rdy) ? bp_run + 1 : 0;
        if (bp_run > bp_run_max) bp_run_max = bp_run;
    end

    // ---- the ONE clocked process driving every tb->DUT signal ----
    always @(posedge clk) begin
        if (rst) begin
            mlp_in_rsc_vld <= 1'b0;
            mlp_in_rsc_dat <= in_mem[0];
            in_idx                <= 0;
            layer15_out_rsc_rdy   <= 1'b0;
            out_idx               <= 0;
        end else begin
            // ---- input side: decide from PRE-edge in_vld/in_rdy ----
            if (mlp_in_rsc_vld && mlp_in_rsc_rdy) begin
                accept_cyc[in_idx] <= cyc;
                if (in_idx + 1 < total_feed) begin
                    mlp_in_rsc_dat <= (in_idx + 1 < nvec) ? in_mem[in_idx + 1] : {512{1'b0}};
`ifdef PERF
                    mlp_in_rsc_vld <= 1'b1;
`else
                    mlp_in_rsc_vld <= $urandom_range(1, 0);
`endif
                end else begin
                    mlp_in_rsc_vld <= 1'b0;
                end
                in_idx <= in_idx + 1;
            end else if (in_idx < total_feed) begin
`ifdef PERF
                mlp_in_rsc_vld <= 1'b1;
`else
                mlp_in_rsc_vld <= $urandom_range(1, 0);
`endif
            end

            // ---- output side: decide from PRE-edge out_vld/out_rdy ----
            if (layer15_out_rsc_vld && layer15_out_rsc_rdy) begin
                out_cyc[out_idx] <= cyc;
                if (out_idx < nvec) begin
                    got_mem[out_idx] <= layer15_out_rsc_dat;
                    if (layer15_out_rsc_dat !== exp_mem[out_idx]) begin
                        errors <= errors + 1;
                        $display("MISMATCH vec %0d: got %030h exp %030h", out_idx,
                                 layer15_out_rsc_dat, exp_mem[out_idx]);
                    end
                end
                out_idx <= out_idx + 1;
                if (out_idx + 1 < total_feed - 1) begin
`ifdef PERF
                    layer15_out_rsc_rdy <= 1'b1;
`elsif LONG_BP
                    layer15_out_rsc_rdy <= in_long_bp ? 1'b0 : $urandom_range(1, 0);
`else
                    layer15_out_rsc_rdy <= $urandom_range(1, 0);
`endif
                end else begin
                    layer15_out_rsc_rdy <= 1'b0;
                end
            end else if (out_idx < total_feed - 1) begin
`ifdef PERF
                layer15_out_rsc_rdy <= 1'b1;
`elsif LONG_BP
                layer15_out_rsc_rdy <= in_long_bp ? 1'b0 : $urandom_range(1, 0);
`else
                layer15_out_rsc_rdy <= $urandom_range(1, 0);
`endif
            end
        end
    end

    // ---- setup: load vectors, hold reset, then let the clocked process run ----
    initial begin
        $readmemh("tb_data/test_input.dat", in_mem);
        $readmemh("tb_data/expected_core.dat", exp_mem);
        if (in_mem[0] === {512{1'bx}} || exp_mem[0] === {120{1'bx}}) begin
            $display("FAIL: tb_data vectors not loaded (run tools/tb_data.py)");
            $finish;
        end
`ifdef TB_VECTORS
        nvec = `TB_VECTORS;
`else
        nvec = 64;
`endif
        if (nvec >= MAXV) begin
            $display("FAIL: %0d vectors exceed the testbench capacity (MAXV = %0d)", nvec, MAXV);
            $finish;
        end
        total_feed = nvec + FLUSH;
        rst = 1;
        repeat (4) @(posedge clk);
        @(negedge clk);
        rst = 0;
    end

    // ---- finish once the output side has drained the flushed pipe ----
    integer lat_sum, lat_min, lat_max, lat_i, lat_n;
    integer ivl_sum, ivl_n, ivl_i;
    initial begin
        @(negedge rst);
        wait (out_idx >= total_feed - 1);
        @(negedge clk);
        $display("RESULT vectors=%0d errors=%0d", nvec, errors);
        // (a) cold single-frame latency (meaningful in PERF mode only; with random stalls it
        // includes the stalls): frame0's own first-accepted-input -> last-accepted-output span
        // (== only-accepted-output span, since each frame is a single output flit).
        $display("RESULT cold single-frame latency cycles = %0d",
                  out_cyc[0] - accept_cyc[0] + 1);
        // (b) queued-frame latency avg/min/max across all nvec frames, each frame's own
        // accept->own-output span (input offered as fast as the design accepts it, per PERF;
        // meaningful in PERF mode only): a frame queued behind others in flight, not the
        // cold/idle-start case.
        if (nvec > 0) begin
            lat_sum = 0; lat_min = 32'h7fffffff; lat_max = 0;
            for (lat_i = 0; lat_i < nvec; lat_i = lat_i + 1) begin
                lat_n = out_cyc[lat_i] - accept_cyc[lat_i] + 1;
                lat_sum = lat_sum + lat_n;
                if (lat_n < lat_min) lat_min = lat_n;
                if (lat_n > lat_max) lat_max = lat_n;
            end
            $display("RESULT avg queued-frame latency cycles = %0d (sum=%0d n=%0d)",
                      lat_sum / nvec, lat_sum, nvec);
            $display("RESULT min queued-frame latency cycles = %0d", lat_min);
            $display("RESULT max queued-frame latency cycles = %0d", lat_max);
        end
        // (c) batch total over all nvec frames: first input beat of frame0's accept to last
        // output beat of the final frame (meaningful in PERF mode only).
        if (nvec > 0) begin
            $display("RESULT 64-frame batch cycles = %0d",
                      out_cyc[nvec-1] - accept_cyc[0] + 1);
        end
        // Steady-state interval: average accept-to-accept / out-to-out
        // spacing over the back half of the run, well past the pipeline
        // fill transient.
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
        for (i = 0; i < nvec; i = i + 1) $fwrite(fd, "%030h\n", got_mem[i]);
        $fclose(fd);
`ifdef PERF
`else
        if (bp_run_max == 0) begin errors = errors + 1; $display("backpressure never exercised"); end
`endif
`ifdef LONG_BP
        if (bp_run_max < 200) begin errors = errors + 1; $display("long backpressure stretch not exercised (longest stall %0d cycles)", bp_run_max); end
`endif
        if (errors == 0) $display("PASS: %0d vectors bit-exact (longest offered-but-unaccepted output stall %0d cycles)", nvec, bp_run_max);
        else $display("FAIL: %0d errors", errors);
        $finish;
    end

    initial begin
        repeat (50000) @(posedge clk);
        $display("FAIL: WATCHDOG timeout");
        $finish;
    end
endmodule
