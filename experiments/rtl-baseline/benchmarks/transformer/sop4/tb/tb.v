// Self-checking testbench for the transformer SOP4 design (rsc dat/vld/rdy top-level protocol).  A
// single `always @(posedge clk)` process drives every tb->DUT signal, deciding next-cycle values from
// THIS edge's PRE-edge sampled in_rdy/out_vld.  Every accepted output beat is compared with the model
// golden (one beat = one 16-lane row); the latency and interval metrics below are per beat unless
// they say otherwise.
//
//   default (no `define) : random input valid and output ready, each re-drawn at 50% every cycle
//   +define+PERF          : stall-free, continuous feed / rdy held high
//   +define+LONG_BP        : random stalls plus a 300-cycle output-
//                            backpressure stretch starting mid-run
//
// One zero beat is fed after the last vector (FLUSH); its output is not checked.

`timescale 1ns/1ps

module tb;
    localparam integer MAXV = 1040;
    localparam integer FLUSH = 1;   // zero beats fed after the last vector; their outputs are not checked

    reg clk = 0;
    reg rst = 1;

    reg  [127:0] transformer_bn_in_rsc_dat;
    reg          transformer_bn_in_rsc_vld;
    wire         transformer_bn_in_rsc_rdy;

    wire [207:0] layer34_out_rsc_dat;
    wire         layer34_out_rsc_vld;
    reg          layer34_out_rsc_rdy;

    myproject dut (
        .clk(clk),
        .rst(rst),
        .transformer_bn_in_rsc_dat(transformer_bn_in_rsc_dat),
        .transformer_bn_in_rsc_vld(transformer_bn_in_rsc_vld),
        .transformer_bn_in_rsc_rdy(transformer_bn_in_rsc_rdy),
        .layer34_out_rsc_dat(layer34_out_rsc_dat),
        .layer34_out_rsc_vld(layer34_out_rsc_vld),
        .layer34_out_rsc_rdy(layer34_out_rsc_rdy)
    );

    reg [127:0] in_mem  [0:MAXV-1];
    reg [207:0] exp_mem [0:MAXV-1];
    reg [207:0] got_mem [0:MAXV-1];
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
    // layer34_out_rsc_rdy low for 300 cycles, so every inter-layer FIFO fills and upstream
    // admission must stall end to end. Anchored to progress, not to an absolute cycle, so it
    // engages however fast the design is.
    integer bp_start = -1;
    wire in_long_bp = (bp_start >= 0) && (cyc < bp_start + 300);
    always @(posedge clk) if (bp_start < 0 && !rst && out_idx >= nvec/4) bp_start = cyc;
`endif
    // longest run of consecutive cycles with output data offered but not accepted
    integer bp_run = 0, bp_run_max = 0;
    always @(posedge clk) if (!rst) begin
        bp_run = (layer34_out_rsc_vld && !layer34_out_rsc_rdy) ? bp_run + 1 : 0;
        if (bp_run > bp_run_max) bp_run_max = bp_run;
    end

    // ---- the ONE clocked process driving every tb->DUT signal ----
    always @(posedge clk) begin
        if (rst) begin
            transformer_bn_in_rsc_vld <= 1'b0;
            transformer_bn_in_rsc_dat <= in_mem[0];
            in_idx                <= 0;
            layer34_out_rsc_rdy   <= 1'b0;
            out_idx               <= 0;
        end else begin
            // ---- input side: decide from PRE-edge in_vld/in_rdy ----
            if (transformer_bn_in_rsc_vld && transformer_bn_in_rsc_rdy) begin
                accept_cyc[in_idx] <= cyc;
                if (in_idx + 1 < total_feed) begin
                    transformer_bn_in_rsc_dat <= (in_idx + 1 < nvec) ? in_mem[in_idx + 1] : {128{1'b0}};
`ifdef PERF
                    transformer_bn_in_rsc_vld <= 1'b1;
`else
                    transformer_bn_in_rsc_vld <= $urandom_range(1, 0);
`endif
                end else begin
                    transformer_bn_in_rsc_vld <= 1'b0;
                end
                in_idx <= in_idx + 1;
            end else if (in_idx < total_feed) begin
`ifdef PERF
                transformer_bn_in_rsc_vld <= 1'b1;
`else
                transformer_bn_in_rsc_vld <= $urandom_range(1, 0);
`endif
            end

            // ---- output side: decide from PRE-edge out_vld/out_rdy ----
            if (layer34_out_rsc_vld && layer34_out_rsc_rdy) begin
                out_cyc[out_idx] <= cyc;
                if (out_idx < nvec) begin
                    got_mem[out_idx] <= layer34_out_rsc_dat;
                    if (layer34_out_rsc_dat !== exp_mem[out_idx]) begin
                        errors <= errors + 1;
                        $display("MISMATCH vec %0d: got %052h exp %052h", out_idx,
                                 layer34_out_rsc_dat, exp_mem[out_idx]);
                    end
                end
                out_idx <= out_idx + 1;
                if (out_idx + 1 < total_feed - 1) begin
`ifdef PERF
                    layer34_out_rsc_rdy <= 1'b1;
`elsif LONG_BP
                    layer34_out_rsc_rdy <= in_long_bp ? 1'b0 : $urandom_range(1, 0);
`else
                    layer34_out_rsc_rdy <= $urandom_range(1, 0);
`endif
                end else begin
                    layer34_out_rsc_rdy <= 1'b0;
                end
            end else if (out_idx < total_feed - 1) begin
`ifdef PERF
                layer34_out_rsc_rdy <= 1'b1;
`elsif LONG_BP
                layer34_out_rsc_rdy <= in_long_bp ? 1'b0 : $urandom_range(1, 0);
`else
                layer34_out_rsc_rdy <= $urandom_range(1, 0);
`endif
            end
        end
    end

    // ---- setup: load vectors, hold reset, then let the clocked process run ----
    initial begin
        $readmemh("tb_data/test_input.dat", in_mem);
        $readmemh("tb_data/expected_core.dat", exp_mem);
        if (in_mem[0] === {128{1'bx}} || exp_mem[0] === {208{1'bx}}) begin
            $display("FAIL: tb_data vectors not loaded (run tools/tb_data.py)");
            $finish;
        end
`ifdef TB_VECTORS
        nvec = `TB_VECTORS;
`else
        nvec = 1024;  // 64 frames x 16 beats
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

    // ---- finish once all nvec output beats are out ----
    integer lat_sum, lat_min, lat_max, lat_i, lat_n;
    integer ivl_sum, ivl_n, ivl_i;
    initial begin
        @(negedge rst);
        wait (out_idx >= total_feed - 1);
        @(negedge clk);
        $display("RESULT vectors=%0d errors=%0d", nvec, errors);
        // (a) cold latency: the design is idle before frame 0, so the span from the first
        // accepted input beat to the first output beat is the beat-level cold latency, and to
        // the last (16th) output beat of frame 0 the frame-level one.  A frame is 16 beats
        // (one row each).
        $display("RESULT first-beat latency cycles = %0d", out_cyc[0] - accept_cyc[0] + 1);
        if (nvec >= 16)
            $display("RESULT cold single-frame latency cycles = %0d",
                      out_cyc[15] - accept_cyc[0] + 1);
        if (nvec >= 32)
            $display("RESULT frame0->1 interval (last output beats) = %0d", out_cyc[31] - out_cyc[15]);
        // (b) queued latency avg/min/max across all nvec beats, each beat's own
        // accept->own-output span (input offered as fast as the design accepts
        // it, per PERF): beats queued behind others in flight, not the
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
        // (c) batch total: first accepted input beat to the last output beat of
        // the run (64 frames of 16 beats at the default nvec).
        if (nvec > 0) begin
            $display("RESULT 64-frame batch cycles = %0d",
                      out_cyc[nvec-1] - accept_cyc[0] + 1);
        end
        // Steady-state interval: average beat-to-beat accept-to-accept / out-to-out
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
        for (i = 0; i < nvec; i = i + 1) $fwrite(fd, "%052h\n", got_mem[i]);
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
        repeat (2000000) @(posedge clk);
        $display("FAIL: WATCHDOG timeout");
        $finish;
    end
endmodule
