// Self-checking testbench for the transformer tensor_slice design.  A single
// `always @(posedge clk)` block drives every tb->DUT signal with nonblocking assignments, deciding
// next-cycle values from THIS edge's PRE-edge sampled in_rdy/out_vld.  Every accepted output beat is
// compared with the model golden.
//
//   default (no `define) : random input valid and output ready, each high 50% of the cycles
//   +define+PERF          : stall-free, continuous feed / rdy held high
//   +define+HEAVY         : like default but vld / rdy high only 25% of the cycles
//
// 16 input beats (128 b) and 16 output beats (208 b) per frame.

`timescale 1ns/1ps

module tb;
    localparam integer MAXV = 1024;
    localparam integer L = 16;

    reg clk = 0;
    reg rst = 1;

    reg  [127:0] in_dat;
    reg          in_vld;
    wire         in_rdy;
    wire [207:0] out_dat;
    wire         out_vld;
    reg          out_rdy;

    myproject dut (
        .clk(clk),
        .rst(rst),
        .transformer_bn_in_rsc_dat(in_dat),
        .transformer_bn_in_rsc_vld(in_vld),
        .transformer_bn_in_rsc_rdy(in_rdy),
        .layer34_out_rsc_dat(out_dat),
        .layer34_out_rsc_vld(out_vld),
        .layer34_out_rsc_rdy(out_rdy)
    );

    reg [127:0] in_mem  [0:MAXV-1];
    reg [207:0] exp_mem [0:MAXV-1];
    reg [207:0] got_mem [0:MAXV-1];
    integer accept_cyc [0:MAXV-1];
    integer out_cyc    [0:MAXV-1];
    integer nvec;

    always #2.5 clk = ~clk;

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

`ifdef PERF
    `define TB_ROLL 1'b1
`elsif HEAVY
    `define TB_ROLL ($urandom_range(3, 0) == 0)
`else
    `define TB_ROLL $urandom_range(1, 0)
`endif

    // ---- the ONE clocked process driving every tb->DUT signal ----
    always @(posedge clk) begin
        if (rst) begin
            in_vld  <= 1'b0;
            in_dat  <= in_mem[0];
            in_idx  <= 0;
            out_rdy <= 1'b0;
            out_idx <= 0;
        end else begin
            if (in_vld && in_rdy) begin
                accept_cyc[in_idx] <= cyc;
                if (in_idx + 1 < nvec) begin
                    in_dat <= in_mem[in_idx + 1];
                    in_vld <= `TB_ROLL;
                end else begin
                    in_vld <= 1'b0;
                end
                in_idx <= in_idx + 1;
            end else if (in_idx < nvec) begin
                in_vld <= `TB_ROLL;
            end

            if (out_vld && out_rdy) begin
                out_cyc[out_idx] <= cyc;
                if (out_idx < nvec) begin
                    got_mem[out_idx] <= out_dat;
                    if (out_dat !== exp_mem[out_idx]) begin
                        errors <= errors + 1;
                        $display("MISMATCH vec %0d: got %052h exp %052h", out_idx, out_dat, exp_mem[out_idx]);
                    end
                end
                out_idx <= out_idx + 1;
                out_rdy <= (out_idx + 1 < nvec) ? `TB_ROLL : 1'b0;
            end else if (out_idx < nvec) begin
                out_rdy <= `TB_ROLL;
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
        nvec = 1024;  // 64 frames x 16 beats/frame
`endif
        if (nvec > MAXV) begin
            $display("FAIL: %0d vectors exceed the testbench capacity (MAXV = %0d)", nvec, MAXV);
            $finish;
        end
        rst = 1;
        repeat (4) @(posedge clk);
        @(negedge clk);
        rst = 0;
    end

    initial begin
        @(negedge rst);
        wait (out_idx >= nvec);
        @(negedge clk);
        $display("RESULT vectors=%0d errors=%0d", nvec, errors);
        $display("RESULT frame0 first-in->first-out latency cycles = %0d", out_cyc[0] - accept_cyc[0] + 1);
        if (nvec >= 2 * L)
            $display("RESULT interval frame0->1 (output side, last beat) = %0d", out_cyc[2*L-1] - out_cyc[L-1]);
        $display("RESULT batch cycles (first accept -> last output of %0d vectors) = %0d",
                 nvec, out_cyc[nvec-1] - accept_cyc[0] + 1);
        fd = $fopen("output_axis.dat", "w");
        for (i = 0; i < nvec; i = i + 1) $fwrite(fd, "%052h\n", got_mem[i]);
        $fclose(fd);
        if (errors == 0) $display("PASS: %0d vectors bit-exact", nvec);
        else $display("FAIL: %0d errors", errors);
        $finish;
    end

    initial begin
        repeat (4000000) @(posedge clk);
        $display("FAIL: WATCHDOG timeout");
        $finish;
    end
endmodule
