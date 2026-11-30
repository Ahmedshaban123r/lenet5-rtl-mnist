// ============================================================
// tb_lenet5_top_v2.v — Testbench for Parallel LeNet-5
// ============================================================
// Same verification as v1: loads hex files, runs inference,
// checks predicted digit against expected value.
// Also reports total cycle count for performance comparison.
// ============================================================

`timescale 1ns / 1ps

module tb_lenet5_top_v2;

    reg        clk;
    reg        rst;
    reg        start;
    wire       done;
    wire [3:0] digit;

    // Clock: 10 ns period (100 MHz)
    initial clk = 0;
    always #5 clk = ~clk;

    // DUT
    lenet5_top_v2 u_dut (
        .clk   (clk),
        .rst   (rst),
        .start (start),
        .done  (done),
        .digit (digit)
    );

    // Cycle counter
    integer cycle_count;

    // Expected digit (image index 0 in MNIST test set = digit 7)
    localparam EXPECTED_DIGIT = 4'd7;

    initial begin
        // Reset
        rst   = 1;
        start = 0;
        cycle_count = 0;
        #100;
        rst = 0;
        #20;

        // Start inference
        @(posedge clk);
        start = 1;
        @(posedge clk);
        start = 0;

        // Count cycles until done
        while (!done) begin
            @(posedge clk);
            cycle_count = cycle_count + 1;
        end

        // Report results
        $display("================================================");
        $display("  LeNet-5 v2 (Parallel) — Inference Complete");
        $display("================================================");
        $display("  PREDICTED DIGIT: %0d", digit);
        $display("  TOTAL CYCLES:    %0d", cycle_count);
        $display("  v1 BASELINE:     430963 cycles");
        $display("  SPEEDUP:         %.1fx", 430963.0 / cycle_count);
        $display("================================================");

        if (digit == EXPECTED_DIGIT)
            $display("  PASS — correct classification!");
        else
            $display("  FAIL — expected %0d, got %0d", EXPECTED_DIGIT, digit);

        $display("================================================");
        $finish;
    end

    // Safety timeout
    initial begin
        #50_000_000;   // 50 ms = 5M cycles at 100 MHz
        $display("TIMEOUT — simulation exceeded 5M cycles");
        $finish;
    end

endmodule