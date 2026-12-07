// ---------------------------------------------------------------------------
// tb_mnist2.v -- self-checking testbench for the TWO-LAYER engine (784-H-10).
//
// Proves the RTL reproduces the integer reference model bit-exactly, and
// reports accuracy against the true labels.
//
// Keep HIDDEN / ACT_SHIFT / widths in sync with the Python export.
// ---------------------------------------------------------------------------
`timescale 1ns / 1ps

module tb_mnist2;

    parameter NUM_IMAGES  = 50;
    parameter HIDDEN      = 16;
    parameter ACT_SHIFT   = 4;
    parameter ACC1_WIDTH  = 20;
    parameter ACC2_WIDTH  = 22;
    parameter LIST_MISSES = 0;

    reg         clk = 1'b0;
    reg         rst_n = 1'b0;
    reg         start = 1'b0;
    reg  [15:0] img_index = 16'd0;
    wire [3:0]  digit;
    wire        done, busy;

    always #10 clk = ~clk;                 // 50 MHz

    infer_engine2 #(
        .IMG_SIZE        (784),
        .NUM_CLASSES     (10),
        .HIDDEN          (HIDDEN),
        .ACT_SHIFT       (ACT_SHIFT),
        .ACC1_WIDTH      (ACC1_WIDTH),
        .ACC2_WIDTH      (ACC2_WIDTH),
        .NUM_TEST_IMAGES (NUM_IMAGES)
    ) dut (
        .clk       (clk),
        .rst_n     (rst_n),
        .start     (start),
        .img_index (img_index),
        .digit     (digit),
        .done      (done),
        .busy      (busy)
    );

    reg [3:0] golden [0:NUM_IMAGES-1];
    reg [3:0] labels [0:NUM_IMAGES-1];

    integer i, rtl_errors, correct, timeout, pm, t0, cycles;

    initial begin
        rtl_errors = 0; correct = 0; cycles = 0;
        $readmemh("golden.mem", golden);
        $readmemh("labels.mem", labels);

        $display("=====================================================");
        $display(" TWO-LAYER engine  784-%0d-10   shift=%0d", HIDDEN, ACT_SHIFT);
        $display(" images: %0d", NUM_IMAGES);
        $display("=====================================================");

        repeat (5) @(posedge clk);
        rst_n = 1'b1;
        repeat (5) @(posedge clk);

        for (i = 0; i < NUM_IMAGES; i = i + 1) begin
            img_index = i[15:0];
            @(negedge clk); start = 1'b1;
            @(negedge clk); start = 1'b0;

            t0 = $time;
            timeout = 0;
            while (!done && timeout < 200000) begin
                @(negedge clk);
                timeout = timeout + 1;
            end

            if (timeout >= 200000) begin
                $display(" image %0d : TIMEOUT", i);
                rtl_errors = rtl_errors + 1;
            end else begin
                if (i == 0) cycles = ($time - t0) / 20;
                if (digit !== golden[i]) begin
                    $display(" image %0d : *** RTL MISMATCH ***  hw=%0d ref=%0d",
                             i, digit, golden[i]);
                    rtl_errors = rtl_errors + 1;
                end
                if (digit === labels[i]) correct = correct + 1;
                else if (LIST_MISSES)
                    $display(" image %0d : miss  hw=%0d true=%0d", i, digit, labels[i]);
            end
        end

        pm = (correct * 1000) / NUM_IMAGES;
        $display("-----------------------------------------------------");
        $display(" Cycles per inference     : %0d  (%0d.%0d us @ 50MHz)",
                 cycles, cycles/50, (cycles*2/10)%10);
        $display(" RTL vs reference         : %0d mismatches  (must be 0)", rtl_errors);
        $display(" Correct                  : %0d / %0d", correct, NUM_IMAGES);
        $display(" ACCURACY                 : %0d.%0d%%", pm/10, pm%10);
        if (rtl_errors == 0)
            $display(" RTL check: PASS -- bit-exact with the integer model");
        else
            $display(" RTL check: FAIL");
        $display("=====================================================");
        $finish;
    end

endmodule
