// ---------------------------------------------------------------------------
// tb_mnist.v -- self-checking + accuracy testbench for the MNIST engine.
//
// Runs ALL images baked into the ROM and reports two independent numbers:
//   1. RTL vs golden mismatches  -> MUST be 0. This proves the Verilog
//      computes the same function as the quantized Python model, bit-exactly.
//   2. Accuracy (hw vs true label) -> the number your supervisor asked for.
//
// NUM_IMAGES must equal NUM_TEST_IMAGES used in train_mnist_fpga.py.
// The engine is driven directly (not through mnist_top) so the 10 ms button
// debouncer does not slow the simulation.
//
// NOTE ON MEMORY: a 200-image ROM is 156,800 entries. That does NOT fit in the
// FPGA's M9K blocks, but ModelSim models it as a plain array in PC RAM, so the
// simulation runs fine. Only the on-board build is limited to ~10 images.
// ---------------------------------------------------------------------------
`timescale 1ns / 1ps

module tb_mnist;

    // Overridable from the command line / .do script so one testbench serves
    // every configuration. Defaults suit the 200-image equivalence check.
    parameter NUM_IMAGES  = 200;   // must match the exported image count
    parameter ACC_WIDTH   = 20;    // from the Python export
    parameter LIST_MISSES = 0;     // 1 = print every misclassified image
    parameter PROG_EVERY  = 100;   // progress line interval

    reg        clk = 1'b0;
    reg        rst_n = 1'b0;
    reg        start = 1'b0;
    reg  [15:0] img_index = 16'd0;
    wire [3:0] digit;
    wire       done, busy;

    always #10 clk = ~clk;           // 50 MHz -> 20 ns period

    infer_engine #(
        .IMG_SIZE        (784),
        .NUM_CLASSES     (10),
        .ACC_WIDTH       (ACC_WIDTH),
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

    integer i;
    integer rtl_errors = 0;
    integer correct    = 0;
    integer timeout;
    integer pm;                       // per-mille accuracy

    initial begin
        $readmemh("golden.mem", golden);
        $readmemh("labels.mem", labels);

        $display("=====================================================");
        $display(" MNIST accuracy over %0d images", NUM_IMAGES);
        $display("=====================================================");

        repeat (5) @(posedge clk);
        rst_n = 1'b1;
        repeat (5) @(posedge clk);

        for (i = 0; i < NUM_IMAGES; i = i + 1) begin
            img_index = i[15:0];
            @(negedge clk); start = 1'b1;
            @(negedge clk); start = 1'b0;

            timeout = 0;
            while (!done && timeout < 50000) begin
                @(negedge clk);
                timeout = timeout + 1;
            end

            if (timeout >= 50000) begin
                $display(" image %0d : TIMEOUT", i);
                rtl_errors = rtl_errors + 1;
            end else begin
                if (digit !== golden[i]) begin
                    $display(" image %0d : *** RTL MISMATCH ***  hw=%0d golden=%0d",
                             i, digit, golden[i]);
                    rtl_errors = rtl_errors + 1;
                end
                if (digit === labels[i]) correct = correct + 1;
                else if (LIST_MISSES)
                    $display(" image %0d : miss  hw=%0d true=%0d", i, digit, labels[i]);
            end

            if ((i+1) % PROG_EVERY == 0)
                $display(" ... %0d/%0d done, %0d correct so far", i+1, NUM_IMAGES, correct);
        end

        pm = (correct * 1000) / NUM_IMAGES;
        $display("-----------------------------------------------------");
        $display(" RTL vs golden mismatches : %0d   (must be 0)", rtl_errors);
        $display(" Correct                  : %0d / %0d", correct, NUM_IMAGES);
        $display(" ACCURACY                 : %0d.%0d%%", pm/10, pm%10);
        if (rtl_errors == 0)
            $display(" RTL check: PASS -- hardware matches the quantized model exactly");
        else
            $display(" RTL check: FAIL -- the RTL does not match the model");
        $display("=====================================================");
        $finish;
    end

endmodule
