// ---------------------------------------------------------------------------
// mnist_top2.v -- top level for the TWO-LAYER (784-H-10) engine.
// Identical to mnist_top.v except it instantiates infer_engine2.
//
// Behaviour:
//   * On power-up / reset it automatically classifies demo image 0.
//   * Each press of KEY_NEXT advances to the next baked-in image, re-runs the
//     inference (~157 us) and shows the predicted digit on the display.
//   * LED_BUSY is lit while an inference is running (too brief to see -- it is
//     there for scope/SignalTap debugging).
//
// PIN NAMES ARE GENERIC. The EP4CE6E22C8N ships on many different boards, so
// the actual pin numbers must come from YOUR board's schematic and go in the
// .qsf file. See README for how to do the assignment.
// ---------------------------------------------------------------------------
`timescale 1ns / 1ps

module mnist_top2 #(
    parameter NUM_TEST_IMAGES = 10,
    parameter HIDDEN          = 16,
    parameter ACT_SHIFT       = 4,
    parameter ACC1_WIDTH      = 20,
    parameter ACC2_WIDTH      = 22,
    parameter SEG_ACTIVE_LOW  = 1,    // 1 = common anode (typical)
    parameter DIG_ACTIVE_LOW  = 1     // 1 = digit enable is active low
)(
    input  wire       CLK50,      // 50 MHz system clock
    input  wire       KEY_RST,    // active-low reset pushbutton
    input  wire       KEY_NEXT,   // active-low "next image" pushbutton
    output wire [6:0] SEG,        // {g,f,e,d,c,b,a}
    output wire [3:0] DIG,        // digit-enable / common pins
    output wire       LED_BUSY
);

    wire clk = CLK50;

    // ---- reset: synchronise the release of the async assert -------------
    reg [3:0] rst_sync = 4'd0;
    always @(posedge clk or negedge KEY_RST) begin
        if (!KEY_RST) rst_sync <= 4'd0;
        else          rst_sync <= {rst_sync[2:0], 1'b1};
    end
    wire rst_n = rst_sync[3];

    // ---- pushbutton (boards wire buttons active-low, so invert) ---------
    wire btn_rise;
    debounce u_db (
        .clk   (clk),
        .rst_n (rst_n),
        .noisy (~KEY_NEXT),
        .clean (),
        .rise  (btn_rise)
    );

    // ---- image selection + start pulse ----------------------------------
    reg [15:0] img_index;
    reg       start;
    reg       booted;
    wire      busy, done;
    wire [3:0] digit;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            img_index <= 16'd0;
            start     <= 1'b0;
            booted    <= 1'b0;
        end else begin
            start <= 1'b0;
            if (!booted) begin
                booted <= 1'b1;
                start  <= 1'b1;                    // classify image 0 at boot
            end else if (btn_rise && !busy) begin
                img_index <= (img_index == NUM_TEST_IMAGES-1)
                             ? 16'd0 : img_index + 16'd1;
                start     <= 1'b1;
            end
        end
    end

    // ---- the classifier --------------------------------------------------
    infer_engine2 #(
        .IMG_SIZE        (784),
        .NUM_CLASSES     (10),
        .HIDDEN          (HIDDEN),
        .ACT_SHIFT       (ACT_SHIFT),
        .ACC1_WIDTH      (ACC1_WIDTH),
        .ACC2_WIDTH      (ACC2_WIDTH),
        .NUM_TEST_IMAGES (NUM_TEST_IMAGES)
    ) u_engine (
        .clk       (clk),
        .rst_n     (rst_n),
        .start     (start),
        .img_index (img_index),
        .digit     (digit),
        .done      (done),
        .busy      (busy)
    );

    // ---- latch the result so the display is stable -----------------------
    reg [3:0] shown;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n)     shown <= 4'd0;
        else if (done)  shown <= digit;
    end

    seg7_decoder #(.ACTIVE_LOW(SEG_ACTIVE_LOW)) u_seg (
        .value (shown),
        .seg   (SEG)
    );

    // Light only digit position 0. If your board multiplexes 4 digits you can
    // leave it like this -- a single always-enabled digit works fine.
    assign DIG      = DIG_ACTIVE_LOW ? 4'b1110 : 4'b0001;
    assign LED_BUSY = busy;

endmodule
