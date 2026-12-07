// ---------------------------------------------------------------------------
// infer_engine2.v -- two-layer MNIST classifier, 784 -> H -> 10.
//
// Parameterised by HIDDEN so the same RTL can be swept across hidden-layer
// sizes for the accuracy-vs-resources study. Set HIDDEN = 8, 16 or 32.
//
// INTEGER PIPELINE (must match the Python reference exactly):
//     acc1[h] = b1[h] + SUM_j ( x[j] * W1[h][j] )      x[j] in {0,1}
//     a[h]    = max(acc1[h], 0)                        ReLU, exact in integers
//     a8[h]   = min(a[h] >> ACT_SHIFT, 255)            requantise to uint8
//     acc2[c] = b2[c] + SUM_h ( a8[h] * W2[c][h] )
//     digit   = argmax_c acc2[c]
//
// WHY LAYER 1 STILL USES NO MULTIPLIER:
//   x[j] is binary, so x[j]*W1 collapses to "add W1 if the pixel is 1".
//   Layer 2 does need a real multiply, but only 10*H products -- one
//   time-shared 8x8 multiplier, out of the 15 available on an EP4CE6.
//
// WHY ARGMAX IS STILL VALID ON THE RAW INTEGERS:
//   acc2 is the true float logit divided by one positive constant
//   (s1 * s2 * 2^ACT_SHIFT), identical for every class, so ordering is
//   preserved and no rescaling is needed before the comparison.
//
// NOTE: unlike the single-layer design, the ReLU->shift->clamp step IS lossy,
//   so quantized accuracy must be MEASURED against float, not assumed equal.
//   The RTL is still bit-exact to the integer model -- that is what the
//   testbench proves.
//
// LATENCY: HIDDEN*(784+4) + 10*(HIDDEN+4) + 1 cycles.  (verified in simulation:
//          H=8 -> 6,425   H=16 -> 12,809   H=32 -> 25,577)
// ---------------------------------------------------------------------------
`timescale 1ns / 1ps

module infer_engine2 #(
    parameter IMG_SIZE        = 784,
    parameter NUM_CLASSES     = 10,
    parameter HIDDEN          = 16,
    parameter ACT_SHIFT       = 4,     // from the Python export
    parameter ACC1_WIDTH      = 20,
    parameter ACC2_WIDTH      = 22,
    parameter NUM_TEST_IMAGES = 10,
    parameter W1_INIT         = "w1.mem",
    parameter B1_INIT         = "b1.mem",
    parameter W2_INIT         = "w2.mem",
    parameter B2_INIT         = "b2.mem",
    parameter I_INIT          = "images.mem"
)(
    input  wire        clk,
    input  wire        rst_n,
    input  wire        start,
    input  wire [15:0] img_index,
    output reg  [3:0]  digit,
    output reg         done,
    output wire        busy
);

    localparam IMG_ADDR_BITS = $clog2(IMG_SIZE * NUM_TEST_IMAGES);
    localparam W1_ADDR_BITS  = $clog2(IMG_SIZE * HIDDEN);
    localparam W2_ADDR_BITS  = $clog2(NUM_CLASSES * HIDDEN);
    localparam H_BITS        = $clog2(HIDDEN);

    localparam S_IDLE    = 4'd0,
               S1_B0     = 4'd1,   // present layer-1 bias address
               S1_B1     = 4'd2,   // latch bias into acc1
               S1_STREAM = 4'd3,   // 784 conditional adds
               S1_FLUSH  = 4'd4,   // absorb last pipelined pixel
               S1_STORE  = 4'd5,   // ReLU + shift + clamp -> a8[h]
               S2_B0     = 4'd6,   // present layer-2 bias address
               S2_B1     = 4'd7,   // latch bias into acc2
               S2_MAC    = 4'd8,   // HIDDEN multiply-accumulates
               S2_FLUSH  = 4'd9,   // absorb last pipelined product
               S2_CMP    = 4'd10,  // running argmax
               S_DONE    = 4'd11;

    reg [3:0] state;

    reg [H_BITS-1:0]      h;        // hidden unit index, layer 1
    reg [9:0]             pix;
    reg [3:0]             cls;
    reg [H_BITS-1:0]      hh;       // hidden index, layer 2
    reg [H_BITS-1:0]      hh_d1;    // delayed one cycle for ROM alignment
    reg                   acc_en;   // S1_STREAM delayed one cycle
    reg                   mac_en;   // S2_MAC   delayed one cycle

    reg [W1_ADDR_BITS-1:0] w1_addr;
    reg [W2_ADDR_BITS-1:0] w2_addr;

    reg signed [ACC1_WIDTH-1:0] acc1;
    reg signed [ACC2_WIDTH-1:0] acc2;
    reg signed [ACC2_WIDTH-1:0] best;
    reg        [3:0]            best_cls;

    // activation store: HIDDEN bytes. Small enough to sit in registers/MLAB.
    reg [7:0] a8 [0:HIDDEN-1];
    wire [7:0] a8_rd = a8[hh_d1];

    wire [7:0]  w1_data, p_data, w2_data;
    wire [31:0] b1_data, b2_data;

    assign busy = (state != S_IDLE);

    // ---- image address = img_index*784 + pix, via shifts (no multiplier) ----
    wire [IMG_ADDR_BITS-1:0] idx_ext  = img_index;
    wire [IMG_ADDR_BITS-1:0] img_base = (idx_ext << 9) + (idx_ext << 8) + (idx_ext << 4);
    wire [IMG_ADDR_BITS-1:0] img_addr = img_base + pix;

    // ---- ReLU + requantise, combinational so S1_STORE is a single cycle ----
    wire signed [ACC1_WIDTH-1:0] relu     = (acc1 > 0) ? acc1 : {ACC1_WIDTH{1'b0}};
    wire        [ACC1_WIDTH-1:0] shifted  = relu >> ACT_SHIFT;
    wire        [7:0]            a8_next  = (shifted > 255) ? 8'd255 : shifted[7:0];

    // ---- layer-2 product: uint8 activation x int8 weight ----
    wire signed [16:0] prod = $signed({1'b0, a8_rd}) * $signed(w2_data);

    // ------------------------- memories -------------------------
    rom_sync #(.DATA_WIDTH(8),  .ADDR_WIDTH(W1_ADDR_BITS),
               .DEPTH(IMG_SIZE*HIDDEN), .INIT_FILE(W1_INIT))
        u_w1 (.clk(clk), .addr(w1_addr), .data(w1_data));

    rom_sync #(.DATA_WIDTH(32), .ADDR_WIDTH(H_BITS),
               .DEPTH(HIDDEN), .INIT_FILE(B1_INIT))
        u_b1 (.clk(clk), .addr(h), .data(b1_data));

    rom_sync #(.DATA_WIDTH(8),  .ADDR_WIDTH(W2_ADDR_BITS),
               .DEPTH(NUM_CLASSES*HIDDEN), .INIT_FILE(W2_INIT))
        u_w2 (.clk(clk), .addr(w2_addr), .data(w2_data));

    rom_sync #(.DATA_WIDTH(32), .ADDR_WIDTH(4),
               .DEPTH(NUM_CLASSES), .INIT_FILE(B2_INIT))
        u_b2 (.clk(clk), .addr(cls), .data(b2_data));

    rom_sync #(.DATA_WIDTH(8),  .ADDR_WIDTH(IMG_ADDR_BITS),
               .DEPTH(IMG_SIZE*NUM_TEST_IMAGES), .INIT_FILE(I_INIT))
        u_img (.clk(clk), .addr(img_addr), .data(p_data));

    // ------------------------- control --------------------------
    integer k;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state    <= S_IDLE;
            h        <= 0;
            pix      <= 10'd0;
            cls      <= 4'd0;
            hh       <= 0;
            hh_d1    <= 0;
            w1_addr  <= 0;
            w2_addr  <= 0;
            acc1     <= 0;
            acc2     <= 0;
            best     <= 0;
            best_cls <= 4'd0;
            digit    <= 4'd0;
            done     <= 1'b0;
            acc_en   <= 1'b0;
            mac_en   <= 1'b0;
            for (k = 0; k < HIDDEN; k = k + 1) a8[k] <= 8'd0;
        end else begin
            acc_en <= (state == S1_STREAM);
            mac_en <= (state == S2_MAC);
            done   <= 1'b0;

            case (state)

                S_IDLE: begin
                    if (start) begin
                        h       <= 0;
                        w1_addr <= 0;
                        w2_addr <= 0;
                        state   <= S1_B0;
                    end
                end

                // ---------------- layer 1 ----------------
                S1_B0: state <= S1_B1;

                S1_B1: begin
                    acc1  <= $signed(b1_data[ACC1_WIDTH-1:0]);
                    pix   <= 10'd0;
                    state <= S1_STREAM;
                end

                S1_STREAM: begin
                    if (acc_en && p_data[0])
                        acc1 <= acc1 + $signed(w1_data);

                    w1_addr <= (w1_addr == IMG_SIZE*HIDDEN-1) ? 0 : w1_addr + 1;

                    if (pix == IMG_SIZE-1) state <= S1_FLUSH;
                    else                   pix   <= pix + 10'd1;
                end

                S1_FLUSH: begin
                    if (acc_en && p_data[0])
                        acc1 <= acc1 + $signed(w1_data);
                    state <= S1_STORE;
                end

                S1_STORE: begin
                    a8[h] <= a8_next;                 // ReLU + shift + clamp
                    if (h == HIDDEN-1) begin
                        cls   <= 4'd0;
                        state <= S2_B0;
                    end else begin
                        h     <= h + 1;
                        state <= S1_B0;
                    end
                end

                // ---------------- layer 2 ----------------
                S2_B0: state <= S2_B1;

                S2_B1: begin
                    acc2  <= $signed(b2_data[ACC2_WIDTH-1:0]);
                    hh    <= 0;
                    state <= S2_MAC;
                end

                S2_MAC: begin
                    hh_d1 <= hh;
                    if (mac_en)
                        acc2 <= acc2 + prod;

                    w2_addr <= (w2_addr == NUM_CLASSES*HIDDEN-1) ? 0 : w2_addr + 1;

                    if (hh == HIDDEN-1) state <= S2_FLUSH;
                    else                hh    <= hh + 1;
                end

                S2_FLUSH: begin
                    hh_d1 <= hh;
                    if (mac_en)
                        acc2 <= acc2 + prod;
                    state <= S2_CMP;
                end

                S2_CMP: begin
                    // strict '>' so ties go to the LOWER class index,
                    // matching numpy argmax
                    if (cls == 4'd0 || acc2 > best) begin
                        best     <= acc2;
                        best_cls <= cls;
                    end
                    if (cls == NUM_CLASSES-1) state <= S_DONE;
                    else begin
                        cls   <= cls + 4'd1;
                        state <= S2_B0;
                    end
                end

                S_DONE: begin
                    digit <= best_cls;
                    done  <= 1'b1;
                    state <= S_IDLE;
                end

                default: state <= S_IDLE;

            endcase
        end
    end

endmodule
