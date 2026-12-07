`timescale 1ns / 1ps

module infer_engine #(
    parameter IMG_SIZE        = 784,   // 28*28
    parameter NUM_CLASSES     = 10,
    parameter ACC_WIDTH       = 20,    
                                      
    parameter NUM_TEST_IMAGES = 10,
    parameter W_INIT          = "weights.mem",
    parameter B_INIT          = "bias.mem",
    parameter I_INIT          = "images.mem"
)(
    input  wire       clk,
    input  wire       rst_n,
    input  wire       start,       
    input  wire [15:0] img_index,// which image to classify
    output reg  [3:0] digit, // predicted digit
    output reg        done,      
    output wire       busy
);

    localparam S_IDLE   = 3'd0,
               S_BIAS0  = 3'd1,   // present bias address, wait for ROM
               S_BIAS1  = 3'd2,   // latch bias into accumulator
               S_STREAM = 3'd3,   // sweep all 784 pixels
               S_FLUSH  = 3'd4,  
               S_CMP    = 3'd5,  // running argmax to compare between the classified digit
               S_DONE   = 3'd6;

    // Image address must span the WHOLE image ROM: NUM_TEST_IMAGES * 784 words.
    // $clog2 sizes it automatically -> 13 bits for 10 images, 18 bits for 200.
    localparam IMG_ADDR_BITS = $clog2(IMG_SIZE * NUM_TEST_IMAGES);

    reg  [2:0]  state;
    reg  [3:0]  cls;       // current class 0 to 9
    reg  [9:0]  pix;       // current pixel 0 to 783
    reg  [12:0] w_addr;    //  from 0 to 7839 as 10*784 
    reg         acc_en;    // stream_en delayed 1 cycle

    reg signed [ACC_WIDTH-1:0] acc;
    reg signed [ACC_WIDTH-1:0] best; // for highest logit 
    reg        [3:0]           best_cls;// for highest class 0 to 9

    // image base address = img_index * 784, built from shifts so that
    // no DSP block is consumed (784 = 512 + 256 + 16) 512=2^9, 256=2^8, 16=2^4
    wire [IMG_ADDR_BITS-1:0] idx_ext  = img_index;
    wire [IMG_ADDR_BITS-1:0] img_base = (idx_ext << 9) + (idx_ext << 8) + (idx_ext << 4);
	// idx<<9  means idx*2^9 basically left shifting it by 9 bits
    wire [IMG_ADDR_BITS-1:0] img_addr = img_base + pix;

    wire [7:0]  w_data;
    wire [7:0]  p_data;
    wire [31:0] b_data;

    assign busy = (state != S_IDLE);

    
    rom_sync #(.DATA_WIDTH(8),  .ADDR_WIDTH(13), .DEPTH(IMG_SIZE*NUM_CLASSES), .INIT_FILE(W_INIT))
        u_wrom (.clk(clk), .addr(w_addr),   .data(w_data));

    rom_sync #(.DATA_WIDTH(8),  .ADDR_WIDTH(IMG_ADDR_BITS), .DEPTH(IMG_SIZE*NUM_TEST_IMAGES), .INIT_FILE(I_INIT))
        u_irom (.clk(clk), .addr(img_addr), .data(p_data));

    rom_sync #(.DATA_WIDTH(32), .ADDR_WIDTH(4),  .DEPTH(NUM_CLASSES), .INIT_FILE(B_INIT))
        u_brom (.clk(clk), .addr(cls),      .data(b_data));

    
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state    <= S_IDLE;
            cls      <= 4'd0;
            pix      <= 10'd0;
            w_addr   <= 13'd0;
            acc      <= {ACC_WIDTH{1'b0}};
            best     <= {ACC_WIDTH{1'b0}};
            best_cls <= 4'd0;
            digit    <= 4'd0;
            done     <= 1'b0;
            acc_en   <= 1'b0;
        end else begin
            acc_en <= (state == S_STREAM);   
            done   <= 1'b0;                 

            case (state)

                S_IDLE: begin
                    if (start) begin
                        cls    <= 4'd0;
                        w_addr <= 13'd0;
                        state  <= S_BIAS0;
                    end
                end

                // cls is already stable here, so the bias ROM latches it at
                // the end of this cycle and presents it during S_BIAS1.
                S_BIAS0: state <= S_BIAS1;

                S_BIAS1: begin
                    acc   <= $signed(b_data[ACC_WIDTH-1:0]);
                    pix   <= 10'd0;
                    state <= S_STREAM;
                end

                S_STREAM: begin
                    if (acc_en && p_data[0])
                        acc <= acc + $signed(w_data);

                    w_addr <= (w_addr == IMG_SIZE*NUM_CLASSES-1)
                              ? 13'd0 : w_addr + 13'd1;

                    if (pix == IMG_SIZE-1) state <= S_FLUSH;
                    else                   pix   <= pix + 10'd1;
                end

                // last pixel's ROM data lands here
                S_FLUSH: begin
                    if (acc_en && p_data[0])
                        acc <= acc + $signed(w_data);
                    state <= S_CMP;
                end

                S_CMP: begin
                    if (cls == 4'd0 || acc > best) begin
                        best     <= acc;
                        best_cls <= cls;
                    end
                    if (cls == NUM_CLASSES-1) begin
                        state <= S_DONE;
                    end else begin
                        cls   <= cls + 4'd1;
                        state <= S_BIAS0;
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
