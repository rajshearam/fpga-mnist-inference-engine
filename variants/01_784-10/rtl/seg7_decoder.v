// ---------------------------------------------------------------------------
// seg7_decoder.v -- 4-bit value (0..9) to seven-segment pattern.
//
// Segment order is {g,f,e,d,c,b,a}, i.e. bit0 = segment 'a'.
//
// POLARITY: most cheap EP4CE6E22 boards use a COMMON-ANODE display, where a
// segment lights when its pin is driven LOW -> keep ACTIVE_LOW = 1.
// If your display is common-cathode, set ACTIVE_LOW = 0. Check your board
// schematic; if the digit shows up inverted (all segments on except the right
// ones), this parameter is the thing to flip.
// ---------------------------------------------------------------------------
`timescale 1ns / 1ps

module seg7_decoder #(
    parameter ACTIVE_LOW = 1
)(
    input  wire [3:0] value,
    output wire [6:0] seg
);
    reg [6:0] pat;                      // active-high pattern

    always @(*) begin
        case (value)
            4'd0:    pat = 7'b0111111;
            4'd1:    pat = 7'b0000110;
            4'd2:    pat = 7'b1011011;
            4'd3:    pat = 7'b1001111;
            4'd4:    pat = 7'b1100110;
            4'd5:    pat = 7'b1101101;
            4'd6:    pat = 7'b1111101;
            4'd7:    pat = 7'b0000111;
            4'd8:    pat = 7'b1111111;
            4'd9:    pat = 7'b1101111;
            default: pat = 7'b1000000;  // '-' for out-of-range
        endcase
    end

    assign seg = ACTIVE_LOW ? ~pat : pat;

endmodule
