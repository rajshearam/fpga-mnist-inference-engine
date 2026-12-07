// ---------------------------------------------------------------------------
// debounce.v -- 2-flop synchroniser + counter debouncer with edge detect.
// CNT_MAX = 500_000 -> 10 ms at 50 MHz, comfortably longer than switch bounce.
// 'rise' is a 1-cycle pulse when the debounced level goes 0 -> 1.
// ---------------------------------------------------------------------------
`timescale 1ns / 1ps

module debounce #(
    parameter CNT_MAX = 20'd500_000
)(
    input  wire clk,
    input  wire rst_n,
    input  wire noisy,      // already de-inverted: 1 = pressed
    output reg  clean,
    output reg  rise
);
    reg [19:0] cnt;
    reg        s1, s2;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            s1 <= 1'b0; s2 <= 1'b0; clean <= 1'b0; cnt <= 20'd0; rise <= 1'b0;
        end else begin
            s1   <= noisy;
            s2   <= s1;
            rise <= 1'b0;
            if (s2 != clean) begin
                if (cnt == CNT_MAX) begin
                    clean <= s2;
                    cnt   <= 20'd0;
                    if (s2) rise <= 1'b1;
                end else begin
                    cnt <= cnt + 20'd1;
                end
            end else begin
                cnt <= 20'd0;
            end
        end
    end
endmodule
