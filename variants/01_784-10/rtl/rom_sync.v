`timescale 1ns / 1ps

module rom_sync #(
    parameter DATA_WIDTH = 8,
    parameter ADDR_WIDTH = 13,
    parameter DEPTH      = 8192,         
    parameter INIT_FILE  = "weights.mem"
)(
    input  wire                  clk,
    input  wire [ADDR_WIDTH-1:0] addr,
    output reg  [DATA_WIDTH-1:0] data
);

    reg [DATA_WIDTH-1:0] mem [0:DEPTH-1];

    initial begin
        $readmemh(INIT_FILE, mem);
    end

    always @(posedge clk) begin
        data <= mem[addr];
    end

endmodule
