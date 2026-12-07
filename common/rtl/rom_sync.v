// ---------------------------------------------------------------------------
// rom_sync.v -- generic synchronous ROM, initialised from a hex file.
//
// The registered output is what makes Quartus infer an M9K block RAM on the
// Cyclone IV. Do NOT change this to a combinational read: an asynchronous
// read of 8192 bytes would be built as a giant mux out of logic elements and
// would not fit in an EP4CE6.
//
// Read latency is 1 clock: data presented in cycle N+1 corresponds to the
// address that was on 'addr' during cycle N.
// ---------------------------------------------------------------------------
`timescale 1ns / 1ps

module rom_sync #(
    parameter DATA_WIDTH = 8,
    parameter ADDR_WIDTH = 13,
    parameter DEPTH      = 8192,          // keep = 2**ADDR_WIDTH (no cost:
                                          // M9K granularity rounds up anyway)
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
