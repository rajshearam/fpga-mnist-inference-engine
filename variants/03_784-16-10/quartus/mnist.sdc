# ---------------------------------------------------------------------------
# mnist.sdc -- timing constraints for the MNIST classifier on EP4CE6E22C8N.
# Add this file to the Quartus project (Assignments > Settings > TimeQuest).
# ---------------------------------------------------------------------------

# 50 MHz system clock -> 20 ns period
create_clock -name clk -period 20.000 [get_ports CLK50]

derive_clock_uncertainty

# Pushbuttons are asynchronous and already double-flopped in debounce.v,
# and the seven-segment outputs are DC -- exclude them from timing analysis.
set_false_path -from [get_ports {KEY_RST KEY_NEXT}] -to [all_registers]
set_false_path -from [all_registers] -to [get_ports {SEG[*] DIG[*] LED_BUSY}]
