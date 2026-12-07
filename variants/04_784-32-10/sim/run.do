# ModelSim script for variant 784-32-10. Run:  vsim -c -do run.do
if {[file exists work]} { vdel -all }
vlib work
vlog -work work ../rtl/rom_sync.v
vlog -work work ../rtl/infer_engine2.v
vlog -work work tb_mnist2.v
vsim -c work.tb_mnist2 -gNUM_IMAGES=200 -gHIDDEN=32 -gACT_SHIFT=3 -gACC1_WIDTH=20 -gACC2_WIDTH=21 -do "run -all; quit -f"
