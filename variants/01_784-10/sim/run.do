# ModelSim script for variant 784-10. Run:  vsim -c -do run.do
if {[file exists work]} { vdel -all }
vlib work
vlog -work work ../rtl/rom_sync.v
vlog -work work ../rtl/infer_engine.v
vlog -work work tb_mnist.v
vsim -c work.tb_mnist -gNUM_IMAGES=200 -gACC_WIDTH=20 -do "run -all; quit -f"
