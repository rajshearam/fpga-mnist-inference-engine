# Variant 784-16-10

Self-contained. Everything for this variant is in this folder.

| | |
|---|---|
| Hidden units | 16 |
| Float accuracy | 94.19% |
| **Integer accuracy (10,000 images)** | **94.07%** |
| Quantisation loss | +0.12 pp |
| Cycles per inference | 12,809 |
| Latency @ 50 MHz | 256.2 us |
| Predicted M9K | 24/30  |
| Multipliers | 1 |
| Top-level entity | `mnist_top2` |

## 1. Verify in simulation

```powershell
cd sim
vsim -c -do run.do
```

`run.do` already has this variant's parameters. Expect:

```
 RTL vs reference : 0 mismatches  (must be 0)
```

Zero mismatches is the result that matters. The accuracy printed there is only
over 200 images -- the real figure is **94.07%**, measured on all
10,000 in Python using the same integer pipeline.

## 2. Compile in Quartus

Create the project **inside `quartus/`** -- the memory files are already there.

1. New Project Wizard, folder `quartus/`, name `mnist`
2. Top-level entity: **`mnist_top2`**
3. Add from `../rtl/`: `rom_sync.v`, `infer_engine2.v`, `seg7_decoder.v`, `debounce.v`, `mnist_top2.v`
4. Add `mnist.sdc`
5. Device: Cyclone IV E, **EP4CE6E22C8N**
6. These parameters are already set at the top of `../rtl/mnist_top2.v` in this folder (the only file here that differs from `common/rtl/`):

```verilog
    parameter HIDDEN          = 16;
    parameter ACT_SHIFT       = 3;
    parameter ACC1_WIDTH      = 20;
    parameter ACC2_WIDTH      = 20;
    parameter NUM_TEST_IMAGES = 10;
```

7. Pin Planner: assign `CLK50`, `KEY_RST`, `KEY_NEXT`, `SEG[6:0]`, `DIG[3:0]`,
   `LED_BUSY` from your board schematic.
   Device and Pin Options -> Unused Pins -> **As input tri-stated**.
8. Ctrl+L to compile.

Record into RESULTS.md: logic elements, M9K blocks, multipliers, Fmax.

## 3. Program the board

Tools -> Programmer -> `quartus/output_files/mnist_top2.sof` -> Start.

Boots showing image 0; `KEY_NEXT` advances. Check against `quartus/labels.mem`.

## Files

```
rtl/       the 5 Verilog files this variant uses
sim/       testbench, run.do, and 200-image memory files
quartus/   10-image memory files, weights, mnist.sdc -- build the project here
params.json  every number above, machine readable
```

Apart from the parameter lines in `rtl/mnist_top2.v`, the RTL here is a copy of `common/rtl/`. To change anything else, edit `common/rtl/` and re-run
`python build_variant.py 16`, so that the comparison stays controlled.
