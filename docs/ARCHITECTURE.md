# Architecture and verification

How the inference engine works: system overview, the integer pipeline it implements, the control FSM, and how the RTL is verified against a software reference.

## System overview

```
HOST PC (software, before synthesis)                       FPGA (Cyclone IV, all data on chip)
-----------------------------------                        -----------------------------------------------
MNIST (60,000 train / 10,000 test)                           weight ROM(s)  --\
   -> binarize (X/255 >= 0.5)                                bias ROM(s)    ---+-> accumulate unit -> (V2-V4: ReLU,
   -> train in PyTorch (float32, Adam, 20 epochs)            image ROM      --/     (conditional add)   shift, clamp)
   -> quantize to int8 weights, int32 biases                     ^                                     -> layer-2 MAC
   -> pick activation shift s (V2-V4)                            |                                        (1 multiplier)
   -> export .mem files  ------ initial ROM contents ------->  Control FSM  ----addresses, enables---->   -> argmax -> digit
   -> integer reference model (Python) -> golden.mem                                                       -> 7-segment display
```

Key design idea: **time-multiplexing**. One accumulator is reused for every neuron. The FSM walks through the 784 pixels, one per clock cycle, and adds the neuron's weight when the pixel is 1. Memory is read-only and holds all parameters; the design has no processor, no external memory and no instruction fetch.


## The integer reference model (what the hardware computes, bit for bit)
```
acc1[h] = b1[h] + SUM_{j=0..783} x[j] * W1[h][j]        x[j] in {0,1}       (layer 1: only conditional additions)
a[h]    = max(acc1[h], 0)                               ReLU (exact in integers)
a8[h]   = min(a[h] >> ACT_SHIFT, 255)                   re-quantize to uint8 (LOSSY: shift + clamp)
acc2[c] = b2[c] + SUM_{h=0..H-1} a8[h] * W2[c][h]       10*H multiplications, one shared multiplier
digit   = argmax_c acc2[c]                              ties go to the lowest class index
```
V1: `acc[c] = b[c] + SUM_j x[j] * W[c][j]`, `digit = argmax_c acc[c]`.

**Why the argmax is valid on raw integers:** every class's accumulator is the true float logit divided by the same positive constant, so ordering is preserved up to integer rounding. (Do not say the quantization is "provably lossless". The scale cancels, but rounding to integers is a real effect; it was measured and was 0.00 points for V1. For V2–V4 the ReLU, shift and clamp stage is lossy, so quantized accuracy must be measured, not assumed.)

## `.mem` files (ROM initialization)
Plain text, one hexadecimal word per line, read by Verilog `$readmemh`. Signed values are stored as two's complement.
- `weights.mem` (V1): 7,840 lines, 8-bit; index = `class*784 + pixel`.
- `w1.mem` (V2–V4): H·784 lines, 8-bit; index = `h*784 + pixel` (neuron-major).
- `w2.mem`: 10·H lines, 8-bit; index = `class*H + h` (class-major).
- `bias.mem` / `b1.mem` / `b2.mem`: 32-bit words (8 hex digits).
- `images.mem`: one byte per pixel (value 00 or 01), 784 lines per image.
- `labels.mem`, `golden.mem`: one hex digit per image (true label; integer-model prediction).

The ordering is chosen so that the FSM can address every ROM with a **free-running counter** that simply increments (no multiplications for addressing).


## Hardware: the finite-state machine and datapath

### Top level (`mnist_top` for V1, `mnist_top2` for V2–V4)
- Inputs: `CLK50` (50 MHz), `KEY_RST` (active-low reset button), `KEY_NEXT` (active-low "next image" button). Outputs: `SEG[6:0]` seven-segment segments, `DIG[3:0]` digit enables (only digit position 0 is lit), `LED_BUSY`.
- **Reset:** asynchronous assert, synchronous release through a 4-flip-flop shift register (`rst_sync`).
- **Button:** inverted (active low), passed through the debouncer `debounce` (two-flip-flop synchronizer plus a 20-bit counter, `CNT_MAX = 500,000` cycles = 10 ms at 50 MHz) that outputs a one-cycle `rise` pulse.
- **Control of the engine:** at boot the top module classifies image 0 automatically. Each button press (when the engine is not busy) increments `img_index` modulo `NUM_TEST_IMAGES` (10) and generates a one-cycle `start` pulse.
- **Result display:** when the engine pulses `done`, the 4-bit `digit` is latched into `shown`; `seg7_decoder` converts it to seven-segment patterns (active-low common anode by default). `LED_BUSY` shows the engine's `busy` signal (too brief to see by eye).

### Engine interface (`infer_engine` for V1, `infer_engine2` for V2–V4)
| Port | Direction | Meaning |
|---|---|---|
| `clk` | in | 50 MHz clock |
| `rst_n` | in | active-low reset (to state IDLE) |
| `start` | in | one-cycle pulse; ignored unless the engine is in IDLE |
| `img_index[15:0]` | in | which stored image to classify; **must stay stable during an inference** |
| `digit[3:0]` | out | predicted class, valid when `done` is high |
| `done` | out | one-cycle pulse when the result is ready |
| `busy` | out | high whenever the state is not IDLE |

Parameters: `IMG_SIZE=784`, `NUM_CLASSES=10`, `HIDDEN` (8/16/32), `ACT_SHIFT`, `ACC1_WIDTH`, `ACC2_WIDTH`, `NUM_TEST_IMAGES`, ROM init file names.

### Memories (`rom_sync`)
A synchronous ROM: `always @(posedge clk) data <= mem[addr];` initialized with `$readmemh`. **The data appears one clock cycle after the address is presented.** Quartus infers these as M9K blocks. V2–V4 have five ROMs: W1 (H·784 × 8 bit), b1 (H × 32 bit), W2 (10·H × 8 bit), b2 (10 × 32 bit), image ROM (784·N × 8 bit). V1 has three: weights (7,840 × 8), bias (10 × 32), image.

**Image address** = `img_index*784 + pix`, formed with shifts and adds: `(i<<9) + (i<<8) + (i<<4)` (784 = 512 + 256 + 16), so no multiplier is used for addressing.

### Registers used by the FSM (V2–V4)
`state` (4 bits); `h` (hidden-neuron index in layer 1); `pix` (pixel counter 0..783); `cls` (output class 0..9); `hh` (hidden index in layer 2) and `hh_d1` (the same index delayed one cycle); `acc_en`, `mac_en` (enable flags that are the state signals delayed one cycle); `w1_addr`, `w2_addr` (free-running ROM address counters); `acc1`, `acc2` (signed accumulators); `best`, `best_cls` (running maximum score and its class); `a8[0..H-1]` (the H activation bytes of the hidden layer, kept in registers).

### The FSM, V2–V4 (12 states)
State encoding: IDLE=0, S1_B0=1, S1_B1=2, S1_STREAM=3, S1_FLUSH=4, S1_STORE=5, S2_B0=6, S2_B1=7, S2_MAC=8, S2_FLUSH=9, S2_CMP=10, S_DONE=11.

**State diagram**
```
                         +-------------------------------- next hidden neuron (h != H-1) ---------------------+
                         v                                                                                   |
IDLE --start--> S1_B0 -> S1_B1 -> S1_STREAM (784 cycles) -> S1_FLUSH -> S1_STORE --(h == H-1)--> S2_B0 -> S2_B1 -> S2_MAC (H cycles) -> S2_FLUSH -> S2_CMP --(cls == 9)--> S_DONE -> IDLE
   ^                                                                    |                          ^                                                  |
   |                                                                    +-- (h != H-1: h++) ---+   +------------------ next class (cls++) -----------+
   +-------------------------------------------------------------------------------------------------------------------------------------------------+
```
(Layer 1 loops over the H hidden neurons; layer 2 loops over the 10 classes.)

**State table**

| State | Cycles | What happens | Next state |
|---|---|---|---|
| IDLE | until `start` | Wait. On `start`: `h<=0`, `w1_addr<=0`, `w2_addr<=0`. | S1_B0 |
| S1_B0 | 1 | The bias ROM address (`h`) is presented; the ROM output will be valid next cycle. | S1_B1 |
| S1_B1 | 1 | `acc1 <= b1_data` (layer-1 bias loaded into the accumulator); `pix <= 0`. | S1_STREAM |
| S1_STREAM | 784 | Each cycle presents `img_addr = img_index*784 + pix` and `w1_addr` to the ROMs and increments `w1_addr`. When `acc_en` is 1 and the pixel bit `p_data[0]` is 1: `acc1 <= acc1 + w1_data`. `pix` counts 0..783. | S1_FLUSH when `pix == 783` |
| S1_FLUSH | 1 | Absorbs the last pixel whose data arrives one cycle late (same conditional add). | S1_STORE |
| S1_STORE | 1 | ReLU, shift, clamp: `a8[h] <= min(max(acc1,0) >> ACT_SHIFT, 255)` (combinational logic, single cycle). If `h == H-1`: `cls<=0`, go to layer 2; else `h<=h+1`, repeat layer 1 for the next neuron. | S2_B0 or S1_B0 |
| S2_B0 | 1 | Present the layer-2 bias address (`cls`). | S2_B1 |
| S2_B1 | 1 | `acc2 <= b2_data`; `hh <= 0`. | S2_MAC |
| S2_MAC | H | Each cycle: `hh_d1 <= hh`; if `mac_en`: `acc2 <= acc2 + a8[hh_d1] * w2_data` (uint8 × int8 → 17-bit product, the single shared multiplier); `w2_addr` increments; `hh` counts 0..H-1. | S2_FLUSH when `hh == H-1` |
| S2_FLUSH | 1 | Absorbs the last product (one cycle late). | S2_CMP |
| S2_CMP | 1 | Running argmax: if `cls == 0` or `acc2 > best` then `best <= acc2`, `best_cls <= cls`. If `cls == 9` go to S_DONE; else `cls <= cls+1`. **Strict `>`, so ties go to the lower class index** (same as numpy argmax). | S_DONE or S2_B0 |
| S_DONE | 1 | `digit <= best_cls`; `done <= 1` for one cycle. | IDLE |

**Why there are "B0/B1" and "FLUSH" states (the pipeline alignment).** The ROMs are synchronous, so data arrives **one cycle after the address**. Therefore: (a) a bias needs two cycles (present address, then latch data); (b) in the streaming states the pixel and weight for step *k* arrive during step *k+1*; the enable `acc_en` is the state signal delayed by one cycle (`acc_en <= (state == S1_STREAM)`), so the very first STREAM cycle does not add (data not yet valid) and the extra FLUSH cycle performs the last addition; (c) layer 2 does the same with `mac_en` and `hh_d1`, which delays the activation index by one cycle to line it up with the weight coming from the ROM.

**Address generation without multipliers.** `w1_addr` and `w2_addr` are free-running counters. Because the weights are stored neuron-major / class-major, a neuron's 784 weights are consecutive, and after 784 increments the counter points to the start of the next neuron. The counters wrap to 0 at the end of the ROM, ready for the next inference. `w1_addr` increments only in S1_STREAM; `w2_addr` only in S2_MAC.

**Cycle accounting (derivation of the latency formula).**
- One hidden neuron: S1_B0 (1) + S1_B1 (1) + S1_STREAM (784) + S1_FLUSH (1) + S1_STORE (1) = **788** cycles.
- One output class: S2_B0 (1) + S2_B1 (1) + S2_MAC (H) + S2_FLUSH (1) + S2_CMP (1) = **H + 4** cycles.
- Plus S_DONE: 1 cycle.
- **C(H) = 788·H + 10·(H + 4) + 1.** H = 8: 6,425; H = 16: 12,809; H = 32: 25,577. At 50 MHz each cycle is 20 ns, e.g. 12,809 cycles = 256.2 µs. The testbench measures exactly these cycle counts.

**Worked example (H = 8).** Layer 1 takes 8 × 788 = 6,304 cycles; layer 2 takes 10 × 12 = 120 cycles; S_DONE 1 cycle; total 6,425 cycles = 128.5 µs. During layer 1 the accumulator makes up to 784 conditional additions per neuron (one per pixel equal to 1), no multiplication. Layer 2 performs 10 × 8 = 80 multiplications on one multiplier.

**Control properties to state or rely on.**
- No instruction set, no program counter; the control is a fixed sequence (hard-wired).
- One ROM read per memory per cycle; no stalls; completely deterministic timing (latency is the same for every image).
- All arithmetic is signed two's complement; biases are 32-bit in ROM but only the lower ACC bits are used.
- `start` is accepted only in IDLE; `img_index` must not change while `busy`.
- The 10-class result is registered; `done` is a single-cycle pulse; the top module latches `digit` into `shown`.

### The FSM, V1 (7 states, single layer)
States: IDLE=0, S_BIAS0=1, S_BIAS1=2, S_STREAM=3, S_FLUSH=4, S_CMP=5, S_DONE=6.

`IDLE --start--> BIAS0 -> BIAS1 -> STREAM (784) -> FLUSH -> CMP --(cls != 9: cls++)--> BIAS0 ... --(cls == 9)--> DONE -> IDLE`

For each class `c`: BIAS0 present bias address `c`; BIAS1 load `acc <= bias[c]`; STREAM add the class-`c` weight whenever the pixel is 1 (784 cycles, `w_addr` free-running over 7,840 weights); FLUSH absorb the last pixel; CMP running argmax with strict `>`. Cycles: **10 × (784 + 4) + 1 = 7,881** = 157.6 µs. No multiplier is used anywhere (0 embedded multipliers). The accumulator is 20 bits.

**Comparison of V1 and V2–V4 latency (the counter-intuitive result).** V1 passes over the 784 pixels 10 times (one pass per output class). V2 passes over them only 8 times (one per hidden neuron) and its layer 2 costs only 120 cycles, so V2 is faster than V1 even though it is a larger "network". In this architecture, **latency is governed by the width of the first layer, not by model capacity**.

### Synthesis and constraints
Quartus Prime 18.0 (Lite Edition), device EP4CE6E22C8N, 50 MHz clock constraint (`create_clock -period 20.000`), asynchronous pushbuttons and seven-segment outputs excluded from timing. ModelSim for functional simulation, testbenches `tb_mnist.v` (V1) and `tb_mnist2.v` (V2–V4).


## Verification methodology

### The measurement shortcut
Simulating 10,000 images per variant in ModelSim takes hours and is unnecessary:
1. Accuracy is computed **in Python on all 10,000 test images using the exact integer pipeline** (not the float model).
2. RTL simulation proves the hardware reproduces that integer model **bit-exactly** (zero mismatches).
3. Because the equivalence is exact, the Python 10,000-image accuracy **is** the hardware's accuracy.

### Three levels
1. **Python integer model** on all 10,000 test images.
2. **Self-checking testbench:** for each image it asserts `start`, waits for `done`, compares `digit` with `golden.mem` (RTL mismatch) and with `labels.mem` (accuracy), counts cycles per inference, and passes only if mismatches = 0. Results: all four variants pass on the 200-image subset with 0 mismatches (correct counts V1 193/200, V2 191/200, V3 195/200, V4 197/200, higher than the full-test-set accuracies because the subset is only the first 200 test images). **V1 and V3 were also simulated on all 10,000 images** with 0 mismatches: V1 9,210 correct (92.1 %); V3 9,407 correct (94.07 %, 12,809 cycles per inference). The cycle counts reported by the testbench equal the formula for every variant.
3. **Board test:** the design is programmed into the FPGA; ten test images in the image ROM are selected with a push button; the predicted digit is read on the seven-segment display. Result: **9 of 10 correct**; the error is image 8 (true 5, predicted 6). (The variant on the board is not recorded in the files; say `[variant to be stated]` unless the authors tell you.)

### Controlled variables
Same binarization, int8 with one global scale per layer, 20 epochs, Adam 1e-3, batch 128, seed 0, 10,000 test images, 50 MHz clock. Only the hidden size H changes. Each variant's `params.json` stores the SHA-256 of the RTL it used, and `compare.py` verifies identical hardware descriptions apart from parameters.

### What "bit-exact" means here
For every tested image, the hardware's predicted digit equals the digit predicted by the Python integer pipeline (identical integer arithmetic, same tie rule). Accuracy numbers are therefore properties of the integer model and hold for the hardware.
