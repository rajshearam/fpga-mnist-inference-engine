# Results

All numbers are for the 10,000 MNIST test images. Accuracy is that of the integer model, which the RTL reproduces bit for bit (see `ARCHITECTURE.md`). Reproduce every accuracy and confusion matrix with `python analysis/verify_integer_model.py`.


## Accuracy and latency
| Variant | Parameters (all weights and biases) | Float acc. (%) | Integer acc. (%) = hardware | Quantization loss (pp) | Cycles | Latency at 50 MHz (µs) | Throughput (images/s) |
|---|---|---|---|---|---|---|---|
| V1 784-10 | 7,850 | 92.10 | 92.10 | 0.00 | 7,881 | 157.6 | 6,344 |
| V2 784-8-10 | 6,370 | 91.72 | 91.62 | +0.10 | 6,425 | 128.5 | 7,782 |
| V3 784-16-10 | 12,730 | 94.19 | 94.07 | +0.12 | 12,809 | 256.2 | 3,904 |
| V4 784-32-10 | 25,450 | 96.30 | 96.42 | −0.12 | 25,577 | 511.5 | 1,955 |

Correct classifications out of 10,000 (integer model): V1 9,210, V2 9,162, V3 9,407, V4 9,642.

Quantization loss = float minus integer accuracy (positive = loss). It is at most 0.12 points and changes sign. With one training run each, this is within noise; the safe statement is "int8 quantization with one global scale per layer costs practically nothing on this task".

Observations: H = 16 adds +1.97 points over V1 and H = 32 adds +4.32 points. H = 8 is 0.48 points **below** V1 but 18.5 % faster. From V2 to V4 latency grows almost linearly with H because each hidden neuron adds one 784-cycle pass.

## Resources, timing and estimated power (Quartus fitter, timing analyzer, power analyzer)
| Variant | Logic elements (of 6,272) | Registers | Memory bits (of 276,480) | M9K blocks (of 30) | Embedded multipliers | Fmax (MHz) | Setup slack at 50 MHz (ns) | Total power (mW) | Core dynamic (mW) | Core static (mW) | I/O (mW) | Dynamic energy per inference (µJ) | Total energy per inference (µJ) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| V1 | 208 (3.3 %) | 142 | 70,560 (26 %) | 9 (30 %) | 0 | 121.45 | +11.766 | 75.79 | 6.36 | 42.85 | 26.57 | 1.00 | 11.94 |
| V2 | 357 (5.7 %) | 258 | 58,656 (21 %) | 10 (33 %) | 1 | 76.49 | +6.926 | 77.04 | 7.58 | 42.87 | 26.59 | 0.97 | 9.90 |
| V3 | 468 (7.5 %) | 329 | 109,472 (40 %) | 18 (60 %) | 1 | 67.63 | +5.214 | 78.74 | 9.26 | 42.90 | 26.58 | 2.37 | 20.17 |
| V4 | 922 (14.7 %) | 463 | 208,544 (75 %) | 26 (87 %) | 1 | 68.11 | +5.318 | 79.92 | 10.38 | 42.97 | 26.57 | 5.31 | 40.88 |

- Logic, M9K blocks, memory bits, registers, Fmax and slack are from the Quartus reports in the project (slow 1200 mV, 85 °C model). Fmax is above 50 MHz for every variant, so timing is met at 50 MHz.
- Power figures (slow 1200 mV, 85 °C) are **estimates** from the Quartus power analysis (the report file is not included in this repository). Energy per inference = power × latency (dynamic energy uses core dynamic power only). Static plus I/O power is 87–92 % of total power and does not depend on H, so total power varies only about 5 %; shorter latency is the most effective way to lower energy per inference here.

## Memory: predicted versus actual, and the 1-bit image ROM effect
The study protocol predicted M9K usage by assuming whole-block allocation of every 8-bit ROM: V1 17, V2 18, V3 24, V4 **36** (does not fit in 30). The Quartus fitter reports **9, 10, 18, 26**, so V4 **does fit** (26/30). Reason: the image ROM stores one **byte** per pixel in the source (`images.mem` holds 00/01), but the datapath reads only **bit 0** (`p_data[0]`), so synthesis keeps only 1 bit per pixel (7,840 bits for 10 images; about 1 M9K block instead of 8). Evidence: the fitter's total memory bits equal the weight storage plus 7,840 image bits: V1 = 7,840×8 + 7,840 = 70,560; V2 = 6,272×8 + 80×8 + 7,840 = 58,656; V3 = 12,544×8 + 160×8 + 7,840 = 109,472; in V4 the layer-2 weights are not counted as block memory (200,704 + 7,840 = 208,544). The bias ROMs do not appear in the block-memory totals. The block count (87 % for V4) is higher than the bit count (75 %) because each ROM is rounded up to whole blocks. Between V3 and V4 each added hidden neuron costs about half a block, so only a few more hidden neurons would fit; a bigger first layer needs weight compression, lower-bit weights or external memory, not more logic.

## Accuracy by digit (percent, 10,000 test images)
| digit | images | V1 | V2 | V3 | V4 |
|---|---|---|---|---|---|
| 0 | 980 | 97.6 | 96.1 | 98.1 | 98.3 |
| 1 | 1,135 | 98.0 | 97.4 | 98.3 | 98.9 |
| 2 | 1,032 | 90.1 | 88.3 | 92.0 | 96.2 |
| 3 | 1,010 | 88.7 | 88.7 | 93.8 | 95.8 |
| 4 | 982 | 92.4 | 94.0 | 93.2 | 95.0 |
| 5 | 892 | 86.9 | 88.2 | 90.6 | 96.1 |
| 6 | 958 | 94.7 | 94.7 | 95.6 | 96.7 |
| 7 | 1,028 | 91.7 | 91.5 | 93.0 | 96.4 |
| 8 | 974 | 88.2 | 86.0 | 91.7 | 94.5 |
| 9 | 1,009 | 91.7 | 90.4 | 93.8 | 96.0 |
| all | 10,000 | 92.10 | 91.62 | 94.07 | 96.42 |

Observations: in V1 digit 1 is best (98.0 %, 1,112 of 1,135) and digit 5 worst (86.9 %, 775 of 892), then 8 (88.2 %) and 3 (88.7 %). In V4 the worst digit is 8 (94.5 %). From V1 to V4 the gains are largest for 5 (+9.2 points), 3 (+7.1), 8 (+6.3), 2 (+6.1); smallest for 0 and 1 (+0.7, +0.9; already above 97 %). V2 is better than V1 for digits 4 and 5, equal for 3 and 6, worse for 0, 1, 2, 7, 8, 9. Digit 5 is also the worst digit in the Arduino/LogNNet paper cited in the README.

## Confusion matrices (rows = true digit, columns = predicted digit; generated from the exported integer parameters deployed on the FPGA)
Total errors: V1 790, V2 838, V3 593, V4 358 (V4 removes 55 % of V1's errors).

#### Confusion matrix — V1 (784-10), 9210 / 10,000 correct

| true \ pred | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | total |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **0** | **956** | 0 | 3 | 2 | 0 | 9 | 4 | 4 | 1 | 1 | 980 |
| **1** | 0 | **1112** | 3 | 1 | 0 | 2 | 4 | 0 | 12 | 1 | 1135 |
| **2** | 8 | 7 | **930** | 15 | 11 | 2 | 11 | 9 | 36 | 3 | 1032 |
| **3** | 6 | 0 | 23 | **896** | 2 | 37 | 3 | 12 | 22 | 9 | 1010 |
| **4** | 2 | 2 | 7 | 1 | **907** | 0 | 11 | 4 | 9 | 39 | 982 |
| **5** | 11 | 3 | 3 | 29 | 12 | **775** | 11 | 8 | 33 | 7 | 892 |
| **6** | 10 | 3 | 9 | 1 | 7 | 16 | **907** | 2 | 3 | 0 | 958 |
| **7** | 1 | 9 | 26 | 4 | 5 | 1 | 0 | **943** | 2 | 37 | 1028 |
| **8** | 9 | 13 | 6 | 20 | 8 | 28 | 9 | 9 | **859** | 13 | 974 |
| **9** | 10 | 7 | 0 | 10 | 23 | 6 | 0 | 21 | 7 | **925** | 1009 |

#### Confusion matrix — V2 (784-8-10), 9162 / 10,000 correct

| true \ pred | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | total |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **0** | **942** | 0 | 6 | 1 | 2 | 10 | 10 | 4 | 3 | 2 | 980 |
| **1** | 0 | **1105** | 2 | 6 | 0 | 3 | 4 | 1 | 14 | 0 | 1135 |
| **2** | 13 | 6 | **911** | 27 | 12 | 3 | 16 | 7 | 33 | 4 | 1032 |
| **3** | 2 | 1 | 22 | **896** | 3 | 46 | 1 | 16 | 15 | 8 | 1010 |
| **4** | 2 | 2 | 3 | 0 | **923** | 0 | 11 | 5 | 8 | 28 | 982 |
| **5** | 10 | 2 | 1 | 47 | 6 | **787** | 13 | 3 | 19 | 4 | 892 |
| **6** | 7 | 3 | 6 | 0 | 11 | 20 | **907** | 1 | 2 | 1 | 958 |
| **7** | 4 | 12 | 21 | 7 | 7 | 2 | 0 | **941** | 2 | 32 | 1028 |
| **8** | 5 | 12 | 3 | 31 | 12 | 32 | 12 | 10 | **838** | 19 | 974 |
| **9** | 11 | 4 | 0 | 12 | 37 | 3 | 1 | 22 | 7 | **912** | 1009 |

#### Confusion matrix — V3 (784-16-10), 9407 / 10,000 correct

| true \ pred | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | total |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **0** | **961** | 0 | 2 | 1 | 1 | 6 | 4 | 5 | 0 | 0 | 980 |
| **1** | 0 | **1116** | 5 | 2 | 0 | 2 | 4 | 0 | 6 | 0 | 1135 |
| **2** | 11 | 6 | **949** | 18 | 11 | 1 | 10 | 11 | 13 | 2 | 1032 |
| **3** | 4 | 1 | 14 | **947** | 4 | 19 | 1 | 8 | 4 | 8 | 1010 |
| **4** | 3 | 1 | 2 | 2 | **915** | 1 | 10 | 4 | 4 | 40 | 982 |
| **5** | 11 | 4 | 3 | 30 | 4 | **808** | 10 | 4 | 12 | 6 | 892 |
| **6** | 9 | 3 | 2 | 2 | 7 | 14 | **916** | 3 | 2 | 0 | 958 |
| **7** | 2 | 8 | 20 | 10 | 4 | 1 | 0 | **956** | 2 | 25 | 1028 |
| **8** | 6 | 3 | 5 | 15 | 13 | 13 | 7 | 8 | **893** | 11 | 974 |
| **9** | 8 | 6 | 0 | 10 | 18 | 6 | 1 | 10 | 4 | **946** | 1009 |

#### Confusion matrix — V4 (784-32-10), 9642 / 10,000 correct

| true \ pred | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | total |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **0** | **963** | 0 | 2 | 1 | 0 | 4 | 4 | 3 | 1 | 2 | 980 |
| **1** | 0 | **1122** | 3 | 2 | 0 | 1 | 2 | 2 | 3 | 0 | 1135 |
| **2** | 8 | 3 | **993** | 4 | 4 | 2 | 5 | 6 | 7 | 0 | 1032 |
| **3** | 1 | 1 | 4 | **968** | 1 | 14 | 0 | 6 | 7 | 8 | 1010 |
| **4** | 2 | 0 | 9 | 0 | **933** | 3 | 6 | 4 | 2 | 23 | 982 |
| **5** | 2 | 2 | 0 | 14 | 2 | **857** | 7 | 0 | 6 | 2 | 892 |
| **6** | 4 | 3 | 2 | 0 | 5 | 14 | **926** | 1 | 3 | 0 | 958 |
| **7** | 0 | 6 | 10 | 3 | 2 | 0 | 0 | **991** | 2 | 14 | 1028 |
| **8** | 5 | 1 | 7 | 9 | 8 | 10 | 4 | 6 | **920** | 4 | 974 |
| **9** | 3 | 4 | 0 | 8 | 11 | 3 | 0 | 7 | 4 | **969** | 1009 |

Most frequent single confusions (true→predicted, count):
- V1 (784-10): 4→9 (39), 7→9 (37), 3→5 (37), 2→8 (36), 5→8 (33), 5→3 (29)
- V2 (784-8-10): 5→3 (47), 3→5 (46), 9→4 (37), 2→8 (33), 8→5 (32), 7→9 (32)
- V3 (784-16-10): 4→9 (40), 5→3 (30), 7→9 (25), 7→2 (20), 3→5 (19), 9→4 (18)
- V4 (784-32-10): 4→9 (23), 7→9 (14), 6→5 (14), 5→3 (14), 3→5 (14), 9→4 (11)

## Errors between confusable digit pairs (both directions summed)
| digit pair (both directions) | V1 | V2 | V3 | V4 |
|---|---|---|---|---|
| 3 and 5 | 66 | 93 | 49 | 28 |
| 4 and 9 | 62 | 65 | 58 | 34 |
| 5 and 8 | 61 | 51 | 25 | 16 |
| 7 and 9 | 58 | 54 | 35 | 21 |
| 2 and 8 | 42 | 36 | 18 | 14 |
| all errors | 790 | 838 | 593 | 358 |

Interpretation:
- **3 and 5:** with 8 hidden neurons the errors grow from 66 to 93 (5→3: 47, 3→5: 46), which explains why V2 is less accurate than V1; 16 and 32 neurons reduce them to 49 and 28.
- **4 and 9:** barely improves up to 16 neurons (62, 65, 58) and only the 32-neuron network brings it down to 34; it remains the largest pair error of V4 (34 of its 358 errors). So an application that must tell 4 from 9 reliably gains less from a wider hidden layer than total accuracy suggests.
- **5/8, 7/9, 2/8** improve steadily with H, which is where most of the 55 % error reduction comes from.
- In V1 the errors are not symmetric: 2 is read as 8 in 36 cases but 8 as 2 in only 6.

## Misclassified examples
The grids show the first 24 test images misclassified by each network, labelled true→predicted. The top-left image (a 5 with a closed loop read as 6) is misclassified by **all four** networks. Many other errors are unusual or ambiguous handwriting (for example a 7 without its bar read as 1), and heavy strokes merge into filled blobs after binarization (for example a thick 1 read as 8 and a blob-like 8 read as 0 in V4). Six of the 24 errors shown for V4 are 8s, consistent with 8 being V4's least accurate digit. Interpretation (hedged): part of the remaining error may come from the data and the binarization rather than from the network size.

## Figure files
`confusion_784_10.png`, `confusion_784_8_10.png`, `confusion_784_16_10.png`, `confusion_784_32_10.png` (confusion matrices as heatmaps with counts); `misclassified_784_10.png`, `..._8_10.png`, `..._16_10.png`, `..._32_10.png` (24 errors each). The figure files are in `figures/`.


## Findings
1. A hidden layer buys accuracy only if wide enough: H = 16 (+1.97 points) and H = 32 (+4.32 points) over the linear network; H = 8 is slightly worse (−0.48).
2. **Latency is set by the width of the first layer, not by model capacity** (each hidden neuron costs one 788-cycle pass; the single-layer network needs ten passes). So H = 8 is 18.5 % faster than the baseline at a small accuracy cost.
3. **Memory, not logic, is the binding resource.** Logic stays under 15 %, one multiplier suffices, but the largest network already uses 87 % of M9K blocks.
4. The unused image bits are pruned by synthesis; making the image ROM one bit per pixel in the source would make the saving deliberate and portable.
5. Quantization costs practically nothing here (≤ 0.12 points). For the single-layer network the argmax is invariant to the global scale, rounding effects were measured to be 0.00 points. Once ReLU, shift and clamp are present, equivalence with the float model can only be measured; this is why the bit-exact RTL-vs-integer-model check matters more as the design grows.
6. Extra capacity does not improve all confusions equally (3/5 and 4/9 behave differently from 5/8, 7/9, 2/8).
7. Energy per inference is lowest for V2 (0.97 µJ dynamic) and grows with latency; static and I/O power dominate total power.


## Limitations and threats to validity
- **Single seed:** each network was trained once with seed 0, so differences under about 0.3 points (including the result for H = 8 and the sign of the quantization loss) should not be over-interpreted. Ideally three seeds per variant with mean and range.
- **Fixed hyperparameters:** identical for all variants; larger networks might gain from different settings, so large-H accuracy may be slightly understated.
- **On-chip test images:** only 10 (board) or 200 (testbench subset) are stored; the 10,000-image accuracy comes from the Python integer model (exactly equal to the RTL, proven on 200 images for all variants and on all 10,000 for V1 and V3). The board test used only ten images.
- **Power and energy are estimates** from the Quartus analyzer at a worst-case corner, not board measurements.
- **No software baseline** (CPU, GPU) was measured.
- **Calibration** of the shift used training images only (no test leakage).
- **Not a novel method:** established techniques; the contribution is verified implementation and measured trade-offs on one very small device.
- **Predicted vs. actual resources:** the study's M9K model is only an estimate; the fitter numbers are ground truth.

