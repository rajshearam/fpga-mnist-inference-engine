# Results: 784-32-10

## From training

| Metric | Value |
|---|---|
| Float accuracy | 96.30 % |
| Integer accuracy (10,000 images) | 96.42 % |
| Quantization loss | -0.12 pp |
| ACT_SHIFT | 3 |
| Activations saturating | 0.00 % |
| Cycles per inference | 25,577 |
| Latency at 50 MHz | 511.54 us |

## From simulation (ModelSim)

| Metric | Value |
|---|---|
| RTL vs reference mismatches | 0 (200-image subset) |
| Accuracy over the 200 simulated images | 197 / 200 (98.5 %) |
| Full 10,000-image RTL simulation | not run for this variant; the integer-model accuracy applies because the RTL is bit-exact on the simulated images |

The 200-image subset is the first 200 test images, so its accuracy differs from the 10,000-image figure.

## From Quartus Prime 18.0 Lite (fitter and timing analyzer)

| Metric | Predicted | Actual |
|---|---|---|
| M9K blocks | 36/30 | 26/30 |
| Logic elements | - | 922 / 6,272 |
| Registers | - | 463 |
| Total memory bits | - | 208,544 / 276,480 |
| Embedded multiplier 9-bit elements | 1 | 1 / 30 |
| Fmax (slow 1200 mV, 85 C) | - | 68.11 MHz |
| Setup slack at 50 MHz | - | +5.318 ns |

The M9K prediction counted whole 8-bit ROMs, including 8 blocks for the image ROM. The fitter keeps only bit 0 of each image byte (the only bit the datapath reads), so the image ROM costs about one block and the actual count is lower than predicted.

## From the board

Programming file: `quartus/output_files/mnist_top2.sof`. The board result for this specific variant was not recorded in this folder. Project-level board test: ten test images, 9 of 10 correct (image 8: a 5 read as 6); see the top-level README.
