# Results: 784-10

## From training

| Metric | Value |
|---|---|
| Float accuracy | 92.10 % |
| Integer accuracy (10,000 images) | 92.10 % |
| Quantization loss | +0.00 pp |
| ACT_SHIFT | 0 |
| Activations saturating | 0.00 % |
| Cycles per inference | 7,881 |
| Latency at 50 MHz | 157.62 us |

## From simulation (ModelSim)

| Metric | Value |
|---|---|
| RTL vs reference mismatches | 0 (200-image subset) |
| Accuracy over the 200 simulated images | 193 / 200 (96.5 %) |
| Full 10,000-image RTL simulation | 9,210 / 10,000 correct (92.10 %), 0 mismatches |

The 200-image subset is the first 200 test images, so its accuracy differs from the 10,000-image figure.

## From Quartus Prime 18.0 Lite (fitter and timing analyzer)

| Metric | Predicted | Actual |
|---|---|---|
| M9K blocks | 17/30 | 9/30 |
| Logic elements | - | 208 / 6,272 |
| Registers | - | 142 |
| Total memory bits | - | 70,560 / 276,480 |
| Embedded multiplier 9-bit elements | 0 | 0 / 30 |
| Fmax (slow 1200 mV, 85 C) | - | 121.45 MHz |
| Setup slack at 50 MHz | - | +11.766 ns |

The M9K prediction counted whole 8-bit ROMs, including 8 blocks for the image ROM. The fitter keeps only bit 0 of each image byte (the only bit the datapath reads), so the image ROM costs about one block and the actual count is lower than predicted.

## From the board

Programming file: `quartus/output_files/mnist_top.sof`. The board result for this specific variant was not recorded in this folder. Project-level board test: ten test images, 9 of 10 correct (image 8: a 5 read as 6); see the top-level README.
