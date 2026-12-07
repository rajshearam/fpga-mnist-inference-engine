> **Note.** This is the plan written *before* training. Where the final results differ from the expectations stated here (for example "Finding A" and "Finding B" in section 5), `RESULTS.md` has the measured outcome: the 784-8-10 network turned out to be faster but about 0.5 points less accurate than the baseline, and the 784-32-10 network fits on the device (26/30 M9K blocks) because synthesis prunes the unused image bits.

# Accuracy vs. Hardware Resources for Quantised MNIST Inference on a Cyclone IV

A study protocol. This document defines the question, the method, the tables to
fill, and the limits of what the results can claim.

---

## 1. Research question

> On a resource-constrained FPGA (Intel Cyclone IV EP4CE6E22C8N, 6,272 LEs,
> 30 M9K blocks, 15 multipliers), how does classification accuracy trade off
> against memory, latency, and arithmetic resources as network capacity
> increases — and where are the feasible operating points?

Sub-questions worth answering explicitly:

1. How much accuracy does a hidden layer buy over a linear classifier?
2. What does integer quantisation cost in accuracy, per architecture?
3. Which configurations actually fit, and what is the binding constraint?
4. Does more capacity necessarily mean more latency?

This is an **empirical systems study**, not a novel-method paper. Say so. The
contribution is a measured, reproducible characterisation of a design space on
real hardware, with a verified-correct implementation at each point.

---

## 2. Variables

**Independent:** hidden layer size `H` ∈ {0, 8, 16, 32}, where `H = 0` is the
single-layer baseline (no hidden layer, no nonlinearity).

**Dependent:** float accuracy, integer accuracy, quantisation loss, cycles per
inference, M9K blocks, logic elements, embedded multipliers, Fmax.

**Controlled — hold these fixed across all variants, and state that you did:**

| Held constant | Value |
|---|---|
| Input encoding | binarised, threshold 0.5 |
| Weight precision | signed int8, single global scale per layer |
| Training epochs | 20 |
| Optimiser / LR | Adam, 1e-3 |
| Batch size | 128 |
| Random seed | 0 |
| Test set | all 10,000 MNIST test images |
| Clock | 50 MHz |

Only `H` varies. That is what makes the comparison valid.

---

## 3. Method

### 3.1 The measurement shortcut that makes this tractable

Simulating 10,000 images per variant in ModelSim would take hours. It is also
unnecessary, and the reason why is the methodological core of this study:

1. Accuracy is measured **in Python**, over all 10,000 test images, using the
   *exact integer pipeline* the hardware implements — not the float model.
2. RTL simulation then proves the hardware reproduces that integer model
   **bit-exactly** on a 200-image subset (zero mismatches).
3. Because the equivalence is exact rather than approximate, the Python
   10,000-image accuracy **is** the hardware's accuracy.

State this argument explicitly in the thesis. It is the difference between
"I measured accuracy on 200 images" and "I measured accuracy on 10,000 images
and proved the hardware computes it."

### 3.2 Procedure per variant

1. Train 784→H→10 on binarised MNIST (identical hyperparameters).
2. Quantise: int8 weights, one global scale per layer.
3. For H > 0, choose `ACT_SHIFT` so the 99.9th-percentile activation maps near
   255 (calibrated on 2,000 *training* images — never the test set).
4. Measure float and integer accuracy on all 10,000 test images.
5. Export `.mem` files and Verilog parameters.
6. Run RTL simulation → confirm **0 mismatches**.
7. Compile in Quartus → record M9K, LEs, multipliers, Fmax.
8. For at least one variant, program the board and confirm it matches simulation.

Steps 1–6 are automated: `train_mnist_study.py` then `run_study.ps1`.

### 3.3 The integer pipeline (what the hardware computes)

```
acc1[h] = b1[h] + Σⱼ x[j]·W1[h][j]        x ∈ {0,1} → conditional adds only
a[h]    = max(acc1[h], 0)                  ReLU — exact in integer arithmetic
a8[h]   = min(a[h] >> ACT_SHIFT, 255)      requantise to uint8 — LOSSY
acc2[c] = b2[c] + Σₕ a8[h]·W2[c][h]        10·H multiplies, one shared unit
digit   = argmax_c acc2[c]
```

---

## 4. Results tables

### Table 1 — Accuracy (fill from `study/results.csv`)

| Variant | Params | Float acc. | Integer acc. | Quant. loss |
|---|---|---|---|---|
| 784-10 | 7,850 | | | |
| 784-8-10 | 6,362 | | | |
| 784-16-10 | 12,714 | | | |
| 784-32-10 | 25,418 | | | |

Expected: ~92% linear, rising to ~95–96% at H=32. Quantisation loss should be
≈0 for the linear model (provably order-preserving) and small but **nonzero**
for hidden-layer models (ReLU + shift are lossy).

### Table 2 — Resources (fill from the Quartus Fitter report)

| Variant | M9K pred. | M9K actual | LEs | Mults | Fmax | Fits? |
|---|---|---|---|---|---|---|
| 784-10 | 17/30 | | | 0 | | yes |
| 784-8-10 | 18/30 | | | 1 | | yes |
| 784-16-10 | 24/30 | | | 1 | | yes |
| 784-32-10 | **36/30** | | | 1 | | **no** |

Predicted values come from the M9K model in `train_mnist_study.py`. Reporting
predicted *and* actual side by side, and explaining any gap, is stronger than
reporting either alone.

### Table 3 — Latency (already determined, verified in simulation)

| Variant | Cycles | Latency @50 MHz | Throughput |
|---|---|---|---|
| 784-10 | 7,881 | 157.6 µs | 6,344 /s |
| 784-8-10 | 6,425 | 128.5 µs | 7,782 /s |
| 784-16-10 | 12,809 | 256.2 µs | 3,903 /s |
| 784-32-10 | 25,577 | 511.5 µs | 1,955 /s |

Cycles = `H·788 + 10·(H+4) + 1` for H > 0; `10·788 + 1` for the linear model.

---

## 5. Two findings visible before training

**Finding A — 784-8-10 is both more accurate and faster than the baseline.**
The linear model makes 10 passes over the 784-pixel image (one per class); the
H=8 model makes only 8 (one per hidden unit), and its second layer is nearly
free at 80 MACs. So a *more capable* network runs in *fewer* cycles — 6,425 vs
7,881. This is counter-intuitive and worth highlighting: in this architecture,
latency scales with the first-layer width, not with model capacity.

**Finding B — H=32 does not fit, and the network is not why.**
At 36/30 M9K it overflows. But the first-layer weights are only 25 blocks — the
demo image ROM costs 8 more, because images are stored one pixel per *byte*
while carrying one *bit* of information. Packing to 1 bit/pixel reduces the
image ROM from 8 blocks to 1 and brings the total to 29/30. **The binding
constraint is a storage-format inefficiency, not model size.** That is a real
engineering finding and exactly the kind of thing a study should surface.

You can report H=32 either way, but be explicit about which:
- **as tested** (byte-per-pixel): does not fit — an honest negative result;
- **with packed images**: fits at 29/30 — requires implementing the packed ROM.

---

## 6. Threats to validity — state these, don't hide them

**Single seed.** Every variant is trained once with seed 0. Differences under
~0.3 pp are within run-to-run noise and should not be over-interpreted. Ideally
train 3 seeds per variant and report mean ± range; if time forbids, say so.

**Calibration set.** `ACT_SHIFT` is chosen from training images, never test
images. This avoids test-set leakage and should be stated.

**Predicted vs actual resources.** The M9K model rounds each memory up to whole
blocks and ignores the fitter's freedom to pack or rebalance. Treat predictions
as estimates; report Fitter numbers as ground truth.

**Fixed hyperparameters.** Larger networks might benefit from different
learning rates or more epochs. Holding these constant isolates the effect of
`H` but may slightly understate large-H accuracy. A fair caveat.

**Not a novel architecture.** Binarised inputs, int8 quantisation, and
multiplier-free linear layers are all established techniques. The contribution
is their measured characterisation on this specific constrained device with a
verified-correct implementation — not the techniques themselves.

---

## 7. What a good conclusion looks like

Avoid "bigger is better." The interesting conclusions are the non-monotonic and
constraint-driven ones:

- Where the accuracy-per-block curve bends (likely diminishing returns after
  H=16), and what that implies for choosing a design point.
- That latency is governed by first-layer width, so H=8 dominates the linear
  baseline on *both* axes — a strictly better operating point.
- That the practical ceiling on this device is set by memory format and layer-1
  width, and that a 1-bit image ROM moves that ceiling.
- That exact quantisation-order preservation holds for the single-layer design
  and is *lost* once a ReLU and requantisation stage are introduced — so
  verification must shift from proof to measurement.

That last point is a genuinely nice observation and worth a paragraph of its
own: the linear model's correctness can be *argued*, the deeper models' must be
*measured*. It motivates why the golden-reference equivalence check matters
more, not less, as the design grows.

---

## 8. Reproducibility checklist

- [ ] `train_mnist_study.py` run to completion; `study/results.csv` exists
- [ ] Every variant reports **0 RTL mismatches**
- [ ] Quartus compiled for each fitting variant; Fitter numbers recorded
- [ ] At least one variant programmed to the board and matching simulation
- [ ] Seed, epochs, and hyperparameters stated in the thesis
- [ ] Predicted vs actual resource gaps explained
- [ ] Limitations section written from §6
