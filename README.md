# FPGA MNIST Inference Engine

A multiplier-free, int8 neural-network inference engine for handwritten-digit recognition, written in Verilog for a low-cost **Intel Cyclone IV EP4CE6E22C8N** FPGA (6,272 logic elements, 30 M9K blocks). The repository contains the RTL, the training and quantization flow, the verification setup, the Quartus reports and a measured accuracy-versus-resources study of four networks.

[![verify](https://github.com/rajshearam/fpga-mnist-inference-engine/actions/workflows/verify.yml/badge.svg)](https://github.com/rajshearam/fpga-mnist-inference-engine/actions/workflows/verify.yml)

![Block diagram](figures/block_diagram.png)

## Highlights

- **No processor, no instruction set.** A hard-wired finite-state machine sequences a shared datapath that computes the network one neuron at a time.
- **Multiplier-free first layer.** Input images are binarized, so each first-layer multiplication becomes a conditional addition. One shared 8×8 multiplier serves the second layer (none at all in the single-layer network).
- **Verified, not just simulated.** The RTL is checked against a Python integer reference model: zero mismatches. Because the equivalence is bit-exact, accuracy measured in Python on all 10,000 test images is the accuracy of the hardware.
- **Reproducible.** `python analysis/verify_integer_model.py` regenerates every accuracy figure and confusion matrix from the exact integer parameters (the ROM contents) that were deployed on the FPGA. A CI workflow runs it on every push.
- **Runs on a real board.** Programmed on an OMDAZZ Cyclone IV board; the predicted digit appears on a seven-segment display.

## Results at a glance

All numbers are for the 10,000 MNIST test images, 50 MHz clock, after place and route in Quartus Prime 18.0 (Lite).

| Network | Accuracy (integer = hardware) | Latency | Logic elements | M9K blocks | Multipliers | Fmax (slow 85 °C) |
|---|---|---|---|---|---|---|
| 784-10 | 92.10 % | 157.6 µs | 208 (3.3 %) | 9 / 30 | 0 | 121.45 MHz |
| 784-8-10 | 91.62 % | 128.5 µs | 357 (5.7 %) | 10 / 30 | 1 | 76.49 MHz |
| 784-16-10 | 94.07 % | 256.2 µs | 468 (7.5 %) | 18 / 30 | 1 | 67.63 MHz |
| 784-32-10 | 96.42 % | 511.5 µs | 922 (14.7 %) | 26 / 30 | 1 | 68.11 MHz |

Latency follows a closed-form cycle count, `C(H) = 788·H + 10·(H + 4) + 1` for a hidden layer of `H` neurons (7,881 cycles for the single-layer network), which matches RTL simulation exactly. Details: [`docs/RESULTS.md`](docs/RESULTS.md).

### What the study found

- A hidden layer helps only if it is wide enough: +1.97 points at 16 neurons and +4.32 points at 32 neurons over the single-layer network, while 8 neurons is 0.48 points *worse*.
- **Latency is set by the width of the first layer, not by model capacity.** The 8-neuron network is 18.5 % faster than the single-layer one, because it passes over the 784 pixels 8 times instead of 10.
- **Memory, not logic, is the limit.** Logic stays under 15 %, but the largest network already uses 87 % of the M9K blocks. Synthesis also prunes the unused bits of the image ROM (only bit 0 of each stored byte is read), which is why the fitter reports 26 blocks where a naive estimate predicts 36.
- The confusion matrices show that extra capacity does not fix all errors equally: 5/8, 7/9 and 2/8 confusions fall steadily with hidden size, the 3/5 confusion first gets worse with 8 hidden neurons (66 → 93 errors) and 4/9 only improves with 32 neurons (62, 65, 58, 34 errors).

<p align="center">
  <img src="figures/confusion_784_10.png" width="48%" alt="Confusion matrix 784-10">
  <img src="figures/confusion_784_32_10.png" width="48%" alt="Confusion matrix 784-32-10">
</p>

## How it works

1. **Software (host PC).** Binarize MNIST (pixel = 1 if value/255 ≥ 0.5), train in PyTorch (float32, Adam, 20 epochs), quantize to int8 weights with one global scale per layer, pick an activation shift from training data, and export the ROM contents as `.mem` files plus a golden reference output.
2. **Hardware (FPGA).** Weights, biases and test images live in on-chip synchronous ROMs. The FSM walks the 784 pixels one per clock cycle and adds a neuron's weight whenever the pixel is 1; for the hidden-layer networks it then applies ReLU, a right shift and a clamp to 0–255, runs a multiply-accumulate over the hidden activations with one multiplier, and keeps a running argmax. The result is shown on the seven-segment display.

The full description, including the 12-state FSM table, pipeline alignment, address generation and the cycle-count derivation, is in [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

## Reproduce

**1. Check the results (seconds, numpy only)**

```bash
pip install numpy
python analysis/verify_integer_model.py
```

This evaluates the exact integer pipeline of each variant on all 10,000 test images, checks the accuracy against `variants/*/params.json`, and writes `results/summary.csv`, `results/per_digit_accuracy.csv` and one confusion matrix per network.

**2. Retrain a variant (optional)**

```bash
pip install torch torchvision numpy
python build_variant.py 16      # 0, 8, 16 or 32 hidden neurons
```

This downloads the MNIST training set into `data/`, trains with the fixed settings in the script, and regenerates the variant folder. Training is not guaranteed to be bit-identical across PyTorch versions or hardware; the committed `.mem` files are the reference for the reported numbers. See [`docs/BUILD_GUIDE.md`](docs/BUILD_GUIDE.md).

**3. RTL simulation (ModelSim)**

```bash
cd variants/03_784-16-10/sim
vsim -c -do run.do
```

The self-checking testbench compares the RTL against `golden.mem` and must report `0 mismatches`.

**4. Synthesis and board**

Open `variants/<variant>/quartus/mnist.qpf` in Quartus Prime 18.0 (Lite). Pin assignments in the `.qsf` are for the OMDAZZ Cyclone IV board used here; change them for another board. The compiled bitstream (`.sof`) and the fitter, timing and assembler reports are in `variants/<variant>/quartus/output_files/`.

## Verification approach

1. The integer pipeline is evaluated in Python on all 10,000 test images.
2. A self-checking testbench compares the RTL with that model: zero mismatches on a 200-image subset for all four networks, and on all 10,000 images for the 784-10 and 784-16-10 networks (9,210 and 9,407 correct).
3. The design was run on the board with ten test images stored in the image ROM (9 of 10 correct).

Because step 2 shows the hardware computes exactly what the Python model computes, the 10,000-image accuracy in step 1 is the hardware's accuracy.

## Repository layout

```
common/rtl/          Verilog sources (infer_engine.v, infer_engine2.v, tops, rom_sync, debounce, seg7_decoder)
common/sim/          self-checking testbenches
build_variant.py     train, quantize, export one variant (0, 8, 16, 32)
compare.py           checks that all variants were built identically and tabulates them
mnist.sdc            50 MHz timing constraint
variants/            one folder per network: rtl copy, sim (.mem, run.do), quartus project + reports, params.json
analysis/            verify_integer_model.py (reproduces accuracy and confusion matrices)
results/             generated CSV results
figures/             block diagram, confusion matrices, misclassified examples
docs/                ARCHITECTURE.md, RESULTS.md, BUILD_GUIDE.md, STUDY_PROTOCOL.md
data/MNIST/raw/      the MNIST test set only (training set is downloaded on demand)
```

## Limitations

- Each network was trained once (seed 0), so accuracy differences below about 0.3 points are within run-to-run noise, including the result for 8 hidden neurons.
- Power and energy figures are Quartus estimates, not measurements on the board.
- Test images are stored in on-chip ROM, so the reported latency excludes image acquisition. Only ten images were shown on the board.
- No CPU or GPU baseline was measured.
- Binarized inputs, int8 quantization and multiplier-free linear layers are established techniques. The contribution is a verified implementation and a measured trade-off study on one very small device.

## Authors

Rajendra Raj Shearam and Chinmoy Roy, supervised by Associate Professor Tuton Chandra Mallick, Department of Electrical and Electronics Engineering, Premier University, Chittagong, Bangladesh. Developed as the B.Sc. thesis for EEE-400 (Project/Thesis).

Contact: [iamraj192021@gmail.com](mailto:iamraj192021@gmail.com) · [LinkedIn](https://www.linkedin.com/in/rajendra-raj-shearam-9b7379261/) · [GitHub](https://github.com/rajshearam)

## License and data

Code and documentation are released under the MIT License (see `LICENSE`). The MNIST database is by Yann LeCun, Corinna Cortes and Christopher J. C. Burges; the test set is included here for reproducibility under its own terms.

## Citation

See `CITATION.cff`. A note on related work: a published Arduino-based MNIST recognizer, LogNNet (Izotov et al., IOP Conf. Ser.: Mater. Sci. Eng. 1155, 012056, 2021), reaches 82.03 % in 7.11 s per image with 2 KB of RAM; see `docs/RESULTS.md` for the comparison and its caveats.
