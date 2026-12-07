#!/usr/bin/env python3
"""
verify_integer_model.py -- reproduce the accuracy and confusion matrices of all
four networks from the exact integer parameters that were deployed on the FPGA.

Needs only numpy. Reads:
  data/MNIST/raw/t10k-*        the 10,000 MNIST test images and labels
  variants/*/params.json       hidden size H and activation shift
  variants/*/sim/*.mem         int8 weights and int32 biases (the ROM contents)

It evaluates the same integer pipeline that the Verilog implements:

    acc1 = b1 + x . W1          x in {0,1}  (conditional additions in hardware)
    a8   = min(max(acc1,0) >> ACT_SHIFT, 255)
    acc2 = b2 + a8 . W2
    digit = argmax(acc2)        ties go to the lowest class index

and checks the result against the accuracy recorded in each params.json.
Exit code 0 = everything reproduced, 1 = a mismatch.

Outputs (written to results/): summary.csv, per_digit_accuracy.csv,
confusion_<variant>.csv
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "MNIST" / "raw"
OUT = ROOT / "results"
THRESHOLD = 0.5


def read_mem(path, bits):
    """Read a $readmemh file; interpret values as signed two's complement."""
    vals = []
    for tok in path.read_text().split():
        v = int(tok, 16)
        if v >= 1 << (bits - 1):
            v -= 1 << bits
        vals.append(v)
    return np.array(vals, dtype=np.int64)


def load_mnist_test():
    img = np.frombuffer((RAW / "t10k-images-idx3-ubyte").read_bytes(), np.uint8, offset=16)
    lab = np.frombuffer((RAW / "t10k-labels-idx1-ubyte").read_bytes(), np.uint8, offset=8)
    x = ((img.reshape(-1, 784) / 255.0) >= THRESHOLD).astype(np.int64)
    return x, lab.astype(np.int64)


def predict(variant_dir, params, x):
    sim = variant_dir / "sim"
    h = params["H"]
    if h == 0:
        w = read_mem(sim / "weights.mem", 8).reshape(10, 784)
        b = read_mem(sim / "bias.mem", 32)
        return (x @ w.T + b).argmax(1)
    w1 = read_mem(sim / "w1.mem", 8).reshape(h, 784)
    b1 = read_mem(sim / "b1.mem", 32)
    w2 = read_mem(sim / "w2.mem", 8).reshape(10, h)
    b2 = read_mem(sim / "b2.mem", 32)
    a = np.maximum(x @ w1.T + b1, 0)
    a8 = np.minimum(a >> params["ACT_SHIFT"], 255)
    return (a8 @ w2.T + b2).argmax(1)


def main():
    x, y = load_mnist_test()
    OUT.mkdir(exist_ok=True)
    ok = True
    summary, per_digit = [], []
    print(f"{'variant':<14}{'correct':>9}{'accuracy':>11}{'recorded':>10}  status")
    for vdir in sorted((ROOT / "variants").iterdir()):
        pj = vdir / "params.json"
        if not pj.exists():
            continue
        params = json.loads(pj.read_text())
        pred = predict(vdir, params, x)
        cm = np.zeros((10, 10), dtype=int)
        np.add.at(cm, (y, pred), 1)
        correct = int(cm.trace())
        recorded = round(params["acc_int"] * 10000)
        status = "OK" if correct == recorded else "MISMATCH"
        ok &= status == "OK"
        name = params["variant"]
        print(f"{name:<14}{correct:>9}{100*correct/10000:>10.2f}%{recorded:>10}  {status}")
        summary.append([name, params["H"], correct, f"{100*correct/10000:.2f}", 10000 - correct])
        per_digit.append([name] + [f"{100*cm[d, d]/cm[d].sum():.1f}" for d in range(10)])
        with open(OUT / f"confusion_{name}.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["true\\pred"] + list(range(10)))
            for d in range(10):
                w.writerow([d] + cm[d].tolist())
    with open(OUT / "summary.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["variant", "hidden_H", "correct_of_10000", "accuracy_percent", "errors"])
        w.writerows(summary)
    with open(OUT / "per_digit_accuracy.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["variant"] + [f"digit_{d}" for d in range(10)])
        w.writerows(per_digit)
    print("\nAll variants reproduced." if ok else "\nMISMATCH: results differ from params.json.")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
