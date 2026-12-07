#!/usr/bin/env python3
"""
build_variant.py -- build ONE variant of the study, end to end, into its own
self-contained folder.

    py build_variant.py 0      ->  variants/01_784-10/
    py build_variant.py 8      ->  variants/02_784-8-10/
    py build_variant.py 16     ->  variants/03_784-16-10/
    py build_variant.py 32     ->  variants/04_784-32-10/

Each folder is complete and independent: its own RTL copy, its own testbench
pre-configured with the right parameters, its own memory files, and its own
empty quartus/ directory ready for a Quartus project. Finish one variant
completely, then start the next.

WHY THE HYPERPARAMETERS LIVE HERE AND NOT PER FOLDER
    A comparison is only valid if every variant is trained identically. The
    config block below is the single source of truth; each variant records
    what it used in params.json, and compare.py checks they all agree. If you
    edit the config between variants, compare.py will tell you.

WHY THE RTL IS COPIED FROM common/ AND HASHED
    Same reason. common/rtl is the single source of truth. Each variant stores
    the SHA-256 of every RTL file it copied, so compare.py can prove the
    variants ran on identical hardware descriptions apart from parameters.
    Do not hand-edit RTL inside a variant folder -- edit common/rtl and
    rebuild, or the comparison silently stops being controlled.

Prerequisites:
    pip install torch torchvision numpy
    common/rtl/ and common/sim/ present
"""

import os
import sys
import json
import shutil
import hashlib
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

# ============ SHARED CONFIG -- identical for every variant ============
EPOCHS          = 20
BATCH_SIZE      = 128
LR              = 1e-3
THRESHOLD       = 0.5       # pixel binarisation threshold
SEED            = 0
BOARD_IMAGES    = 10        # images baked into ROM for the FPGA build
SIM_IMAGES      = 200       # images used for the RTL equivalence check
CALIB_IMAGES    = 2000      # training images used to pick ACT_SHIFT
SAT_PERCENTILE  = 99.9
# ======================================================================

IMG_SIZE, NUM_CLASSES = 784, 10
M9K_BLOCKS = 30                       # EP4CE6E22C8N
COMMON = "common"
VARIANTS_DIR = "variants"

ORDER = {0: "01", 8: "02", 16: "03", 32: "04"}   # folder prefixes


# ---------------------------------------------------------------- model
class Net(nn.Module):
    def __init__(self, hidden):
        super().__init__()
        self.hidden = hidden
        if hidden > 0:
            self.fc1 = nn.Linear(IMG_SIZE, hidden)
            self.fc2 = nn.Linear(hidden, NUM_CLASSES)
        else:
            self.fc = nn.Linear(IMG_SIZE, NUM_CLASSES)

    def forward(self, x):
        if self.hidden > 0:
            return self.fc2(F.relu(self.fc1(x)))
        return self.fc(x)


# ---------------------------------------------------------- quantisation
def quantise(Wf, Bf):
    """int8 weights, ONE global scale. Returns (Wq, Bq, scale)."""
    s = max(float(np.abs(Wf).max()), 1e-12) / 127.0
    Wq = np.clip(np.round(Wf / s), -127, 127).astype(np.int64)
    Bq = np.round(Bf / s).astype(np.int64)
    return Wq, Bq, s


def int_forward_two(X, W1q, b1q, W2q, b2q, shift):
    """EXACT integer pipeline -- infer_engine2.v reproduces this bit for bit."""
    a  = np.maximum(X @ W1q.T + b1q[None, :], 0)      # accumulate + ReLU
    a8 = np.minimum(a >> shift, 255)                   # requantise to uint8
    return a8 @ W2q.T + b2q[None, :]


def pick_shift(Xc, W1q, b1q):
    a = np.maximum(Xc @ W1q.T + b1q[None, :], 0)
    p = np.percentile(a, SAT_PERCENTILE)
    sh = max(0, int(np.ceil(np.log2(max(p, 1.0) / 255.0))))
    return sh, float((a >> sh > 255).mean() * 100.0)


# ------------------------------------------------------------ resources
def m9k8(n):  return int(np.ceil(n / 1024)) if n else 0
def m9k32(n): return int(np.ceil(n / 256)) if n else 0


def resources(H):
    if H == 0:
        r = {"weights": m9k8(IMG_SIZE * NUM_CLASSES), "biases": m9k32(NUM_CLASSES)}
    else:
        r = {"W1": m9k8(IMG_SIZE * H), "b1": m9k32(H),
             "W2": m9k8(NUM_CLASSES * H), "b2": m9k32(NUM_CLASSES)}
    r["images"] = m9k8(IMG_SIZE * BOARD_IMAGES)
    r["TOTAL"] = sum(r.values())
    r["fits"] = r["TOTAL"] <= M9K_BLOCKS
    r["mults"] = 0 if H == 0 else 1
    return r


def cycles(H):
    if H == 0:
        return NUM_CLASSES * (IMG_SIZE + 4) + 1
    return H * (IMG_SIZE + 4) + NUM_CLASSES * (H + 4) + 1


# ----------------------------------------------------------------- io
def wr8(p, a):
    open(p, "w").write("".join(f"{int(v) & 0xFF:02x}\n" for v in np.asarray(a).ravel()))


def wr32(p, a):
    open(p, "w").write("".join(f"{int(v) & 0xFFFFFFFF:08x}\n" for v in np.asarray(a).ravel()))


def wrnib(p, a):
    open(p, "w").write("".join(f"{int(v):x}\n" for v in np.asarray(a).ravel()))


def sha(path):
    h = hashlib.sha256()
    h.update(open(path, "rb").read())
    return h.hexdigest()[:16]


# =====================================================================
def main():
    if len(sys.argv) != 2 or sys.argv[1] not in ("0", "8", "16", "32"):
        print(__doc__)
        print("ERROR: give a hidden size: 0, 8, 16 or 32")
        sys.exit(1)
    H = int(sys.argv[1])

    if not os.path.isdir(os.path.join(COMMON, "rtl")):
        print(f"ERROR: {COMMON}/rtl not found. Run from the project root.")
        sys.exit(1)

    name = "784-10" if H == 0 else f"784-{H}-10"
    vdir = os.path.join(VARIANTS_DIR, f"{ORDER[H]}_{name}")
    for sub in ("rtl", "sim", "quartus"):
        os.makedirs(os.path.join(vdir, sub), exist_ok=True)

    print("=" * 64)
    print(f"  BUILDING VARIANT  {name}   (H = {H})")
    print(f"  output folder     {vdir}")
    print("=" * 64)

    torch.manual_seed(SEED)
    np.random.seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ---------------- data ----------------
    tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Lambda(lambda x: (x > THRESHOLD).float()),
        transforms.Lambda(lambda x: x.view(-1)),
    ])
    train_ds = datasets.MNIST("data", train=True, download=True, transform=tf)
    test_ds = datasets.MNIST("data", train=False, download=True, transform=tf)
    train_dl = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    test_dl = DataLoader(test_ds, batch_size=512, shuffle=False)

    Xtest = ((test_ds.data.float() / 255.0) > THRESHOLD).to(torch.int64)
    Xtest = Xtest.view(-1, IMG_SIZE).numpy().astype(np.int64)
    ytest = test_ds.targets.numpy()
    Xcal = ((train_ds.data[:CALIB_IMAGES].float() / 255.0) > THRESHOLD).to(torch.int64)
    Xcal = Xcal.view(-1, IMG_SIZE).numpy().astype(np.int64)

    # ---------------- train ----------------
    model = Net(H).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=LR)

    def facc():
        model.eval()
        c = t = 0
        with torch.no_grad():
            for xb, yb in test_dl:
                xb, yb = xb.to(device), yb.to(device)
                c += (model(xb).argmax(1) == yb).sum().item()
                t += yb.numel()
        return c / t

    print(f"\ntraining {EPOCHS} epochs on {device} ...")
    for ep in range(1, EPOCHS + 1):
        model.train()
        for xb, yb in train_dl:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            F.cross_entropy(model(xb), yb).backward()
            opt.step()
        if ep % 5 == 0 or ep == EPOCHS:
            print(f"   epoch {ep:2d}   float acc = {facc()*100:.2f}%")
    acc_f = facc()

    # ---------------- quantise + export ----------------
    q = os.path.join(vdir, "quartus")
    s = os.path.join(vdir, "sim")

    if H == 0:
        Wq, Bq, _ = quantise(model.fc.weight.detach().cpu().numpy(),
                             model.fc.bias.detach().cpu().numpy())
        logits = Xtest @ Wq.T + Bq[None, :]
        shift, sat = 0, 0.0
        a1b = IMG_SIZE * 127 + int(np.abs(Bq).max())
        a2b = a1b
        for d in (q, s):
            wr8(os.path.join(d, "weights.mem"), Wq)
            wr32(os.path.join(d, "bias.mem"), Bq)
        rtl_files = ["rom_sync.v", "infer_engine.v", "seg7_decoder.v",
                     "debounce.v", "mnist_top.v"]
        tb = "tb_mnist.v"
        top = "mnist_top"
    else:
        W1q, b1q, s1 = quantise(model.fc1.weight.detach().cpu().numpy(),
                                model.fc1.bias.detach().cpu().numpy())
        shift, sat = pick_shift(Xcal, W1q, b1q)
        W2q, _, s2 = quantise(model.fc2.weight.detach().cpu().numpy(),
                              model.fc2.bias.detach().cpu().numpy())
        b2f = model.fc2.bias.detach().cpu().numpy()
        b2q = np.round(b2f / (s1 * s2 * (2 ** shift))).astype(np.int64)
        logits = int_forward_two(Xtest, W1q, b1q, W2q, b2q, shift)
        a1b = IMG_SIZE * 127 + int(np.abs(b1q).max())
        a2b = H * 255 * 127 + int(np.abs(b2q).max())
        for d in (q, s):
            wr8(os.path.join(d, "w1.mem"), W1q)
            wr32(os.path.join(d, "b1.mem"), b1q)
            wr8(os.path.join(d, "w2.mem"), W2q)
            wr32(os.path.join(d, "b2.mem"), b2q)
        rtl_files = ["rom_sync.v", "infer_engine2.v", "seg7_decoder.v",
                     "debounce.v", "mnist_top2.v"]
        tb = "tb_mnist2.v"
        top = "mnist_top2"

    pred = logits.argmax(1)
    acc_i = float((pred == ytest).mean())

    # simulation set (200) and board set (10)
    wr8(os.path.join(s, "images.mem"), Xtest[:SIM_IMAGES])
    wrnib(os.path.join(s, "labels.mem"), ytest[:SIM_IMAGES])
    wrnib(os.path.join(s, "golden.mem"), pred[:SIM_IMAGES])
    wr8(os.path.join(q, "images.mem"), Xtest[:BOARD_IMAGES])
    wrnib(os.path.join(q, "labels.mem"), ytest[:BOARD_IMAGES])
    wrnib(os.path.join(q, "golden.mem"), pred[:BOARD_IMAGES])

    a1w = max(int(a1b).bit_length() + 1, 20)
    a2w = max(int(a2b).bit_length() + 1, 20)
    res = resources(H)
    cyc = cycles(H)

    # ---------------- copy RTL + testbench, record hashes ----------------
    hashes = {}
    for f in rtl_files:
        src = os.path.join(COMMON, "rtl", f)
        dst = os.path.join(vdir, "rtl", f)
        shutil.copy2(src, dst)
        hashes[f] = sha(src)
    shutil.copy2(os.path.join(COMMON, "sim", tb), os.path.join(s, tb))
    hashes[tb] = sha(os.path.join(COMMON, "sim", tb))
    shutil.copy2("mnist.sdc", os.path.join(q, "mnist.sdc"))

    # ---------------- pre-filled ModelSim script ----------------
    with open(os.path.join(s, "run.do"), "w") as f:
        f.write(f"# ModelSim script for variant {name}. Run:  vsim -c -do run.do\n")
        f.write("if {[file exists work]} { vdel -all }\nvlib work\n")
        f.write("vlog -work work ../rtl/rom_sync.v\n")
        if H == 0:
            f.write("vlog -work work ../rtl/infer_engine.v\n")
            f.write(f"vlog -work work {tb}\n")
            f.write(f"vsim -c work.tb_mnist -gNUM_IMAGES={SIM_IMAGES} "
                    f"-gACC_WIDTH={a1w} -do \"run -all; quit -f\"\n")
        else:
            f.write("vlog -work work ../rtl/infer_engine2.v\n")
            f.write(f"vlog -work work {tb}\n")
            f.write(f"vsim -c work.tb_mnist2 -gNUM_IMAGES={SIM_IMAGES} "
                    f"-gHIDDEN={H} -gACT_SHIFT={shift} "
                    f"-gACC1_WIDTH={a1w} -gACC2_WIDTH={a2w} "
                    f"-do \"run -all; quit -f\"\n")

    # ---------------- params.json ----------------
    params = {
        "variant": name, "H": H, "top_entity": top,
        "ACT_SHIFT": shift, "ACC1_WIDTH": a1w, "ACC2_WIDTH": a2w,
        "acc_float": acc_f, "acc_int": acc_i, "quant_loss": acc_f - acc_i,
        "saturating_pct": sat, "cycles": cyc, "latency_us": cyc / 50.0,
        "m9k_predicted": res["TOTAL"], "m9k_fits": res["fits"],
        "multipliers": res["mults"], "m9k_breakdown":
            {k: v for k, v in res.items() if k not in ("TOTAL", "fits", "mults")},
        "board_images": BOARD_IMAGES, "sim_images": SIM_IMAGES,
        "hyperparams": {"epochs": EPOCHS, "batch_size": BATCH_SIZE, "lr": LR,
                        "threshold": THRESHOLD, "seed": SEED},
        "rtl_sha256": hashes,
    }
    json.dump(params, open(os.path.join(vdir, "params.json"), "w"), indent=2)

    # ---------------- per-variant README ----------------
    pset = (f"    parameter ACC_WIDTH       = {a1w};\n"
            f"    parameter NUM_TEST_IMAGES = {BOARD_IMAGES};\n") if H == 0 else (
           f"    parameter HIDDEN          = {H};\n"
           f"    parameter ACT_SHIFT       = {shift};\n"
           f"    parameter ACC1_WIDTH      = {a1w};\n"
           f"    parameter ACC2_WIDTH      = {a2w};\n"
           f"    parameter NUM_TEST_IMAGES = {BOARD_IMAGES};\n")

    fit_note = ("" if res["fits"] else
                f"\n> **This variant does not fit.** Predicted "
                f"{res['TOTAL']}/{M9K_BLOCKS} M9K blocks. Skip steps 2 and 3 and "
                f"report it as a negative result -- the accuracy number above is "
                f"still valid, since it comes from the integer model.\n")

    with open(os.path.join(vdir, "README.md"), "w") as f:
        f.write(f"""# Variant {name}

Self-contained. Everything for this variant is in this folder.

| | |
|---|---|
| Hidden units | {H if H else "none (single layer)"} |
| Float accuracy | {acc_f*100:.2f}% |
| **Integer accuracy (10,000 images)** | **{acc_i*100:.2f}%** |
| Quantisation loss | {(acc_f-acc_i)*100:+.2f} pp |
| Cycles per inference | {cyc:,} |
| Latency @ 50 MHz | {cyc/50.0:.1f} us |
| Predicted M9K | {res['TOTAL']}/{M9K_BLOCKS} {"" if res['fits'] else "-- DOES NOT FIT"} |
| Multipliers | {res['mults']} |
| Top-level entity | `{top}` |
{fit_note}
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
over {SIM_IMAGES} images -- the real figure is **{acc_i*100:.2f}%**, measured on all
10,000 in Python using the same integer pipeline.

## 2. Compile in Quartus

Create the project **inside `quartus/`** -- the memory files are already there.

1. New Project Wizard, folder `quartus/`, name `mnist`
2. Top-level entity: **`{top}`**
3. Add from `../rtl/`: {", ".join("`"+x+"`" for x in rtl_files)}
4. Add `mnist.sdc`
5. Device: Cyclone IV E, **EP4CE6E22C8N**
6. Set these parameters at the top of `../rtl/{top}.v`:

```verilog
{pset}```

7. Pin Planner: assign `CLK50`, `KEY_RST`, `KEY_NEXT`, `SEG[6:0]`, `DIG[3:0]`,
   `LED_BUSY` from your board schematic.
   Device and Pin Options -> Unused Pins -> **As input tri-stated**.
8. Ctrl+L to compile.

Record into RESULTS.md: logic elements, M9K blocks, multipliers, Fmax.

## 3. Program the board

Tools -> Programmer -> `quartus/output_files/mnist.sof` -> Start.

Boots showing image 0; `KEY_NEXT` advances. Check against `quartus/labels.mem`.

## Files

```
rtl/       the {len(rtl_files)} Verilog files this variant uses
sim/       testbench, run.do, and {SIM_IMAGES}-image memory files
quartus/   {BOARD_IMAGES}-image memory files, weights, mnist.sdc -- build the project here
params.json  every number above, machine readable
```

Do not hand-edit the RTL here. Edit `common/rtl/` and re-run
`py build_variant.py {H}`, or the comparison stops being controlled.
""")

    # ---------------- RESULTS.md template ----------------
    with open(os.path.join(vdir, "RESULTS.md"), "w") as f:
        f.write(f"""# Results — {name}

## From training (already filled in)

| Metric | Value |
|---|---|
| Float accuracy | {acc_f*100:.2f}% |
| Integer accuracy (10,000 images) | {acc_i*100:.2f}% |
| Quantisation loss | {(acc_f-acc_i)*100:+.2f} pp |
| ACT_SHIFT | {shift} |
| Activations saturating | {sat:.2f}% |
| Cycles per inference | {cyc:,} |
| Latency @ 50 MHz | {cyc/50.0:.1f} us |
| Throughput | {50e6/cyc:,.0f} classifications/s |

## From simulation (fill in)

| Metric | Value |
|---|---|
| RTL vs reference mismatches | |
| Accuracy over {SIM_IMAGES} sim images | |

## From Quartus (fill in)

| Metric | Predicted | Actual |
|---|---|---|
| M9K blocks | {res['TOTAL']}/{M9K_BLOCKS} | |
| Logic elements | — | |
| Embedded multipliers | {res['mults']} | |
| Fmax | — | |

## From the board (fill in)

| Check | Result |
|---|---|
| Matches simulation | |
| Notes | |
""")

    # ---------------- summary ----------------
    print(f"\n  float accuracy    : {acc_f*100:.2f}%")
    print(f"  INTEGER accuracy  : {acc_i*100:.2f}%   <- the FPGA computes this")
    print(f"  quantisation loss : {(acc_f-acc_i)*100:+.2f} pp")
    if H:
        print(f"  ACT_SHIFT         : {shift}  ({sat:.2f}% saturating)")
    print(f"  widths            : ACC1={a1w}b ACC2={a2w}b")
    print(f"  latency           : {cyc:,} cycles = {cyc/50.0:.1f} us")
    print(f"  predicted M9K     : {res['TOTAL']}/{M9K_BLOCKS} "
          f"{'FITS' if res['fits'] else '** DOES NOT FIT **'}")
    print(f"\n  -> next: open {vdir}/README.md and follow it")
    print("=" * 64)


if __name__ == "__main__":
    main()
