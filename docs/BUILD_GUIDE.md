# Build Guide — one variant at a time

Build each network completely, in its own folder, then compare them at the end.

---

## The layout

```
C:\mnist_fpga\
├── build_variant.py     builds ONE variant into its own folder
├── compare.py           collects all variants, checks validity, makes the tables
├── mnist.sdc
├── BUILD_GUIDE.md       this file
├── STUDY_PROTOCOL.md    the thesis-facing methodology document
├── README.md            how the design works (theory, for your write-up)
│
├── common\              SINGLE SOURCE OF TRUTH — do not edit copies elsewhere
│   ├── rtl\             all 7 Verilog files
│   └── sim\             both testbenches
│
└── variants\            created for you, one folder per network
    ├── 01_784-10\
    ├── 02_784-8-10\
    ├── 03_784-16-10\
    └── 04_784-32-10\
```

Create `C:\mnist_fpga\`, put the files above in it (including the `common\`
folder), and you're ready. `variants\`, `data\` and `venv\` appear on their own.

**One rule:** `common\rtl\` is the only place you edit Verilog. Each variant
folder gets a *copy*, and `compare.py` checks the copies still match. Editing a
copy directly is how a study quietly stops being valid.

---

## One-time setup

```powershell
cd C:\mnist_fpga
py -m venv venv
.\venv\Scripts\Activate.ps1
pip install torch torchvision numpy
```

If PowerShell blocks activation:
`Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`

---

## The loop — repeat for each variant

Do these four steps completely for one variant before starting the next.

### 1. Build it

```powershell
py build_variant.py 0      # the 784-10 baseline
```

Takes 10–15 minutes. It trains, quantises, measures accuracy on all 10,000 test
images, and creates `variants\01_784-10\` containing everything that variant
needs — its own RTL copy, its own testbench already configured, memory files
for both simulation and the board, and an empty `quartus\` folder.

It prints the accuracy and latency, then tells you to open that folder's
`README.md`. **That README has the exact steps for that specific variant, with
its parameter values already filled in.** Follow it rather than guessing.

### 2. Simulate it

```powershell
cd variants\01_784-10\sim
vsim -c -do run.do
cd ..\..\..
```

`run.do` is pre-filled — no parameters to set. You need:

```
 RTL vs reference : 0 mismatches  (must be 0)
```

That is the result that matters. It proves the Verilog computes exactly what
the Python model computes.

### 3. Compile it in Quartus

Create the project **inside that variant's `quartus\` folder** — the memory
files and `mnist.sdc` are already sitting there, which is exactly where
`$readmemh` looks.

- Top-level entity: `mnist_top` for the baseline, `mnist_top2` for hidden-layer
  variants (the variant's README tells you which)
- Add the five `.v` files from `..\rtl\`
- Device: Cyclone IV E, **EP4CE6E22C8N**
- Set the parameters shown in the variant's README at the top of the top-level
  file
- Pin Planner from your board schematic; unused pins → *As input tri-stated*
- Ctrl+L

Then record logic elements, M9K blocks, multipliers and Fmax into that
variant's `RESULTS.md`.

### 4. Program the board

Programmer → `quartus\output_files\mnist.sof` → Start. Check the digits against
`quartus\labels.mem`.

---

## Then compare

Once you've built two or more:

```powershell
py compare.py
```

This does something worth understanding. Before printing any table, it checks:

1. every variant trained with the same epochs, batch size, learning rate,
   threshold and seed;
2. the shared RTL files are byte-identical across variants (SHA-256);
3. all hidden-layer variants used the same `infer_engine2.v`.

If anything drifted it says **FAIL** and names the variant. That check is the
reason building one at a time is safe — it catches the one real risk in this
workflow, which is variants that aren't actually comparable.

It writes `RESULTS_SUMMARY.md` and `RESULTS_SUMMARY.csv` with all three thesis
tables.

---

## Suggested order

| Order | Command | Why |
|---|---|---|
| 1 | `py build_variant.py 0` | your known-good baseline; confirms the flow works |
| 2 | `py build_variant.py 8` | smallest hidden layer; expect it to beat the baseline on **both** accuracy and speed |
| 3 | `py build_variant.py 16` | the recommended design point |
| 4 | `py build_variant.py 32` | won't fit — see below |
| 5 | `py compare.py` | the tables |

`784-32-10` needs ~36 of 30 M9K blocks. The script still builds it and reports
its accuracy (measured in Python, no FPGA needed), and marks it as not fitting.
**Report it as a negative result** — it maps the boundary of the design space,
which is a genuine finding. The interesting part is *why*: the image ROM stores
one pixel per byte while carrying one bit, so packing to 1 bit/pixel would free
7 blocks. The binding constraint is storage format, not model size.

---

## Time budget

| | |
|---|---|
| Per variant: training | 10–15 min (unattended) |
| Per variant: simulation | ~1 min |
| Per variant: Quartus + board | 30–45 min |
| Four variants, end to end | roughly one full day |

**If time is short:** do variants 0 and 16 fully, build 8 and 32 without
Quartus (their accuracy and latency numbers are still valid), then
`compare.py`. That supports every claim your thesis needs.

---

## If something goes wrong

| Symptom | Cause |
|---|---|
| `compare.py` says FAIL | you edited a copy of the RTL, or changed the config block between builds — rebuild the named variant |
| Nonzero mismatches | wrong `.mem` files in `sim\` — they're per-variant, don't mix them |
| Always the same digit on the board | `.mem` files not in the `quartus\` folder next to the `.qpf` |
| Digit inverted | flip `SEG_ACTIVE_LOW` in the top-level file |
| Blank display | flip `DIG_ACTIVE_LOW` |
| Design won't fit | `NUM_TEST_IMAGES` must be 10 for the board, not 200 |
