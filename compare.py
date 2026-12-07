#!/usr/bin/env python3
"""
compare.py -- collect every built variant, CHECK the comparison is valid, and
emit the results table.

    py compare.py

Building variants one at a time is convenient, but it creates a risk: if the
training config or the RTL changed between builds, the variants are no longer
comparable and any conclusion drawn from them is wrong. This script checks for
that before printing anything:

  1. HYPERPARAMETERS -- every variant must have trained with the same epochs,
     batch size, learning rate, threshold and seed.
  2. SHARED RTL -- files used by more than one variant (rom_sync.v,
     seg7_decoder.v, debounce.v) must be byte-identical across them.
  3. ENGINE RTL -- all hidden-layer variants must share the same
     infer_engine2.v; only their parameters may differ.

If anything differs it says so and tells you which variant to rebuild. Being
able to state in the thesis that this was checked programmatically is worth
more than asserting it.

Needs only the standard library + numpy. No PyTorch, no MNIST.
"""

import os
import sys
import json
import glob

VARIANTS_DIR = "variants"
M9K_BLOCKS = 30

SHARED_RTL = ["rom_sync.v", "seg7_decoder.v", "debounce.v"]


def load_variants():
    out = []
    for d in sorted(glob.glob(os.path.join(VARIANTS_DIR, "*"))):
        pj = os.path.join(d, "params.json")
        if os.path.isfile(pj):
            p = json.load(open(pj))
            p["_dir"] = d
            out.append(p)
    return out


def check_consistency(vs):
    """Returns (ok, list_of_problems)."""
    problems = []

    # ---- 1. hyperparameters ----
    ref = vs[0]["hyperparams"]
    for v in vs[1:]:
        for k, val in ref.items():
            if v["hyperparams"].get(k) != val:
                problems.append(
                    f"hyperparameter '{k}' differs: "
                    f"{vs[0]['variant']} used {val}, "
                    f"{v['variant']} used {v['hyperparams'].get(k)}")

    # ---- 2. shared RTL files ----
    for f in SHARED_RTL:
        seen = {}
        for v in vs:
            h = v.get("rtl_sha256", {}).get(f)
            if h:
                seen.setdefault(h, []).append(v["variant"])
        if len(seen) > 1:
            groups = "; ".join(f"{h[:8]}: {', '.join(n)}" for h, n in seen.items())
            problems.append(f"shared RTL '{f}' is not identical across variants -> {groups}")

    # ---- 3. engine RTL among hidden-layer variants ----
    hid = [v for v in vs if v["H"] > 0]
    if len(hid) > 1:
        seen = {}
        for v in hid:
            h = v.get("rtl_sha256", {}).get("infer_engine2.v")
            if h:
                seen.setdefault(h, []).append(v["variant"])
        if len(seen) > 1:
            groups = "; ".join(f"{h[:8]}: {', '.join(n)}" for h, n in seen.items())
            problems.append(f"'infer_engine2.v' differs between hidden-layer variants -> {groups}")

    return (len(problems) == 0), problems


def main():
    if not os.path.isdir(VARIANTS_DIR):
        print(f"ERROR: no {VARIANTS_DIR}/ folder. Run build_variant.py first.")
        sys.exit(1)

    vs = load_variants()
    if not vs:
        print(f"ERROR: no variants found in {VARIANTS_DIR}/.")
        print("Build at least one:  py build_variant.py 0")
        sys.exit(1)

    vs.sort(key=lambda v: v["H"])
    print("=" * 78)
    print(f"  FOUND {len(vs)} VARIANT(S): " + ", ".join(v["variant"] for v in vs))
    print("=" * 78)

    # ---------------- validity check ----------------
    ok, problems = check_consistency(vs)
    print("\nCOMPARISON VALIDITY CHECK")
    print("-" * 78)
    if ok:
        h = vs[0]["hyperparams"]
        print("  PASS -- all variants are directly comparable.")
        print(f"    identical hyperparameters : epochs={h['epochs']}, "
              f"batch={h['batch_size']}, lr={h['lr']}, "
              f"threshold={h['threshold']}, seed={h['seed']}")
        print(f"    identical shared RTL      : {', '.join(SHARED_RTL)}")
        if len([v for v in vs if v["H"] > 0]) > 1:
            print("    identical engine RTL      : infer_engine2.v")
    else:
        print("  *** FAIL -- these variants are NOT directly comparable ***")
        for p in problems:
            print(f"    - {p}")
        print("\n  Fix by rebuilding the affected variant(s) after making")
        print("  common/rtl and the config block in build_variant.py consistent.")
    print("-" * 78)

    # ---------------- accuracy table ----------------
    print("\nTABLE 1 -- ACCURACY (all 10,000 MNIST test images)")
    print("-" * 78)
    print(f"{'variant':>12} {'params':>9} {'float %':>9} {'int8 %':>9} {'loss pp':>9}")
    print("-" * 78)
    for v in vs:
        H = v["H"]
        npar = 784 * 10 + 10 if H == 0 else 784 * H + H + H * 10 + 10
        print(f"{v['variant']:>12} {npar:>9,} {v['acc_float']*100:>9.2f} "
              f"{v['acc_int']*100:>9.2f} {v['quant_loss']*100:>+9.2f}")

    # ---------------- resources table ----------------
    print("\nTABLE 2 -- RESOURCES (predicted; replace with Quartus Fitter numbers)")
    print("-" * 78)
    print(f"{'variant':>12} {'M9K pred':>10} {'mults':>7} {'fits':>6}")
    print("-" * 78)
    for v in vs:
        print(f"{v['variant']:>12} {v['m9k_predicted']:>7}/{M9K_BLOCKS} "
              f"{v['multipliers']:>7} {'yes' if v['m9k_fits'] else 'NO':>6}")

    # ---------------- latency table ----------------
    print("\nTABLE 3 -- LATENCY @ 50 MHz")
    print("-" * 78)
    print(f"{'variant':>12} {'cycles':>10} {'us':>9} {'per second':>12}")
    print("-" * 78)
    for v in vs:
        print(f"{v['variant']:>12} {v['cycles']:>10,} {v['latency_us']:>9.1f} "
              f"{50e6/v['cycles']:>12,.0f}")

    # ---------------- observations ----------------
    print("\nOBSERVATIONS")
    print("-" * 78)
    base = next((v for v in vs if v["H"] == 0), None)
    if base:
        for v in vs:
            if v["H"] == 0:
                continue
            da = (v["acc_int"] - base["acc_int"]) * 100
            dc = v["cycles"] - base["cycles"]
            faster = "FASTER" if dc < 0 else "slower"
            print(f"  {v['variant']:>11}: {da:+.2f} pp accuracy, "
                  f"{abs(dc):,} cycles {faster} than the baseline")
    notfit = [v["variant"] for v in vs if not v["m9k_fits"]]
    if notfit:
        print(f"  does not fit on EP4CE6E22C8N: {', '.join(notfit)}")
        print("    (image ROM stores 1 pixel per BYTE; packing to 1 bit/pixel")
        print("     frees 7 M9K blocks and may bring it within budget)")

    # ---------------- csv ----------------
    with open("RESULTS_SUMMARY.csv", "w") as f:
        f.write("variant,H,acc_float,acc_int,quant_loss,cycles,latency_us,"
                "m9k_predicted,multipliers,fits\n")
        for v in vs:
            f.write(f"{v['variant']},{v['H']},{v['acc_float']:.4f},{v['acc_int']:.4f},"
                    f"{v['quant_loss']:.4f},{v['cycles']},{v['latency_us']:.1f},"
                    f"{v['m9k_predicted']},{v['multipliers']},{int(v['m9k_fits'])}\n")

    # ---------------- markdown summary ----------------
    with open("RESULTS_SUMMARY.md", "w") as f:
        f.write("# Study Results\n\n")
        f.write(f"Comparison validity: **{'PASS' if ok else 'FAIL'}**")
        if ok:
            h = vs[0]["hyperparams"]
            f.write(f" — all variants trained with identical hyperparameters "
                    f"(epochs={h['epochs']}, batch={h['batch_size']}, lr={h['lr']}, "
                    f"seed={h['seed']}) and byte-identical shared RTL, verified by "
                    f"SHA-256.\n\n")
        else:
            f.write("\n\n")
            for p in problems:
                f.write(f"- {p}\n")
            f.write("\n")

        f.write("## Table 1 — Accuracy (10,000 test images)\n\n")
        f.write("| Variant | Parameters | Float | Integer | Quant. loss |\n")
        f.write("|---|---|---|---|---|\n")
        for v in vs:
            H = v["H"]
            npar = 784 * 10 + 10 if H == 0 else 784 * H + H + H * 10 + 10
            f.write(f"| {v['variant']} | {npar:,} | {v['acc_float']*100:.2f}% | "
                    f"**{v['acc_int']*100:.2f}%** | {v['quant_loss']*100:+.2f} pp |\n")

        f.write("\n## Table 2 — Resources\n\n")
        f.write("| Variant | M9K predicted | M9K actual | LEs | Mults | Fmax | Fits |\n")
        f.write("|---|---|---|---|---|---|---|\n")
        for v in vs:
            f.write(f"| {v['variant']} | {v['m9k_predicted']}/{M9K_BLOCKS} | | | "
                    f"{v['multipliers']} | | {'yes' if v['m9k_fits'] else 'no'} |\n")
        f.write("\nFill the blank columns from the Quartus Fitter report.\n")

        f.write("\n## Table 3 — Latency @ 50 MHz\n\n")
        f.write("| Variant | Cycles | Latency | Throughput |\n")
        f.write("|---|---|---|---|\n")
        for v in vs:
            f.write(f"| {v['variant']} | {v['cycles']:,} | {v['latency_us']:.1f} us | "
                    f"{50e6/v['cycles']:,.0f}/s |\n")

    print("-" * 78)
    print("\nWrote RESULTS_SUMMARY.md and RESULTS_SUMMARY.csv")
    print("=" * 78)


if __name__ == "__main__":
    main()
