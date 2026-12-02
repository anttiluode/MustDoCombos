"""Combo 1 - which grain crosses between models? (CPU, seconds)

Rakeisuus / Maatuska / Theory asked how a frozen model's vector splits into a
coarse KIND and a fine RESIDUE (Sihti: the part that bleeds out). The Murphy &
Brostow paper says one rotation carries J-space between models. This asks:
carries WHICH part?

Every bank word's J-lens vector (Qwen3-1.7B, layer 23) and its SDXL block vector
are split the same way:

    v = c(kind) + r          c = mean of the kind's FIT words, r = the rest

A Procrustes rotation is fitted on 5/6 of the words, and on the held-out sixth
we measure, per SDXL block, cos(R c_A, c_B), cos(R r_A, r_B) and whether the
rotated residue finds its own word among its siblings.

Null: the same split with RANDOM groups of the same sizes. Averaging alone makes
any centroid cleaner, so the kind must beat random groups to count.

Then two consequences:
  * beta sweep  - send c + beta*r instead of v (kind guessed from Qwen alone);
  * steps       - a film step v_b - v_a inside one kind vs across kinds.

    python combo1_grain.py --run ../PlatonicDreamProjector/runs/qwen17
"""

import argparse
import json
import os

import numpy as np

from common import BLOCKS, DEFAULT_RUN, cos, grain_filter, kind_centroids, kind_of, load_run, procrustes


def split_test(X0, Y0, labels, rng, reps, test_frac=1 / 6):
    out = dict(whole=[], kind=[], residue=[], residue_top1=[], chance=[])
    n = len(X0)
    for _ in range(reps):
        perm = rng.permutation(n)
        te, tr = perm[: int(n * test_frac)], perm[int(n * test_frac):]
        X, Y = X0 - X0[tr].mean(0), Y0 - Y0[tr].mean(0)
        R = procrustes(X[tr], Y[tr])
        cx, cy = kind_centroids(X, labels, tr), kind_centroids(Y, labels, tr)
        RX = X @ R.T
        for i in te:
            k = labels[i]
            if k not in cx:
                continue
            out["whole"].append(cos(RX[i], Y[i]))
            out["kind"].append(cos(cx[k] @ R.T, cy[k]))
            rx = RX[i] - cx[k] @ R.T
            out["residue"].append(cos(rx, Y[i] - cy[k]))
            sib = np.where(labels == k)[0]
            Ry = Y[sib] - cy[k]
            s = Ry @ rx / (np.linalg.norm(Ry, axis=1) * np.linalg.norm(rx) + 1e-12)
            out["residue_top1"].append(float(sib[int(np.argmax(s))] == i))
            out["chance"].append(1 / len(sib))
    return {k: float(np.mean(v)) for k, v in out.items()}


def beta_test(X0, Y0, labels, rng, reps, betas):
    res = {b: [] for b in betas}
    within, across = [], []
    n = len(X0)
    for _ in range(reps):
        perm = rng.permutation(n)
        te, tr = perm[: n // 6], perm[n // 6:]
        X, Y = X0 - X0[tr].mean(0), Y0 - Y0[tr].mean(0)
        R = procrustes(X[tr], Y[tr])
        cents = kind_centroids(X, labels, tr)
        for i in te:
            for b in betas:
                t, _ = grain_filter(X[i], cents, b)
                res[b].append(cos(t @ R.T, Y[i]))
        for _ in range(300):
            i, j = rng.choice(te, 2, replace=False)
            c = cos((X[j] - X[i]) @ R.T, Y[j] - Y[i])
            (within if labels[i] == labels[j] else across).append(c)
    return ({str(b): float(np.mean(v)) for b, v in res.items()},
            dict(within=float(np.mean(within)), n_within=len(within),
                 across=float(np.mean(across)), n_across=len(across)))


def energy_share(Z, labels):
    Z = Z - Z.mean(0)
    C = np.array([Z[labels == l].mean(0) for l in labels])
    return float((C ** 2).sum() / (Z ** 2).sum())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default=DEFAULT_RUN)
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--out", default="results/grain.json")
    a = ap.parse_args()

    words, V, B = load_run(a.run)
    kinds = kind_of()
    idx = np.array([i for i, w in enumerate(words) if w in kinds])
    labels = np.array([kinds[words[i]] for i in idx])
    print(f"[bank] {len(words)} words, {len(idx)} with a kind, {len(set(labels))} kinds")
    X0 = V[idx]
    report = dict(n_words=int(len(idx)), n_kinds=len(set(labels)), blocks={})

    print(f"\nshare of a word's energy that is its kind's centroid: Qwen J-space {energy_share(X0, labels):.3f}")
    report["energy_share_qwen"] = energy_share(X0, labels)
    for bl in BLOCKS:
        report.setdefault("energy_share_sdxl", {})[bl] = energy_share(B[bl][idx], labels)
        print(f"   SDXL {bl:10s} {report['energy_share_sdxl'][bl]:.3f}")

    print("\nheld-out cosine with SDXL's own vector after rotation (kind = real kinds | null = random groups)")
    print(f"{'block':10s} {'whole':>6s} | {'kind':>6s} {'null':>6s} | {'residue':>7s} {'null':>6s} | residue finds own sibling (chance)")
    for bl in BLOCKS:
        Y0 = B[bl][idx]
        real = split_test(X0, Y0, labels, np.random.default_rng(0), a.reps)
        nulls = [split_test(X0, Y0, np.random.default_rng(100 + s).permutation(labels),
                            np.random.default_rng(1), a.reps // 2) for s in range(3)]
        null = {k: float(np.mean([n[k] for n in nulls])) for k in real}
        betas, steps = beta_test(X0, Y0, labels, np.random.default_rng(2), max(5, a.reps // 2),
                                 [0.0, 0.25, 0.5, 0.75, 1.0])
        report["blocks"][bl] = dict(real=real, random_groups=null, beta=betas, steps=steps)
        print(f"{bl:10s} {real['whole']:6.3f} | {real['kind']:6.3f} {null['kind']:6.3f} | "
              f"{real['residue']:7.3f} {null['residue']:6.3f} | {real['residue_top1']:.2f} ({real['chance']:.2f})")

    print("\nsend kind + beta*residue (kind guessed from Qwen); cosine with SDXL's own vector")
    print(f"{'block':10s} " + " ".join(f"b={b:>4s}" for b in ["0", "0.25", "0.5", "0.75", "1"]) + " | film step within kind / across kinds")
    for bl, r in report["blocks"].items():
        print(f"{bl:10s} " + " ".join(f"{v:6.3f}" for v in r["beta"].values())
              + f" | {r['steps']['within']:.3f} / {r['steps']['across']:.3f}")

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\n[saved] {a.out}")


if __name__ == "__main__":
    main()
