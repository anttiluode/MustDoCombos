"""Combo 2 - the grain iris on the bus between models (GPU, ~6 min).

Combo 1 found that the KIND crosses Qwen -> SDXL at cos ~0.95 while the fine
RESIDUE crosses at ~0.3, and the residue is 86% of a word's J-space energy.
The prediction: the striped "wallpaper" frames of the dream films are the
residue landing sideways, and shrinking it before the rotation brings the photo
back.

This renders ONE path several times, once per beta, on the same noise seed:

    t'  = c(t) + beta * (t - c(t))          c = nearest kind centroid in Qwen J-space
    dLM = t' - t'_start                     rotated into SDXL's five blocks as in dream.py

The push LENGTH is kept from the unfiltered path (ramp from |t - t_start|), so
beta only turns the direction toward the kind; it never makes the push weaker.
beta = 1 is exactly dream.py.

Note: a step inside one kind (dog -> horse) has the same centroid at both ends,
so its direction is unchanged by beta. The test is a path that CROSSES kinds;
the default is the morning's wallpaper path dog -> coffee -> beetle -> goat.

    python combo2_grain_film.py                               (defaults, procrustes map)
    python combo2_grain_film.py --map ridge --betas 1,0.5,0.25,0
    python combo2_grain_film.py --dry                          (plan only)
"""

import argparse
import json
import os
import time

import numpy as np

from common import DEFAULT_PROJECTOR, DEFAULT_RUN, add_projector_to_path, grain_filter, kind_centroids, kind_of


def build_frames(path_idx, Vc, inbetween):
    frames = []
    ss = np.linspace(0, 1, inbetween + 1)[:-1]
    for k in range(len(path_idx) - 1):
        a, b = path_idx[k], path_idx[k + 1]
        for s in ss:
            frames.append(dict(t=(1 - s) * Vc[a] + s * Vc[b], a=a, b=b, s=float(s)))
    frames.append(dict(t=Vc[path_idx[-1]], a=path_idx[-1], b=path_idx[-1], s=0.0))
    return frames


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default=DEFAULT_RUN)
    ap.add_argument("--projector", default=DEFAULT_PROJECTOR)
    ap.add_argument("--path", default="dog,coffee,beetle,goat")
    ap.add_argument("--betas", default="1,0.5,0.25")
    ap.add_argument("--map", default="procrustes", choices=["procrustes", "ridge"])
    ap.add_argument("--inbetween", type=int, default=3)
    ap.add_argument("--alpha", type=float, default=1.5)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--size", type=int, default=768)
    ap.add_argument("--nsteps", type=int, default=25)
    ap.add_argument("--guidance", type=float, default=5.0)
    ap.add_argument("--offload", action="store_true")
    ap.add_argument("--out", default=None)
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    add_projector_to_path(a.projector)

    js = np.load(os.path.join(a.run, "jspace.npz"))
    words = [str(w) for w in js["words"]]
    I = {w: i for i, w in enumerate(words)}
    maps = dict(np.load(os.path.join(a.run, "maps.npz")))
    Vc = js["V"].astype(np.float64) - maps["mu_X"]
    path = [w.strip() for w in a.path.split(",")]
    missing = [w for w in path if w not in I]
    if missing:
        ap.error(f"not in the word bank: {missing}")
    kinds = kind_of()
    lab_rows = np.array([i for i, w in enumerate(words) if w in kinds])
    labels = np.array([kinds.get(w, "") for w in words])
    cents = kind_centroids(Vc, labels, lab_rows)
    betas = [float(b) for b in a.betas.split(",")]

    frames = build_frames([I[w] for w in path], Vc, a.inbetween)
    rng = np.random.default_rng(0)
    pr = rng.integers(0, len(Vc), size=(500, 2))
    ref = float(np.median(np.linalg.norm(Vc[pr[:, 0]] - Vc[pr[:, 1]], axis=1)))
    t0 = frames[0]["t"]
    for f in frames:
        f["ramp"] = float(min(1.0, np.linalg.norm(f["t"] - t0) / ref))
        f["label"] = words[f["a"]] if f["s"] == 0 else f"{words[f['a']]}>{words[f['b']]} {f['s']:.2f}"
    plan = {}
    for b in betas:
        s0, _ = grain_filter(t0, cents, b)
        rows = []
        for f in frames:
            t, kind = grain_filter(f["t"], cents, b)
            d, d1 = t - s0, f["t"] - t0
            c = float(d @ d1 / (np.linalg.norm(d) * np.linalg.norm(d1) + 1e-12)) if f["ramp"] > 0 else 1.0
            rows.append(dict(d=d, kind=kind, cos_to_unfiltered=c))
        plan[b] = rows
    print(f"[path] {' -> '.join(path)}   map {a.map}   betas {betas}")
    for i, f in enumerate(frames):
        cs = "  ".join(f"b{b}: {plan[b][i]['kind']:8s} cos {plan[b][i]['cos_to_unfiltered']:+.2f}" for b in betas)
        print(f"  frame {i:2d} {f['label']:22s} ramp {f['ramp']:.2f}   {cs}")
    if a.dry:
        return

    import dream  # noqa: F401  (projector: keeps TF out, faulthandler on)
    import torch
    from dream import caption, contact_sheet, load_pipe, save_video
    from sdxl_blocks import BLOCKS, SDXLText, prompt_for, steer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = a.out or os.path.join("runs", f"grainfilm_{'_'.join(path)}_{a.map}_s{a.seed}_{time.strftime('%H%M%S')}")
    os.makedirs(out, exist_ok=True)
    pipe = load_pipe(device, a.offload)
    text = SDXLText.from_pipe(pipe, device)
    prompt = prompt_for(path[0])
    E0, P0 = text.encode([prompt])
    wpos, eot = text.positions(prompt)
    g = torch.Generator("cpu").manual_seed(a.seed)
    latents = torch.randn((1, 4, a.size // 8, a.size // 8), generator=g).to(device, torch.float16)

    grid, log = [], []
    tt = time.time()
    n = 0
    for b in betas:
        row = []
        for i, f in enumerate(frames):
            d = plan[b][i]["d"]
            deltas = {bl: maps[f"{a.map}_{bl}"] @ d for bl in BLOCKS}
            steps = {bl: a.alpha * float(maps[f"m_{bl}"]) * f["ramp"] for bl in BLOCKS}
            E, P = steer(E0[0], P0[0], wpos, eot, deltas, steps)
            img = pipe(prompt_embeds=E[None].half(), pooled_prompt_embeds=P[None].half(),
                       latents=latents.clone(), num_inference_steps=a.nsteps,
                       guidance_scale=a.guidance, height=a.size, width=a.size).images[0]
            img.save(os.path.join(out, f"b{b}_{i:02d}.png"))
            row.append(caption(img, f"beta {b}  {f['label']}"))
            log.append(dict(beta=b, frame=i, label=f["label"], ramp=f["ramp"], kind=plan[b][i]["kind"],
                            cos_to_unfiltered=plan[b][i]["cos_to_unfiltered"]))
            n += 1
            print(f"[{n}/{len(betas) * len(frames)}] beta {b} {f['label']}  {(time.time() - tt) / n:.1f}s/frame", flush=True)
        save_video(row, os.path.join(out, f"beta{b}.mp4"), 3.0)
        grid += row
    contact_sheet(grid, cols=len(frames), thumb=200).save(os.path.join(out, "grid.jpg"), quality=90)
    with open(os.path.join(out, "grainfilm.json"), "w") as fh:
        json.dump(dict(args=vars(a), path=path, frames=log), fh, indent=2)
    print(f"[saved] {out}/grid.jpg  (one row per beta, top row = beta {betas[0]})")


if __name__ == "__main__":
    main()
