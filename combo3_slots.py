"""Combo 3 - the capacity knee: how many addressed things can the bus hold? (GPU, ~15 min)

Wutz, Zazio & Weisz (J Neurosci 2020): parietal alpha bursts carve out separate
objects up to about 4; above that, individuation breaks down and the brain falls
back to the ensemble (the centroid). The morning's films showed the machine
version of the two ends:
  * one noun slot + the centroid of 4 animals  -> SDXL draws ONE prototype animal;
  * scene.py, one slot per entity               -> separate, addressable entities.

This sweeps the number of slots N = 1, 2, 3, 4, 6, 8 and asks how many of the N
steered animals are actually in the picture. Three arms, same seeds:

  native  : "a photo of a cat, a horse, a cow and a pig"  typed as text (SDXL's own count)
  slots   : "a photo of a dog, a dog, a dog and a dog", each dog-slot pushed by its own
            rotated Qwen step dog -> animal_k (word tokens), plus ONE push of the
            sentence summary blocks along the summed change (scene.py's "sum" mix)
  rank1   : "a photo of a dog" pushed to the CENTROID of the N animals in Qwen's
            J-space (the old ensemble film), at full push length

Scoring: CLIP ViT-L/14 zero-shot over the 24-animal pool (+ dog). recall@N is the
fraction of the N targets among the image's top-N animals; chance is N/24.

Predictions written before running:
  * native and slots both fall off after N ~ 4 (a capacity knee in the generator);
  * slots tracks native up to the knee (the addressed bus works);
  * rank1 stays near 1/N of the targets at every N: one point can only be one kind.

    python combo3_slots.py                        (defaults: ridge map, 4 seeds)
    python combo3_slots.py --ns 1,2,4,8 --seeds 2  (quick)
    python combo3_slots.py --dry
"""

import argparse
import json
import os
import time

import numpy as np

from common import DEFAULT_PROJECTOR, DEFAULT_RUN, add_projector_to_path

POOL = ("cat horse cow pig sheep goat rabbit bear wolf fox deer elephant lion tiger monkey camel "
        "panda duck owl eagle chicken frog turtle squirrel").split()   # 24, all single Qwen tokens
START = "dog"
WORD_BLOCKS = {"enc1_word": slice(0, 768), "enc2_word": slice(768, 2048)}
GLOBAL_BLOCKS = {"enc1_eot": slice(0, 768), "enc2_eot": slice(768, 2048), "pooled": None}


def template(n):
    if n == 1:
        return "a photo of a {0}"
    if n == 2:
        return "a photo of a {0} and a {1}"
    return "a photo of " + ", ".join(f"a {{{k}}}" for k in range(n - 1)) + f" and a {{{n - 1}}}"


def pick_targets(n, seed):
    return [str(w) for w in np.random.default_rng(1000 + seed).choice(POOL, size=n, replace=False)]


def slot_condition(E0, P0, slots, eot, dLMs, maps, kind, alpha, ref):
    """Each slot k gets its own push on its own tokens; the summary blocks get one
    push along the summed change. E0 [77,2048], P0 [1280] torch tensors."""
    import torch
    E, P = E0.clone(), P0.clone()
    for k, dLM in enumerate(dLMs):
        ramp = float(min(1.0, np.linalg.norm(dLM) / ref))
        for bl, sl in WORD_BLOCKS.items():
            d = torch.as_tensor(maps[f"{kind}_{bl}"] @ dLM, dtype=E.dtype, device=E.device)
            E[slots[k], sl] += alpha * float(maps[f"m_{bl}"]) * ramp * d / (d.norm() + 1e-12)
    tot = np.sum(dLMs, axis=0)
    ramp = float(min(1.0, np.linalg.norm(tot) / ref))
    for bl, sl in GLOBAL_BLOCKS.items():
        d = torch.as_tensor(maps[f"{kind}_{bl}"] @ tot, dtype=E.dtype, device=E.device)
        u = alpha * float(maps[f"m_{bl}"]) * ramp * d / (d.norm() + 1e-12)
        if bl == "pooled":
            P += u
        else:
            E[eot:, sl] += u
    return E, P


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default=DEFAULT_RUN)
    ap.add_argument("--projector", default=DEFAULT_PROJECTOR)
    ap.add_argument("--ns", default="1,2,3,4,6,8")
    ap.add_argument("--seeds", type=int, default=4)
    ap.add_argument("--arms", default="native,slots,rank1")
    ap.add_argument("--map", default="ridge", choices=["procrustes", "ridge"])
    ap.add_argument("--alpha", type=float, default=1.5)
    ap.add_argument("--size", type=int, default=768)
    ap.add_argument("--nsteps", type=int, default=25)
    ap.add_argument("--guidance", type=float, default=5.0)
    ap.add_argument("--clip", default="openai/clip-vit-large-patch14")
    ap.add_argument("--offload", action="store_true")
    ap.add_argument("--out", default=None)
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--score-only", default=None, help="re-score an existing output folder")
    a = ap.parse_args()
    add_projector_to_path(a.projector)
    ns = [int(x) for x in a.ns.split(",")]
    arms = a.arms.split(",")

    js = np.load(os.path.join(a.run, "jspace.npz"))
    words = [str(w) for w in js["words"]]
    I = {w: i for i, w in enumerate(words)}
    missing = [w for w in POOL + [START] if w not in I]
    if missing:
        raise SystemExit(f"not in the bank: {missing}")

    jobs = []
    for n in ns:
        for s in range(a.seeds):
            t = pick_targets(n, s)
            for arm in arms:
                jobs.append(dict(n=n, seed=s, arm=arm, targets=t))
    print(f"[plan] {len(jobs)} images: N in {ns}, {a.seeds} seeds, arms {arms}")
    for j in jobs[: 3 * len(arms)]:
        print(f"   N={j['n']} seed={j['seed']} {j['arm']:6s} {j['targets']}")
    if a.dry:
        return

    out = a.score_only or a.out or os.path.join("runs", f"slots_{a.map}_{time.strftime('%H%M%S')}")
    os.makedirs(out, exist_ok=True)
    import dream  # noqa: F401
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"

    if not a.score_only:
        from dream import load_pipe
        from scene import slot_positions
        from sdxl_blocks import BLOCKS, SDXLText, steer
        maps = dict(np.load(os.path.join(a.run, "maps.npz")))
        Vc = js["V"].astype(np.float64) - maps["mu_X"]
        rng = np.random.default_rng(0)
        pr = rng.integers(0, len(Vc), size=(500, 2))
        ref = float(np.median(np.linalg.norm(Vc[pr[:, 0]] - Vc[pr[:, 1]], axis=1)))
        pipe = load_pipe(device, a.offload)
        text = SDXLText.from_pipe(pipe, device)
        t0 = time.time()
        for k, j in enumerate(jobs):
            n, s, arm, tg = j["n"], j["seed"], j["arm"], j["targets"]
            if arm == "native":
                prompt = template(n).format(*tg)
                E, P = text.encode([prompt])
                E, P = E[0], P[0]
            elif arm == "slots":
                tmpl = template(n)
                prompt = tmpl.format(*([START] * n))
                E0, P0 = text.encode([prompt])
                slots = slot_positions(text.tok1, tmpl, [START] * n)
                eot = len(text.tok1(prompt).input_ids) - 1
                dLMs = [Vc[I[w]] - Vc[I[START]] for w in tg]
                E, P = slot_condition(E0[0], P0[0], slots, eot, dLMs, maps, a.map, a.alpha, ref)
            else:
                prompt = template(1).format(START)
                E0, P0 = text.encode([prompt])
                wpos, eot = text.positions(prompt)
                dLM = Vc[[I[w] for w in tg]].mean(0) - Vc[I[START]]
                deltas = {bl: maps[f"{a.map}_{bl}"] @ dLM for bl in BLOCKS}
                steps = {bl: a.alpha * float(maps[f"m_{bl}"]) for bl in BLOCKS}   # full length
                E, P = steer(E0[0], P0[0], wpos, eot, deltas, steps)
            g = torch.Generator("cpu").manual_seed(100 + s)
            lat = torch.randn((1, 4, a.size // 8, a.size // 8), generator=g).to(device, torch.float16)
            img = pipe(prompt_embeds=E[None].half(), pooled_prompt_embeds=P[None].half(), latents=lat,
                       num_inference_steps=a.nsteps, guidance_scale=a.guidance,
                       height=a.size, width=a.size).images[0]
            j["file"] = f"N{n}_s{s}_{arm}.png"
            j["prompt"] = prompt
            img.save(os.path.join(out, j["file"]))
            print(f"[{k + 1}/{len(jobs)}] N={n} s={s} {arm:6s} {'+'.join(tg)}  "
                  f"{(time.time() - t0) / (k + 1):.1f}s/img", flush=True)
        with open(os.path.join(out, "jobs.json"), "w") as fh:
            json.dump(jobs, fh, indent=2)
        del pipe, text
        import gc
        gc.collect()
        torch.cuda.empty_cache() if device == "cuda" else None
    else:
        with open(os.path.join(out, "jobs.json")) as fh:
            jobs = json.load(fh)

    # ---- score with CLIP ----
    from PIL import Image
    from transformers import CLIPModel, CLIPProcessor
    clip = CLIPModel.from_pretrained(a.clip).to(device).eval()
    proc = CLIPProcessor.from_pretrained(a.clip)
    names = POOL + [START]
    with torch.no_grad():
        ti = proc(text=[f"a photo of a {w}" for w in names], return_tensors="pt", padding=True).to(device)
        T = clip.get_text_features(**ti)
        T = T / T.norm(dim=-1, keepdim=True)
        for j in jobs:
            im = proc(images=Image.open(os.path.join(out, j["file"])).convert("RGB"), return_tensors="pt").to(device)
            F = clip.get_image_features(**im)
            F = F / F.norm(dim=-1, keepdim=True)
            sim = (F @ T.T)[0].cpu().numpy()
            order = [names[i] for i in np.argsort(-sim)]
            top = order[: j["n"]]
            j["clip_top"] = order[: max(8, j["n"])]
            j["recall"] = len(set(top) & set(j["targets"])) / j["n"]
            j["dog_in_top"] = START in top

    table = {}
    for arm in arms:
        for n in ns:
            r = [j["recall"] for j in jobs if j["arm"] == arm and j["n"] == n]
            table.setdefault(arm, {})[n] = float(np.mean(r))
    print("\nrecall@N of the N target animals (CLIP), mean over seeds; chance = N/24")
    print("N       " + " ".join(f"{n:6d}" for n in ns))
    for arm in arms:
        print(f"{arm:7s} " + " ".join(f"{table[arm][n]:6.2f}" for n in ns))
    print("chance  " + " ".join(f"{n / len(POOL):6.2f}" for n in ns))
    print("expected #animals present (recall*N):")
    for arm in arms:
        print(f"{arm:7s} " + " ".join(f"{table[arm][n] * n:6.2f}" for n in ns))
    with open(os.path.join(out, "slots_result.json"), "w") as fh:
        json.dump(dict(args=vars(a), table=table, jobs=jobs), fh, indent=2)

    try:
        from dream import contact_sheet, caption
        for arm in arms:
            shots = [caption(Image.open(os.path.join(out, j["file"])).convert("RGB"),
                             f"N={j['n']} rec {j['recall']:.2f}")
                     for n in ns for j in jobs if j["arm"] == arm and j["n"] == n]
            contact_sheet(shots, cols=a.seeds, thumb=200).save(os.path.join(out, f"sheet_{arm}.jpg"), quality=88)
    except Exception as e:  # noqa: BLE001
        print(f"[sheet] skipped ({e})")
    print(f"[saved] {out}/slots_result.json, sheet_<arm>.jpg")


if __name__ == "__main__":
    main()
