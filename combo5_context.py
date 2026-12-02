"""Combo 5 - a brain is always inside a context. Which channel does context use? (GPU, ~2 min)

Antti, Dec 2: "there is always binding factor. there is always context. a brain
is always inside context." The scene films agree: the sentence summary held the
farm while addressed slots changed the animals, and identity leaked through the
summary (the woman->man change put horns on the cow).

Combo 1 split every word into a KIND (coarse, crosses to another model at cos
~0.95) and a RESIDUE (fine, mostly private, cos ~0.3). This asks where context
acts. The same word is read inside different scenes,

    "On the old farm, among the barns and fields, there was a <w>"
    "Far out at sea, beneath the waves and the gulls, there was a <w>"   ...

and the layer-23 state at <w> is read through Qwen's own J-space: r = V h, one
number per bank word (how much this state pushes toward saying that word). Three
changes of r are compared, all as vectors over the 361 kind-labelled words:

    context  : same word, scene vs a neutral sentence
    sibling  : same scene, word swapped for another of the same kind
    cross    : same scene, word swapped for one of another kind

For each, the KIND SHARE is the part of the change that is a per-kind shift
(every word of a kind moving together), out of the whole change. A random change
gives ~0.05. If context acts mostly on the kind channel, then context is exactly
the part that can live on a shared bus between models - the outside matrix holds
the scene, each model keeps its own residues.

Also reported: which kinds each scene lifts (does "sea" lift animal/land/vehicle,
"kitchen" lift food/kitchen?), and whether the word still wins its own readout
inside the scene (context holds without overwriting the object).

Prediction written before running: kind share context > cross > sibling, with
context well above 0.05.

    python combo5_context.py --run ../PlatonicDreamProjector/runs/qwen17
"""

import argparse
import json
import os

import numpy as np

from common import DEFAULT_RUN, kind_of, load_run

SCENES = {
    "neutral": "This is a {w}",
    "farm": "On the old farm, among the barns and the fields, there was a {w}",
    "sea": "Far out at sea, beneath the waves and the gulls, there was a {w}",
    "kitchen": "In the busy kitchen, next to the stove and the pans, there was a {w}",
    "battle": "On the battlefield, among the soldiers and the cannons, there was a {w}",
    "fairytale": "In the enchanted castle of the old fairy tale, there was a {w}",
    "city": "In the crowded city street, between the cars and the shops, there was a {w}",
    "space": "Far away in outer space, between the planets and the stars, there was a {w}",
}
TARGETS = ("dog horse cow cat fish bird owl snake dragon apple bread cheese honey coffee wine "
           "milk tree flower grass mushroom moon star cloud storm boat ship car train rocket "
           "sword shield cannon knife cup pot bowl key rope lamp clock book map coin ring hat "
           "crown boot house castle tower bridge church king soldier sailor farmer chef witch "
           "rock sand fire ice gold").split()


def kind_share(delta, labels, rows):
    """Share of a change (vector over words) that is a uniform shift within kinds."""
    z = delta[rows] - delta[rows].mean()
    L = labels[rows]
    m = np.zeros_like(z)
    for k in set(L):
        m[L == k] = z[L == k].mean()
    return float((m ** 2).sum() / ((z ** 2).sum() + 1e-12))


def read_states(model, tok, prompts, layer, device, batch=16):
    """Layer-`layer` residual state at the LAST token of each prompt (left padding)."""
    import torch
    out = []
    for i in range(0, len(prompts), batch):
        enc = tok(prompts[i:i + batch], return_tensors="pt", padding=True)
        enc = {k: v.to(device) for k, v in enc.items()}
        with torch.no_grad():
            o = model(**enc, output_hidden_states=True, use_cache=False)
        out.append(o.hidden_states[layer + 1][:, -1, :].float().cpu().numpy())
    return np.concatenate(out)


def analyse(R, words, targets, scenes, labels, rows, word_index):
    """R[scene][target] = readout vector over the bank. Returns the report dict."""
    rng = np.random.default_rng(0)
    kinds = {t: labels[word_index[t]] for t in targets}
    res = dict(context=[], sibling=[], cross=[])
    for s in scenes:
        if s == "neutral":
            continue
        for t in targets:
            res["context"].append(kind_share(R[s][t] - R["neutral"][t], labels, rows))
    for s in scenes:
        for _ in range(200):
            a, b = rng.choice(targets, 2, replace=False)
            key = "sibling" if kinds[a] == kinds[b] else "cross"
            res[key].append(kind_share(R[s][b] - R[s][a], labels, rows))
    K = len(set(labels[rows]))
    rep = dict(kind_share={k: dict(mean=float(np.mean(v)), n=len(v)) for k, v in res.items()},
               random_change_expected=(K - 1) / (rows.sum() - 1))
    lifts, own = {}, {}
    for s in scenes:
        if s == "neutral":
            continue
        D = np.mean([R[s][t] - R["neutral"][t] for t in targets], axis=0)
        z = D[rows] - D[rows].mean()
        L = labels[rows]
        per = {k: float(z[L == k].mean() / (z.std() + 1e-12)) for k in sorted(set(L))}
        lifts[s] = sorted(per.items(), key=lambda kv: -kv[1])[:4]
    for s in scenes:
        hits = []
        for t in targets:
            r = R[s][t] - np.mean([R[s][u] for u in targets], axis=0)   # this word vs the other targets here
            hits.append(int(words[int(np.argmax(r))] == t))
        own[s] = float(np.mean(hits))
    rep["scene_lifts_kinds"] = lifts
    rep["word_wins_own_readout"] = own
    return rep


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default=DEFAULT_RUN)
    ap.add_argument("--model", default=None, help="default: the model the run was made with")
    ap.add_argument("--out", default="results/context.json")
    a = ap.parse_args()

    meta = json.load(open(os.path.join(a.run, "jspace.json")))
    model_name = a.model or meta["model"]
    words, V, _ = load_run(a.run)
    wi = {w: i for i, w in enumerate(words)}
    kinds = kind_of()
    labels = np.array([kinds.get(w, "") for w in words])
    rows = labels != ""
    targets = [t for t in TARGETS if t in wi and labels[wi[t]]]
    print(f"[model] {model_name}, layer {meta['layer']}; {len(targets)} target words, {len(SCENES)} scenes")

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(model_name)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    try:
        model = AutoModelForCausalLM.from_pretrained(model_name, dtype=dtype)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=dtype)
    model = model.to(device).eval()

    prompts, keys = [], []
    for s, tmpl in SCENES.items():
        for t in targets:
            prompts.append(tmpl.format(w=t))
            keys.append((s, t))
    H = read_states(model, tok, prompts, meta["layer"], device)
    Rall = H @ V.T
    R = {s: {} for s in SCENES}
    for (s, t), r in zip(keys, Rall):
        R[s][t] = r
    rep = analyse(R, words, targets, list(SCENES), labels, rows, wi)
    rep.update(model=model_name, layer=meta["layer"], targets=targets, scenes=SCENES)

    print("\nkind share of a change in the J-space readout (random change ~ "
          f"{rep['random_change_expected']:.3f})")
    for k, v in rep["kind_share"].items():
        print(f"  {k:8s} {v['mean']:.3f}  (n={v['n']})")
    print("\nkinds each scene lifts most (z over kinds):")
    for s, l in rep["scene_lifts_kinds"].items():
        print(f"  {s:9s} " + ", ".join(f"{k} {v:+.2f}" for k, v in l))
    print("\nword still wins its own readout inside the scene:")
    for s, v in rep["word_wins_own_readout"].items():
        print(f"  {s:9s} {v:.2f}")
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(rep, f, indent=2)
    print(f"[saved] {a.out}")


if __name__ == "__main__":
    main()
