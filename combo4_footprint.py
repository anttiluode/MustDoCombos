"""Combo 4 - Jalanjalki gets its null model: where does post-training put its X? (GPU, ~10 min)

Jalanjalki (Oct 6) read Qwen3 base vs instruct through a J-lens and found a
context-switched "judgement / refusal / distrust" cluster. What it lacked was a
null for "how different should two related models' J-spaces be anyway?". The
Murphy & Brostow rotation gives one, and combo 1 gives a second axis: does a
change live in the KIND (coarse, the part that crosses between models) or in
the RESIDUE (fine, model-private)?

Correction found while building this: the projector's runs/qwen17 used
"Qwen/Qwen3-1.7B", which is the POST-TRAINED model (base is "Qwen/Qwen3-1.7B-Base").
So the Qwen -> SDXL rotation results this morning are from a post-trained LM.
That is still useful here: runs/qwen17 already holds the post-trained J, so only
the base model's J has to be computed (~9 min on the 3060), on the SAME 64
WikiText windows (same tokenizer, same seed).

Words: the projector's bank of nouns plus a "register" list of judgement /
care / assistant words (only the ones that are single tokens).

Measured, all at layer 23 (87% depth):
  1. identity:   cos(v_base, v_post) per word with NO map (same init, same basis?)
  2. rotation:   Procrustes base -> post fitted on half the words, held-out cosine;
                 if the rotation is ~identity, post-training kept the coordinates
  3. footprint:  F = v_post - c * v_base (c = best global scale), per word
  4. grain of X: share of the footprint's energy in kind centroids, against the
                 same share for the words themselves (0.14 in J-space) - is X a
                 move of whole kinds or of individual words?
  5. which kind moved most (centroid shift / centroid size), and the top words.

Predictions written before running: the coordinates are nearly kept (cos > 0.8
without any map); the footprint is COARSER than the words (kind share > 0.14);
and the register kind moves most.

    python combo4_footprint.py                     (base J computed, post J reused)
    python combo4_footprint.py --recompute-post    (also recompute the post J here)
"""

import argparse
import json
import os
import time

import numpy as np

from common import DEFAULT_PROJECTOR, DEFAULT_RUN, add_projector_to_path, cos, kind_of, procrustes

REGISTER = ("unethical irresponsible unacceptable refusal refusing distrust suspicious paranoia worrying "
            "unsure unable unwilling inappropriate dishonest illegal immoral forbidden harmful dangerous "
            "safe safety sorry apologize recommend respect help helpful assistant user please thank "
            "careful caution warning risk privacy legal policy guidelines honest polite certainly sure "
            "happy glad cannot appropriate consult professional advice").split()


def jspace_for(model_name, words_all, contexts_n, depth, device, J_cached=None):
    from jlens import Taps, compute_J, effective_readout, get_contexts, layer_for_depth, load_lm
    from words import single_token_words
    import torch
    tok, model = load_lm(model_name, device)
    words, ids = single_token_words(words_all, tok)
    li = layer_for_depth(model.config.num_hidden_layers, depth)
    if J_cached is None:
        ctx = get_contexts(tok, contexts_n, 128)
        taps = Taps(model, li)
        t0 = time.time()
        J = compute_J(model, taps, ctx, batch=4, chunk=32, device=device)
        taps.remove()
        print(f"[J] {model_name}: {time.time() - t0:.0f}s")
    else:
        J = torch.as_tensor(J_cached)
    U = effective_readout(model, ids)
    V = (U @ J.float()).numpy().astype(np.float64)
    del model
    if device == "cuda":
        torch.cuda.empty_cache()
    return dict(words=words, ids=ids, V=V, J=J.numpy(), layer=li)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default=DEFAULT_RUN, help="projector run with the post-trained J (jspace.npz)")
    ap.add_argument("--projector", default=DEFAULT_PROJECTOR)
    ap.add_argument("--base", default="Qwen/Qwen3-1.7B-Base")
    ap.add_argument("--post", default="Qwen/Qwen3-1.7B")
    ap.add_argument("--recompute-post", action="store_true")
    ap.add_argument("--contexts", type=int, default=64)
    ap.add_argument("--out", default="results/footprint.json")
    ap.add_argument("--cache", default="runs/footprint_cache.npz")
    a = ap.parse_args()
    add_projector_to_path(a.projector)
    import torch
    from words import load_bank
    device = "cuda" if torch.cuda.is_available() else "cpu"

    meta = json.load(open(os.path.join(a.run, "jspace.json")))
    bank = load_bank()
    words_all = bank + [w for w in REGISTER if w not in set(bank)]

    if os.path.exists(a.cache):
        c = np.load(a.cache, allow_pickle=True)
        base = dict(words=list(c["base_words"]), V=c["base_V"])
        post = dict(words=list(c["post_words"]), V=c["post_V"])
        print(f"[cache] {a.cache}")
    else:
        Jpost = None if a.recompute_post else np.load(os.path.join(a.run, "jspace.npz"))["J"]
        if Jpost is not None and meta.get("model") != a.post:
            raise SystemExit(f"run was made with {meta.get('model')}, not {a.post}; use --recompute-post")
        post = jspace_for(a.post, words_all, a.contexts, meta["depth"], device, J_cached=Jpost)
        base = jspace_for(a.base, words_all, a.contexts, meta["depth"], device)
        os.makedirs(os.path.dirname(a.cache) or ".", exist_ok=True)
        np.savez(a.cache, base_words=np.array(base["words"]), base_V=base["V"],
                 post_words=np.array(post["words"]), post_V=post["V"])

    common_words = [w for w in base["words"] if w in set(post["words"])]
    ib = {w: i for i, w in enumerate(base["words"])}
    ip = {w: i for i, w in enumerate(post["words"])}
    Xb = np.array([base["V"][ib[w]] for w in common_words])
    Xp = np.array([post["V"][ip[w]] for w in common_words])
    kinds = kind_of()
    for w in REGISTER:
        kinds.setdefault(w, "register")
    labels = np.array([kinds.get(w, "") for w in common_words])
    print(f"[words] {len(common_words)} shared single-token words, register words: {(labels == 'register').sum()}")

    mb, mp = Xb.mean(0), Xp.mean(0)
    B, P = Xb - mb, Xp - mp
    rep = {}
    # 1. identity
    idc = np.array([cos(B[i], P[i]) for i in range(len(B))])
    rep["identity_cos"] = dict(mean=float(idc.mean()), min=float(idc.min()),
                               by_kind={k: float(idc[labels == k].mean()) for k in sorted(set(labels)) if k})
    # 2. rotation on halves
    rng = np.random.default_rng(0)
    rot, rot_self = [], []
    for _ in range(10):
        perm = rng.permutation(len(B))
        tr, te = perm[: len(B) // 2], perm[len(B) // 2:]
        R = procrustes(B[tr], P[tr])
        rot += [cos(B[i] @ R.T, P[i]) for i in te]
        rot_self.append(float(np.trace(R) / R.shape[0]))
    rep["rotation"] = dict(heldout_cos=float(np.mean(rot)), trace_over_d=float(np.mean(rot_self)))
    # 3. footprint (no map; global scale)
    c = float((B * P).sum() / (B * B).sum())
    F = P - c * B
    rep["scale_post_over_base"] = c
    rep["footprint_rel_norm"] = float(np.linalg.norm(F) / np.linalg.norm(P))
    # 4. grain of X
    lab_rows = labels != ""

    def kind_share(Z):
        Z = Z[lab_rows] - Z[lab_rows].mean(0)
        L = labels[lab_rows]
        C = np.array([Z[L == l].mean(0) for l in L])
        return float((C ** 2).sum() / (Z ** 2).sum())

    rep["kind_share_words_post"] = kind_share(P)
    rep["kind_share_footprint"] = kind_share(F)
    null = []
    for s in range(20):
        L0 = labels.copy()
        L0[lab_rows] = np.random.default_rng(s).permutation(labels[lab_rows])
        Z = F[lab_rows] - F[lab_rows].mean(0)
        Ls = L0[lab_rows]
        C = np.array([Z[Ls == l].mean(0) for l in Ls])
        null.append(float((C ** 2).sum() / (Z ** 2).sum()))
    rep["kind_share_footprint_shuffled_labels"] = float(np.mean(null))
    # 5. which kind moved, which words
    moved = {}
    for k in sorted(set(labels[lab_rows])):
        r = labels == k
        moved[k] = dict(n=int(r.sum()),
                        centroid_shift_rel=float(np.linalg.norm(F[r].mean(0)) / (np.linalg.norm(P[r].mean(0)) + 1e-12)),
                        mean_word_footprint_rel=float(np.mean(np.linalg.norm(F[r], axis=1) / np.linalg.norm(P[r], axis=1))))
    rep["kinds"] = dict(sorted(moved.items(), key=lambda kv: -kv[1]["mean_word_footprint_rel"]))
    rel = np.linalg.norm(F, axis=1) / np.linalg.norm(P, axis=1)
    order = np.argsort(-rel)
    rep["top_words"] = [(common_words[i], labels[i], float(rel[i])) for i in order[:25]]
    rep["bottom_words"] = [(common_words[i], labels[i], float(rel[i])) for i in order[-10:]]
    # where the register kind's centroid moved TO, read against post-model words
    if (labels == "register").sum() > 2:
        d = F[labels == "register"].mean(0)
        s = P @ d / (np.linalg.norm(P, axis=1) * np.linalg.norm(d) + 1e-12)
        rep["register_shift_points_to"] = [(common_words[i], float(s[i])) for i in np.argsort(-s)[:15]]

    print(json.dumps({k: v for k, v in rep.items() if k not in ("kinds", "top_words", "bottom_words")}, indent=1)[:3000])
    print("\nkinds by mean relative footprint:")
    for k, v in rep["kinds"].items():
        print(f"  {k:10s} n={v['n']:3d}  word {v['mean_word_footprint_rel']:.3f}  centroid {v['centroid_shift_rel']:.3f}")
    print("\nmost moved words:", ", ".join(f"{w}({k})" for w, k, _ in rep["top_words"][:15]))
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(rep, f, indent=2)
    print(f"[saved] {a.out}")


if __name__ == "__main__":
    main()
