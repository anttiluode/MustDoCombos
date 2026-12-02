"""CPU check of combo5: (1) the analysis finds a planted kind-level context shift and
not a planted word-level one; (2) read_states returns the last real token's state
under left padding, on a tiny random Qwen3 with a fake word tokenizer."""
import os, sys
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
import numpy as np
import torch
from combo5_context import analyse, kind_share, read_states


def test_analysis():
    rng = np.random.default_rng(0)
    kinds = ["a"] * 30 + ["b"] * 30 + ["c"] * 30
    words = [f"w{i}" for i in range(90)]
    labels = np.array(kinds); rows = np.ones(90, bool)
    wi = {w: i for i, w in enumerate(words)}
    targets = words[::6]
    base = {t: rng.normal(size=90) + 5 * (np.arange(90) == wi[t]) for t in targets}
    kshift = {"x": np.where(labels == "a", 2.0, 0.0), "y": np.where(labels == "c", 2.0, 0.0)}
    R = {"neutral": {t: base[t] for t in targets}}
    for s in ("x", "y"):
        R[s] = {t: base[t] + kshift[s] + 0.3 * rng.normal(size=90) for t in targets}
    rep = analyse(R, words, targets, ["neutral", "x", "y"], labels, rows, wi)
    ks = rep["kind_share"]
    print(ks, rep["scene_lifts_kinds"], rep["word_wins_own_readout"])
    assert ks["context"]["mean"] > 0.5 > ks["sibling"]["mean"]
    assert rep["scene_lifts_kinds"]["x"][0][0] == "a" and rep["scene_lifts_kinds"]["y"][0][0] == "c"
    assert min(rep["word_wins_own_readout"].values()) > 0.8


class FakeTok:
    def __init__(self): self.v = {}
    def __call__(self, texts, return_tensors="pt", padding=True):
        seqs = [[self.v.setdefault(w, len(self.v) + 1) % 290 + 5 for w in t.split()] for t in texts]
        n = max(map(len, seqs))
        ids = torch.tensor([[0] * (n - len(s)) + s for s in seqs])
        mask = torch.tensor([[0] * (n - len(s)) + [1] * len(s) for s in seqs])
        return {"input_ids": ids, "attention_mask": mask}


def test_read():
    from transformers import Qwen3Config, Qwen3ForCausalLM
    torch.manual_seed(0)
    cfg = Qwen3Config(vocab_size=300, hidden_size=32, intermediate_size=64, num_hidden_layers=4,
                      num_attention_heads=4, num_key_value_heads=2, head_dim=8, max_position_embeddings=64)
    m = Qwen3ForCausalLM(cfg).eval()
    tok = FakeTok()
    P = ["this is a dog", "on the farm there was a big dog"]
    both = read_states(m, tok, P, 2, "cpu", batch=2)
    alone = np.concatenate([read_states(m, tok, [p], 2, "cpu") for p in P])
    err = np.abs(both - alone).max()
    print("left-padding max diff", err)
    assert err < 1e-4


if __name__ == "__main__":
    test_analysis(); test_read(); print("OK")
