"""CPU check of combo3's conditioning: each slot's push lands only on that slot's
tokens, the summary push only on the end-token/padding and pooled parts, and the
prefix "a photo of" is never touched. Uses a word-level fake tokenizer, no downloads."""
import os, sys
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
import numpy as np
import torch
from common import DEFAULT_PROJECTOR, add_projector_to_path
from combo3_slots import slot_condition, template, WORD_BLOCKS

add_projector_to_path(os.environ.get("PROJECTOR", DEFAULT_PROJECTOR))
from scene import slot_positions  # noqa: E402


class FakeTok:
    def __call__(self, text, add_special_tokens=True):
        ids = [hash(w) % 1000 for w in text.replace(",", " ,").split()]
        class R: pass
        r = R(); r.input_ids = ([0] + ids + [1]) if add_special_tokens else ids
        return r


def test():
    tok = FakeTok()
    n = 4
    tmpl = template(n)
    prompt = tmpl.format(*(["dog"] * n))
    slots = slot_positions(tok, tmpl, ["dog"] * n)
    toks = ["<bos>"] + prompt.replace(",", " ,").split()
    assert all(toks[s[0]] == "dog" for s in slots), (slots, toks)
    eot = len(tok(prompt).input_ids) - 1
    rng = np.random.default_rng(0)
    dLM, maps = 8, {}
    for bl, d in (("enc1_word", 768), ("enc2_word", 1280), ("enc1_eot", 768), ("enc2_eot", 1280), ("pooled", 1280)):
        maps[f"ridge_{bl}"] = rng.normal(size=(d, dLM)); maps[f"m_{bl}"] = 1.0
    E0, P0 = torch.zeros(77, 2048, dtype=torch.float64), torch.zeros(1280, dtype=torch.float64)
    dl = [rng.normal(size=dLM) for _ in range(n)]
    E, P = slot_condition(E0, P0, slots, eot, dl, maps, "ridge", 1.5, ref=1.0)
    changed = sorted(set(torch.nonzero(E.abs().sum(1)).flatten().tolist()))
    expect = sorted({p for s in slots for p in s} | set(range(eot, 77)))
    assert changed == expect, (changed, expect)
    assert P.norm() > 0
    # slot k's word-block change is along its own mapped direction
    for k in range(n):
        d = maps["ridge_enc1_word"] @ dl[k]
        got = E[slots[k][0], :768].numpy()
        assert abs(got @ d / np.linalg.norm(got) / np.linalg.norm(d) - 1) < 1e-9
    print("slots", slots, "eot", eot, "OK")


if __name__ == "__main__":
    test()
