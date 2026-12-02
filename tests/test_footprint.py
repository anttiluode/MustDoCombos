"""CPU check of combo4's analysis on a planted world: the post-trained J-space is the
base one plus a shared shift of the register words (a kind-level X) plus small noise.
The analysis must report kept coordinates, a coarse footprint, and register on top."""
import json, os, subprocess, sys, tempfile
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
import numpy as np
from common import DEFAULT_PROJECTOR, add_projector_to_path, kind_of
from combo4_footprint import REGISTER

PROJ = os.environ.get("PROJECTOR", DEFAULT_PROJECTOR)
add_projector_to_path(PROJ)
from words import load_bank  # noqa: E402


def test():
    rng = np.random.default_rng(0)
    bank = load_bank()
    words = bank + [w for w in REGISTER if w not in set(bank)]
    kinds = kind_of()
    for w in REGISTER:
        kinds.setdefault(w, "register")
    d = 64
    cent = {k: rng.normal(size=d) for k in set(kinds.values())}
    Vb = np.array([0.6 * cent.get(kinds.get(w), np.zeros(d)) + rng.normal(size=d) for w in words])
    shift = rng.normal(size=d) * 1.5
    Vp = Vb + 0.1 * rng.normal(size=Vb.shape)
    reg = np.array([kinds.get(w) == "register" for w in words])
    Vp[reg] += shift
    with tempfile.TemporaryDirectory() as tmp:
        run = os.path.join(tmp, "run"); os.makedirs(run)
        json.dump(dict(model="Qwen/Qwen3-1.7B", depth=13 / 15), open(os.path.join(run, "jspace.json"), "w"))
        cache = os.path.join(tmp, "c.npz")
        np.savez(cache, base_words=np.array(words), base_V=Vb, post_words=np.array(words), post_V=Vp)
        out = os.path.join(tmp, "fp.json")
        r = subprocess.run([sys.executable, "combo4_footprint.py", "--run", run, "--projector", PROJ,
                            "--cache", cache, "--out", out], cwd=HERE, capture_output=True, text=True)
        print(r.stdout[-1800:], r.stderr[-1500:])
        rep = json.load(open(out))
    assert rep["identity_cos"]["mean"] > 0.8
    assert next(iter(rep["kinds"])) == "register", list(rep["kinds"])[:3]
    assert rep["kind_share_footprint"] > rep["kind_share_footprint_shuffled_labels"] + 0.1
    print("OK")


if __name__ == "__main__":
    test()
