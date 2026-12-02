"""Shared pieces for the MustDoCombos scripts.

Everything here reads the runs that PlatonicDreamProjector already produced on
Antti's 3060 (runs/qwen17: Qwen3-1.7B J-space at layer 23 + SDXL block vectors
for the same 387 drawable nouns). Point --run at that folder.

The GPU scripts also import the projector's own modules (SDXL loading, the
block-wise steer, the J-lens taps), so nothing is re-implemented twice; --projector
points at that repo (default: the sibling folder ../PlatonicDreamProjector).
"""

import os
import sys

import numpy as np

DEFAULT_PROJECTOR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "PlatonicDreamProjector")
DEFAULT_RUN = os.path.join(DEFAULT_PROJECTOR, "runs", "qwen17")
BLOCKS = ["enc1_word", "enc1_eot", "enc2_word", "enc2_eot", "pooled"]

# 19 hand-made kinds over the projector's word bank. A word is in the first
# kind that lists it. 361 of the 387 bank words get a kind; the rest stay
# unlabelled and are left out of the grain tests.
KINDS = {
    "animal": "dog cat horse cow pig sheep goat rabbit mouse rat bear wolf fox deer elephant lion tiger zebra "
              "giraffe monkey gorilla camel kangaroo koala panda whale dolphin shark fish octopus crab lobster "
              "shrimp jellyfish turtle frog snake lizard crocodile dinosaur bird eagle owl parrot penguin duck "
              "goose swan chicken rooster crow pigeon flamingo peacock butterfly bee ant spider beetle snail "
              "worm bat squirrel hedgehog otter seal walrus moose bison",
    "plant": "tree flower rose tulip sunflower daisy lily cactus fern moss grass leaf mushroom vine bush oak pine "
             "palm bamboo",
    "food": "apple banana orange lemon cherry grape strawberry pear peach plum melon pineapple coconut tomato "
            "potato carrot onion garlic pepper corn cabbage lettuce cucumber pumpkin bread cake pie cookie pizza "
            "burger sandwich soup cheese egg butter honey chocolate candy",
    "drink": "coffee tea wine beer milk juice water",
    "sky": "ice snow rain cloud storm thunder lightning fog rainbow sun moon star planet comet galaxy sky",
    "land": "ocean sea lake river stream waterfall pond island beach desert mountain hill valley canyon cave "
            "volcano glacier cliff forest jungle garden meadow field",
    "matter": "rock stone sand mud dust fire smoke flame ash lava crystal diamond gold silver iron copper glass",
    "building": "house cabin castle palace tower church temple bridge road street city village farm barn factory "
                "station airport harbor lighthouse prison school library museum hospital hotel kitchen bedroom "
                "bathroom garage attic basement pyramid windmill ruin",
    "furniture": "table chair bed sofa desk shelf cabinet wardrobe lamp candle mirror window door wall floor roof "
                 "ceiling stairs",
    "device": "clock watch phone computer keyboard television radio camera telescope microscope robot machine engine",
    "vehicle": "wheel car truck bus train tram bicycle motorcycle boat ship submarine yacht canoe airplane "
               "helicopter rocket balloon kite",
    "clothing": "umbrella hat helmet crown mask glove shoe boot sock shirt dress coat jacket scarf belt ring "
                "necklace bracelet bag",
    "kitchen": "basket box bottle cup mug bowl plate spoon fork knife pot pan kettle oven fridge microwave sink bucket",
    "tool": "ladder hammer saw drill axe shovel rope chain key lock wire cable pipe hose brush broom anchor compass",
    "paper": "paint pencil pen paper book newspaper letter map globe flag coin money ticket card envelope gift",
    "music": "drum guitar piano violin trumpet flute harp bell",
    "war": "sword shield bow arrow cannon tank armor",
    "myth": "dragon wizard witch ghost angel demon giant fairy mermaid monster alien",
    "person": "knight king queen soldier sailor pirate baby child boy girl woman man farmer doctor nurse chef "
              "artist dancer musician teacher student priest monk clown",
}


def kind_of():
    k = {}
    for name, ws in KINDS.items():
        for w in ws.split():
            k.setdefault(w, name)
    return k


def load_run(run):
    """Qwen J-space rows V (centred later by the caller) and SDXL block vectors."""
    js = np.load(os.path.join(run, "jspace.npz"), allow_pickle=True)
    words = [str(w) for w in js["words"]]
    V = js["V"].astype(np.float64)
    B = None
    p = os.path.join(run, "sdxl_blocks.npz")
    if os.path.exists(p):
        b = np.load(p)
        B = {bl: b[bl].astype(np.float64) for bl in BLOCKS}
    return words, V, B


def procrustes(X, Y):
    """Centred X [F,dA], Y [F,dB] -> R [dB,dA] (paper Eq. 8)."""
    U, _, Vt = np.linalg.svd(Y.T @ X, full_matrices=False)
    return U @ Vt


def cos(u, v):
    return float(u @ v / (np.linalg.norm(u) * np.linalg.norm(v) + 1e-12))


def kind_centroids(Xc, labels, rows=None):
    """Mean vector of each kind, over `rows` only (e.g. the fit split)."""
    rows = np.arange(len(Xc)) if rows is None else rows
    out = {}
    for k in sorted(set(labels[rows])):
        r = rows[labels[rows] == k]
        out[k] = Xc[r].mean(0)
    return out


def grain_filter(t, cents, beta):
    """Keep the kind, shrink the residue: c(t) + beta * (t - c(t)).

    c(t) is the centroid of the kind whose centroid points most nearly like t
    (decided from the language model alone, no labels for t itself)."""
    names = list(cents)
    M = np.array([cents[n] for n in names])
    Mn = M / (np.linalg.norm(M, axis=1, keepdims=True) + 1e-12)
    j = int(np.argmax(Mn @ t))
    c = M[j]
    return c + beta * (t - c), names[j]


def add_projector_to_path(projector):
    projector = os.path.abspath(projector)
    if not os.path.exists(os.path.join(projector, "sdxl_blocks.py")):
        raise SystemExit(f"PlatonicDreamProjector not found at {projector}; pass --projector")
    if projector not in sys.path:
        sys.path.insert(0, projector)
    return projector
