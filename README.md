# MustDoCombos

The combinations with older repos that had to be done after the PlatonicDreamProjector morning (2 Dec 2026).
One was run here on the saved vectors; four are written for the 3060, each with a CPU check.

PerceptionLab / Antti Luode, with Claude (Opus 5.5). Helsinki, 2 December 2026.

> Do not hype. Do not lie. Just show.

## Where this comes from

[PlatonicDreamProjector](https://github.com/anttiluode/PlatonicDreamProjector) reproduced Murphy & Brostow
(arXiv 2611.33304) on a new pair. A rotation fitted on 329 words carries Qwen3-1.7B J-lens vectors into SDXL's
text conditioning, retrieving the right held-out word 93–100% of the time. But a rotated push has only cos
0.34–0.47 with SDXL's own direction, most of its length goes sideways, and the films turned to striped wallpaper.
Later runs showed that object identity switches like a toggle while attributes flow, that a centroid of four
animals is drawn as one prototype, and that in a three-slot scene the shared sentence summary leaks ("male cow")
or a second person appears.

Antti's thought the same day: *there is always a binding factor. A brain is always inside a context. An AI may be
too, if it is engineered right.*

## Combo 1 — which grain crosses between models? (run here: done)

**Lineage:** Rakeisuus (semantic grain), Maatuska (hidden Matryoshka), Theory (iris, sibling average), Sihti (what bleeds out).

Each of 361 bank words is split into its **kind** (centroid of one of 19 hand-made kinds: animal, food,
building, …) and its **residue** (the rest). This is done the same way in Qwen's J-space and in each SDXL block. The
rotation is fitted on 5/6 of the words, and all numbers are on the held-out sixth, over 20 splits. The null is the
same split with random groups of the same sizes, since averaging alone makes any centroid cleaner.
[`combo1_grain.py`](combo1_grain.py) · [results/grain.json](results/grain.json) · [log](results/grain.log)

Held-out cosine with SDXL's own vector after rotation:

| SDXL block | whole word | kind | random-group null | residue | random-group null | residue finds its own word among siblings (chance) |
|---|---|---|---|---|---|---|
| enc1 word | 0.33 | **0.97** | 0.92 | 0.30 | 0.37 | 0.72 (0.05) |
| enc1 end-token | 0.40 | **0.95** | 0.84 | 0.33 | 0.43 | 0.78 (0.05) |
| enc2 word | 0.27 | **0.97** | 0.94 | 0.24 | 0.31 | 0.69 (0.05) |
| enc2 end-token | 0.25 | **0.94** | 0.86 | 0.18 | 0.29 | 0.45 (0.05) |
| pooled | 0.31 | **0.96** | 0.89 | 0.26 | 0.35 | 0.72 (0.05) |

- **The kind crosses almost perfectly, and better than random groups in every block.** The within-kind residue crosses *worse* than a random-group residue.
- **The fine part is not lost.** The rotated residue still picks its own word out of its siblings 45–78% of the time, against 5% chance.
- **The residue is most of a word.** The kind is only 14% of a word's energy in Qwen's J-space, against 14% in SDXL's word blocks and 21–26% in its end-token and pooled blocks. SDXL's sentence summary is the coarser, more "kind" channel, which fits where identity lived in the films and where the woman→man change leaked.
- **This is where the sideways push came from.** About 86% of a rotated push is residue, which lands at cos ≈ 0.3.

**Shrinking the residue before the rotation** means sending *kind + β·residue*, with the kind guessed from Qwen alone (nearest kind centroid, no labels):

| block | β=0 | β=0.25 | β=0.5 | β=0.75 | β=1 (as now) |
|---|---|---|---|---|---|
| enc1 word | 0.24 | 0.33 | **0.36** | 0.35 | 0.33 |
| enc1 end-token | 0.40 | **0.48** | 0.48 | 0.44 | 0.40 |
| enc2 word | 0.24 | 0.31 | **0.31** | 0.29 | 0.27 |
| enc2 end-token | 0.33 | **0.36** | 0.33 | 0.28 | 0.25 |
| pooled | 0.33 | **0.40** | 0.38 | 0.35 | 0.32 |

Blurring the fine grain by half or more gains +0.03 to +0.11, about what ridge regression gained over the rotation,
with nothing fitted. A film step inside one kind (dog→horse) crosses worse (0.15–0.30) than a step across kinds
(0.25–0.41), because a within-kind step is pure residue.

**Reading.** The shared, "Platonic" part between the two models is mostly the coarse level of the concept tree. The
fine level is largely each model's own. In Theory's Bridge run a label-free grain knob failed as a *repair inside* one
model. Here a concept-tree grain knob helps as a *filter on the bus between* models.

**Limits.** These are cosines on 387 concrete nouns with hand-made kinds, one model pair and one layer, not images.
Combo 2 is the image test.

## Combo 2 — the grain iris on the film (3060, ~6 min)

[`combo2_grain_film.py`](combo2_grain_film.py) renders the morning's wallpaper path dog → coffee → beetle → goat
at β = 1, 0.5 and 0.25 on the same seed. The push *length* is kept from the unfiltered path, so β only turns the
push toward the kind; it never makes it weaker. β = 1 is exactly `dream.py`. Only the frames that cross kinds change
direction (frames 2–5, dog→coffee→beetle), and those are the frames that went striped.
Output: `runs/grainfilm_*/grid.jpg`, one row per β.

**Prediction:** fewer striped frames at β ≤ 0.5, coffee and beetle staying photographic. The cost could be that
in-between frames become a generic "drink" or "animal".

### Result (3060, seed 7, procrustes map) — [grid](runs/grainfilm_dog_coffee_beetle_goat_procrustes_s7_142728/grid.jpg)

![grain film](runs/grainfilm_dog_coffee_beetle_goat_procrustes_s7_142728/grid.jpg)

Rows from top: β = 1, 0.5, 0.25. As planned, frames 0–1 and 6–9 are pixel-identical across rows (no kind crossing there).

| frame | β = 1 (dream.py) | β = 0.5 | β = 0.25 |
|---|---|---|---|
| 2 (⅔ dog→coffee) | beige stripes | plaid with faint objects | **the dog still there**, on a plaid floor |
| 3 (coffee) | rows of beans as wallpaper | shelves of jars | **one cup of coffee** on a checked cloth |
| 4 (⅓ coffee→beetle) | tiled collage | shelves of jars | **a cup and saucer** |
| 5 (⅔ coffee→beetle) | beetles on pink wallpaper | plaid | plaid with a glass |

- **Turning the push toward the kind turned "coffee" from stuff into a thing.** At β = 1 coffee is granular stuff (beans in rows); at β = 0.25 it is one cup. The residue of "coffee" was the beans; its kind ("drink") is drawn as a vessel. This is the morning's thing/stuff reading, controlled by one knob.
- **The stripes did not vanish; they moved into the background as checked cloth.** The wallpaper is partly the residue and partly something else. One seed, one path: an observation, not a statistic.
- Frame 5 lost its beetles at β ≤ 0.5: the push there points to "drink"-kind still, so the beetle arrives only at frame 6.

## Combo 3 — the capacity knee (3060, ~15 min)

**Lineage:** Wutz, Zazio & Weisz 2020 (parietal alpha bursts individuate up to about 4 objects, then fall back to
the ensemble); scene.py; TuftSheet (local contexts under one sheet).

[`combo3_slots.py`](combo3_slots.py) runs N = 1, 2, 3, 4, 6, 8 animals over 4 seeds in three arms:

- **native:** the animals typed as text;
- **slots:** "a photo of a dog, a dog, …", with each dog-slot pushed by its own rotated Qwen step, plus one summary push;
- **rank1:** one noun slot pushed to the J-space centroid of the N animals, at full length.

CLIP ViT-L/14 scores recall@N over a 24-animal pool (chance N/24).

**Predictions:** native and slots both fall off after N ≈ 4; slots tracks native up to the knee; rank1 stays near
one animal at every N. A knee in the generator would be the same capacity curve as the parietal result, in a
machine. No knee would be a result too: it would mean the generator's limit is elsewhere.

### Result (3060, ridge map, 4 seeds) — sheets: [native](runs/slots_ridge_144051/sheet_native.jpg) · [slots](runs/slots_ridge_144051/sheet_slots.jpg) · [rank1](runs/slots_ridge_144051/sheet_rank1.jpg)

**The CLIP score could not tell the arms apart, and the pictures can.** recall@N (CLIP, chance N/24):

| N | 1 | 2 | 3 | 4 | 6 | 8 |
|---|---|---|---|---|---|---|
| native | 1.00 | 1.00 | 0.67 | 0.62 | 0.67 | 0.53 |
| slots | 1.00 | 0.62 | 0.58 | 0.50 | 0.50 | 0.53 |
| rank1 | 1.00 | 0.62 | 0.50 | 0.44 | 0.50 | 0.50 |

A single hybrid animal (a tiger-owl) makes CLIP name two animals, so recall rewards chimeras. Counting the separate animals by eye in each image (4 seeds):

| N | 1 | 2 | 3 | 4 | 6 | 8 |
|---|---|---|---|---|---|---|
| native | 1,1,1,1 | 2,2,2,2 | 3,3,3,2 | 4,4,4,~5 | grids of many, or 4–6 | grids of many, or 5–7 |
| slots | 1,1,1,1 | 2,2,2,1 | 2,2,2,1 | 1,1,2,1 | 1,1,1,1 | 1,1,1,1 |
| rank1 | 1,1,1,1 | 1,1,1,1 | 1,1,1,1 | 1,1,1,1 | 1,1,1,1 | 1,1,1,1 |

- **native** individuates up to about 4. Above that SDXL changes strategy: it switches to *grids of cartoon tiles*, an ensemble layout rather than a crowd.
- **rank1** is always one creature, and often a chimera: a lion-sheep at N=2, a tiger-owl at N=3, a rabbit-tiger at N=4. The centroid of a set is one prototype. Prediction held.
- **slots** holds at most **2** separate animals and collapses to one by N = 4–6. Its failures are *binding* errors: at N=4 a **cat with a turtle's shell** (targets cat, tiger, owl, turtle), at N=6 an elephant-horse. The features arrive but attach to the wrong body. In human vision this is called an illusory conjunction (Treisman), and it happens when too many objects compete for attention.

**Reading, joined to combo 1.** What crosses from Qwen into SDXL is mostly the *kind* (cos ≈ 0.95). What would keep four animals apart is each slot's *identity*, and identity is the residue, which crosses at ≈ 0.3. So the steered slots carry kind well and identity weakly. The one summary push points to the centroid of the set, the same rank-1 kind as the rank1 arm. The summary wins, and with more slots the weak identities fuse into one body. **The cross-model bus behaves like a capacity-limited ensemble channel: it carries the scene and the kind, and loses the individuals first.** The knee for the steered bus sits at about 2. SDXL's own (native) capacity is about 4.

Limits: 4 seeds, counted by eye, one map. A proper count needs an object detector, not CLIP recall.

## Combo 4 — Jalanjälki's footprint, with a null (3060, ~10 min)

**Correction found while building this.** The projector's `runs/qwen17` used `Qwen/Qwen3-1.7B`. That is the
*post-trained* model; the base is `Qwen/Qwen3-1.7B-Base`. The projector README says the opposite. So this
morning's Qwen→SDXL rotation came from a post-trained model, which the paper only touched through persona vectors.

[`combo4_footprint.py`](combo4_footprint.py) computes the base J on the same 64 WikiText windows and reuses the
post-trained J already in `runs/qwen17`. It covers the noun bank plus about 50 "register" words (refusal, sorry,
unethical, assistant…) and reports:

- whether post-training kept the coordinates: cosine with no map, and a held-out Procrustes fit;
- the footprint F = v_post − c·v_base;
- the **kind share of the footprint**: is X a move of whole kinds or of single words?
- which kind moved most, and where the register kind moved to.

**Predictions:** coordinates nearly kept (cos > 0.8 with no map); the footprint coarser than the words themselves;
the register kind moves most. That would be Oct 6's "judgement / refusal / distrust" cluster, seen as a kind-level
shift.

### Result (run on the 3060, 2 Dec 2026) — [results/footprint.json](results/footprint.json)

| prediction | measured | |
|---|---|---|
| coordinates kept | cos(v_base, v_post) with **no map**: mean **0.986**, min 0.957 | held |
| footprint coarser than the words | kind share of the footprint **0.109**, below the words' own 0.142 (shuffled-label null 0.047) | **failed** |
| register moves most | register first, but barely: 0.177 relative footprint against 0.155–0.171 for every other kind | held, weakly |

- **Post-training is a small, mostly per-word edit.** The footprint is 16.6% of a word's norm, with a global scale of 0.97. It has some kind structure (0.109 against a 0.047 null), but less than the words themselves. X is not a move of whole kinds.
- **The words that moved most are the assistant's own voice.** In order: *sorry* (0.29, the largest of every word measured), *certainly*, *forbidden*, *assistant*, *worrying*, *unsure*, *consult*, *unable*, *unwilling*. This is Oct 6's refusal/hedging cluster, found again by a different method. *Safety* and *privacy* are among the **least** moved words of all (0.138–0.139). Post-training changed how the model hedges and apologises, not the words that name the topics.
- **A lesson for the rotation itself.** A Procrustes rotation fitted on half the words gives a held-out cosine of only 0.33, where the plain identity gives 0.986. With about 200 fitting words in 2048 dimensions, a fitted rotation can only act on a span of at most about 200 dimensions and throws the rest away. The same limit applies to the Qwen→SDXL maps, which are fitted on 329 words (at most 328 dimensions). For two models from the same initialisation, identity is the right null. The register centroid's shift points nowhere readable: its nearest bank words (kettle, bamboo, sand) are at cos ≤ 0.09.

## Combo 5 — context, the binding factor (3060, ~2 min)

[`combo5_context.py`](combo5_context.py) reads 63 words inside eight scenes (neutral, farm, sea, kitchen, battle,
fairy tale, city, space) at Qwen's layer 23. Each state is read through Qwen's own J-space, giving one number per
bank word. It compares three kinds of change:

- **context:** the same word in a scene, against the neutral sentence;
- **sibling:** the word swapped for one of the same kind;
- **cross:** the word swapped for one of another kind.

For each it reports the **kind share**: how much of the change is "every word of a kind moving together"
(random ≈ 0.05). It also reports which kinds each scene lifts, and whether the word still wins its own readout
inside the scene.

**Prediction:** kind share context > cross > sibling, with context well above chance.

If context acts mostly on the kind channel, the pieces fit together:

- the context is the part that crosses between models (combo 1, cos ≈ 0.95);
- the objects are addressed slots (scene.py, combo 3);
- the fine residues stay with each model (combo 1, cos ≈ 0.3).

That gives the outside matrix from this morning a concrete shape: **a shared matrix that holds the scene in kind
coordinates, addressed slots for the things in it, and each frozen model keeping its own residues.**

### Result (3060) — [results/context.json](results/context.json)

| change | kind share |
|---|---|
| **context** (scene vs neutral, same word) | **0.27** |
| cross (word swapped across kinds) | 0.29 |
| sibling (word swapped within a kind) | 0.18 |
| random change | 0.05 |

- **Context acts on the kind channel, about five times chance, as strongly as swapping the word for one of another kind.** The predicted order context > cross did not hold: context ≈ cross, and both are above sibling.
- **Each scene lifts the kinds it should:**

  | scene | most-lifted kinds |
  |---|---|
  | kitchen | kitchen, furniture, food |
  | battle | war, matter |
  | fairy tale | myth |
  | space | sky, vehicle |
  | sea | land, vehicle, myth |
  | farm | plant, animal |
  | city | plant, music, person (the weakest fit) |

  None of this was given to the model; it is read straight from Qwen's own J-space.
- **The object survives the context.** Inside a scene the word still wins its own readout 84–92% of the time, against 98% in the neutral sentence. Context costs a few points of identity and moves the kind.

So the first piece of the outside matrix has evidence behind it: in Qwen, context lives mostly in the coarse kind
coordinates, the part combo 1 found crosses to SDXL at cos ≈ 0.95, while the word keeps its identity. One model,
one layer, eight hand-written scenes.

## Where this points: the mathematical version

A mathematical problem is also a persistent context with addressed objects inside it. The constraints are the
scene; the variables, terms and lemmas are the slots. A good transformation changes one slot while the relations
that must stay true hold. That is the scene.py binding test (cow → horse while the woman and the farm hold) in
another medium. Coloring and ProofSearchExperiments already have exact checkers that could act as the context's
judge.

Antti's image: light shining on a wall *is* an equation; change the context (the light, the wall) and you see the
equation change. In these terms, the context lives in the shared coarse channel and the equation is what it casts on
the addressed slots. That is a picture, not a result. Combo 5 is the first measurement that can say whether context
really lives in the coarse channel.

## Run (Windows, RTX 3060)

Clone this repo next to `PlatonicDreamProjector`, whose `runs\qwen17` must contain `jspace.npz`,
`sdxl_blocks.npz` and `maps.npz`. Then run:

```
python3.13 combo1_grain.py          REM CPU, seconds (already in results/)
python3.13 combo5_context.py        REM Qwen3-1.7B, ~2 min
python3.13 combo2_grain_film.py     REM SDXL, ~6 min
python3.13 combo3_slots.py          REM SDXL + CLIP, ~15 min (downloads CLIP ViT-L/14, ~1.7 GB)
python3.13 combo4_footprint.py      REM Qwen3-1.7B-Base J (~9 min) + post-trained readout
```

or `run_all.bat`. Every script takes `--run` and `--projector` if the folders are elsewhere; the GPU scripts take
`--dry` to print the plan only.

## Checks (CPU, no downloads)

- `tests/test_slots.py`: each slot's push lands only on its own tokens; the summary push only on end-token/padding and pooled; the prefix is never touched.
- `tests/test_footprint.py`: on a planted world (register words shifted together), the analysis reports kept coordinates, a coarse footprint, and register on top.
- `tests/test_context.py`: the analysis finds a planted kind-level context shift and not a word-level one; reading states under left padding matches reading them one by one on a tiny random Qwen3.
- `combo2_grain_film.py --dry` was run on the real vectors with a stand-in map; only frames 2–5 change direction.

Not done here: no SDXL, CLIP or Qwen run. This machine cannot reach Hugging Face. Combos 2–5 have not produced a
real result yet.
