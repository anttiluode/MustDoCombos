@echo off
REM MustDoCombos - run from this folder, with PlatonicDreamProjector cloned next to it
REM (..\PlatonicDreamProjector, with its runs\qwen17 incl. maps.npz).
REM Each step is its own process, so Qwen and SDXL never share the 3060.

python3.13 combo1_grain.py
python3.13 combo5_context.py
python3.13 combo2_grain_film.py
python3.13 combo3_slots.py
python3.13 combo4_footprint.py
