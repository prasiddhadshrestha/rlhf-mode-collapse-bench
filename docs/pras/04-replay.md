# 04: 70/30 Style & Math Replay (`src/stylebench/train/replay.py`)

**Status:** `UNDERSTOOD`

## Mental Model
In `v0.1.0`, training the model *only* on writing-style examples made it rusty at math (`8/8 -> 6/8`). `replay.py` mixes **`70%` writing-style pairs** with **`30%` brand-new math word problems** so the model keeps its reasoning sharp while updating its style, and checks that none of the `30%` practice problems appear in the `50`-question final math test.
