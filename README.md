# Pixel Memory 🧠: a Hopfield network that repairs damaged pictures

Draw a few 10×10 pictures and the network memorises them. Scribble noise over one, press **Recall**, and watch each pixel flip, one at a time, until the memory comes back. Then find its limits: store too many pictures, or two that look alike, and the memories blend into a **ghost** that is neither.

![GUI](outputs/05_gui_ghost.png)

## Play

Open **`web/index.html`** in any browser. There's no server and nothing to install.

```bash
pip install -r requirements.txt
python hopfield.py    # experiments → outputs/01_capacity.png, 02_repairs.png, metrics.json  (~2 s)
pytest -q             # 5 tests
```

## How it works

100 neurons, one per pixel (+1 on, −1 off), with every pair connected by a weight.

```
learn   (Hebb's rule)  W = (1/N) Σ p pᵀ          neurons that are on together get wired together
recall                 repeat: pick a pixel, set it to sign(Σ W·state), until nothing changes
```

Every flip **lowers the network's energy** (chart ④). Recall is like a ball rolling downhill into the nearest valley, and each stored picture is a valley.

## Results ("training" outputs)

![capacity](outputs/01_capacity.png)

**① Capacity with random pictures** (40 trials each, 15% of pixels damaged)

| Pictures stored | 5 | 8 | 10 | 12 | 14 | 16 | 20 |
|---|---|---|---|---|---|---|---|
| Hebb rule: perfect recall | 100% | 100% | 90% | 80% | 65% | **50%** | 10% |

The textbook capacity is 0.138 × N ≈ **14** for 100 neurons, and my measurements agree: recall starts failing past ~10 and is a coin flip at 16.

**② Real drawings are much worse.** I stored letters one by one: H, T, L, X, O… then **C**.

| Letters stored | H…X (4) | +O (5) | **+C (6)** | +E (7) | +♥ (8) |
|---|---|---|---|---|---|
| Hebb rule | 100% | 93% | **35%** | 25% | 13% |
| Projection rule | 100% | 100% | **98%** | 100% | 100% |

Why does it collapse at **6** pictures, when random ones last to about 14? I measured the overlaps instead of guessing:
* **C shares 90% of its pixels with O** (overlap 0.80).
* On average the letters overlap **3× more** than random pictures do (0.25 vs 0.08).

With Hebb's rule, similar memories add up into a single blended valley. A damaged O and a damaged C *both* roll into the same ghost: an O with C's gap, which is neither letter. The screenshot at the top shows exactly this.

**The fix: the projection (pseudo-inverse) rule**, `W = X (XᵀX)⁻¹ Xᵀ`. It removes the overlap between memories before wiring them in, so O and C stay separate: **all 8 letters are recalled**. With random pictures it was still perfect at 28.
* **The trade-off:** Hebb's rule learns each picture on its own with simple local sums. The projection rule needs a matrix inverse over **all** memories every time one is added, so it's not "local" learning any more. That's fine for 100 pixels; it's also why brains (and the original model) don't work this way.

**③ Damage tolerance** (4 letters, Hebb rule): perfect repair up to **20%** of pixels flipped; 90% at 30%; 53% at 40%. At **50%** a picture is pure noise, so almost nothing can come back.

**④ Energy** fell from −7.8 to −51.4 during one recall, and **never rose** at any of the flips (a test checks this).

![repairs](outputs/02_repairs.png)

**Browser = Python:** the web page re-implements both rules in JavaScript. On the same letters, its weights match NumPy's to within 1 × 10⁻¹⁶, which is floating-point rounding. In the GUI with **H T L X O C** stored, 10 out of 10 damaged O's became ghosts with Hebb's rule, and 10 out of 10 came back perfectly with the projection rule.

## Things I checked or fixed
1. **Why letters failed early.** Measured the pixel overlap between letters rather than assuming, then added the projection rule as a fix.
2. **The repair picture was drawn inverted** (white letters on black). I fixed the colour map so "on" pixels are ink.
3. **The mobile layout overflowed sideways** (the pixel grid wouldn't shrink). Fixed, and checked at 390 px width.
4. **A known Hopfield quirk** the app explains: the network also stores each picture's **exact negative**, so a heavily damaged picture can flip into its inverse. The status message says so when it happens.

## Files

```
web/index.html     the whole app (one file): draw, store, damage, animated recall, both rules
hopfield.py        Hebb + projection rules, recall, energy, letters, experiments, charts
tests/             5 tests (symmetry, repair, energy only goes down, Hebb vs projection, overload)
```

MIT License
