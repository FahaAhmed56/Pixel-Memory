"""Hopfield network: a memory that repairs damaged pictures.

Every pixel is a neuron that is +1 (on) or -1 (off), and every pair of neurons has a
weight. "Learning" one picture is a single line of maths (Hebb's rule: neurons that
are on together get wired together). "Remembering" means letting each neuron flip
to agree with its neighbours until nothing changes, which slides the picture
downhill in "energy" to the nearest stored memory.

    python hopfield.py   →  outputs/*.png + outputs/metrics.json
"""
import json
from pathlib import Path

import numpy as np

SIZE = 10
N = SIZE * SIZE


def train(patterns, rule="hebb"):
    """Learn the weights from the stored pictures.

    hebb       W = (1/N) Σ p pᵀ. Simple and local, but similar pictures (O and C)
               interfere and blend into one "ghost" memory.
    projection W = X (XᵀX)⁻¹ Xᵀ (pseudo-inverse rule). Subtracts the overlap between
               memories first, so similar pictures stay separate.
    Both have no self-connections (zero diagonal).
    """
    P = np.asarray(patterns, float).reshape(len(patterns), -1)
    if rule == "hebb":
        W = P.T @ P / P.shape[1]
    elif rule == "projection":
        X = P.T                                            # N × k
        W = X @ np.linalg.pinv(X.T @ X) @ X.T
    else:
        raise ValueError(rule)
    np.fill_diagonal(W, 0)
    return W


def energy(W, s):
    return float(-0.5 * s @ W @ s)


def recall(W, s, max_sweeps=50, seed=0, history=False):
    """Asynchronous updates in random order until a full sweep changes nothing."""
    rng = np.random.default_rng(seed)
    s = np.array(s, float).ravel().copy()
    frames = [s.copy()]
    for _ in range(max_sweeps):
        changed = 0
        for i in rng.permutation(len(s)):
            new = 1.0 if W[i] @ s >= 0 else -1.0
            if new != s[i]:
                s[i] = new; changed += 1
                if history: frames.append(s.copy())
        if not changed:
            break
    return (s, frames) if history else s


def corrupt(p, frac, rng):
    s = np.array(p, float).ravel().copy()
    idx = rng.choice(len(s), int(round(frac * len(s))), replace=False)
    s[idx] *= -1
    return s


def overlap(a, b):
    """1 = identical, 0 = unrelated, -1 = exact negative."""
    return float(np.mean(np.ravel(a) * np.ravel(b)))


LETTERS = {  # hand-drawn 10×10 shapes (# = on)
    "H": ["#........#"] * 4 + ["##########"] * 2 + ["#........#"] * 4,
    "T": ["##########"] * 2 + ["....##...."] * 8,
    "L": ["##........"] * 8 + ["##########"] * 2,
    "X": ["#........#", ".#......#.", "..#....#..", "...#..#...", "....##....",
          "....##....", "...#..#...", "..#....#..", ".#......#.", "#........#"],
    "O": ["..######..", ".#......#.", "#........#", "#........#", "#........#",
          "#........#", "#........#", "#........#", ".#......#.", "..######.."],
    "C": ["..#######.", ".#........", "#.........", "#.........", "#.........",
          "#.........", "#.........", "#.........", ".#........", "..#######."],
    "E": ["##########", "##........", "##........", "##........", "########..",
          "########..", "##........", "##........", "##........", "##########"],
    "♥": ["..##..##..", ".########.", "##########", "##########", "##########",
          ".########.", "..######..", "...####...", "....##....", ".........."],
}


def letter(ch):
    return np.array([[1.0 if c == "#" else -1.0 for c in row] for row in LETTERS[ch]]).ravel()


def random_patterns(k, rng):
    return rng.choice([-1.0, 1.0], size=(k, N))


if __name__ == "__main__":
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    OUT = Path(__file__).parent / "outputs"
    OUT.mkdir(exist_ok=True)
    plt.rcParams.update({"figure.facecolor": "#fbf9f5", "axes.grid": True, "grid.color": "#efe9df", "axes.edgecolor": "#e2dacd",
                         "axes.titleweight": "bold", "legend.frameon": False, "savefig.dpi": 160})
    rng = np.random.default_rng(0)
    TRIALS, NOISE = 40, 0.15

    # 1) Capacity: store k random pictures, damage one by 15 %, can it come back?
    ks = list(range(1, 31))
    perfect, mean_ov = [], []
    for k in ks:
        ok, ov = 0, []
        for t in range(TRIALS):
            P = random_patterns(k, rng)
            W = train(P)
            j = rng.integers(k)
            out = recall(W, corrupt(P[j], NOISE, rng), seed=t)
            ok += overlap(out, P[j]) == 1.0; ov.append(overlap(out, P[j]))
        perfect.append(ok / TRIALS); mean_ov.append(float(np.mean(ov)))
    cap50 = next((k for k, p in zip(ks, perfect) if p < 0.5), None)

    # 2) Same test with real drawings (letters are similar to each other, unlike random noise)
    order = list(LETTERS)
    letter_perfect, letter_proj = [], []
    for k in range(1, len(order) + 1):
        P = np.stack([letter(c) for c in order[:k]])
        for rule, out in (("hebb", letter_perfect), ("projection", letter_proj)):
            W = train(P, rule)
            ok = 0
            for t in range(TRIALS):
                j = t % k
                ok += overlap(recall(W, corrupt(P[j], NOISE, np.random.default_rng(1000 + t)), seed=t), P[j]) == 1.0
            out.append(ok / TRIALS)
    proj_random = []
    for k in ks:
        ok = 0
        for t in range(TRIALS):
            P = random_patterns(k, rng); W = train(P, "projection"); j = rng.integers(k)
            ok += overlap(recall(W, corrupt(P[j], NOISE, rng), seed=t), P[j]) == 1.0
        proj_random.append(ok / TRIALS)

    # 3) Noise: 4 letters stored, how much damage can it repair?
    P4 = np.stack([letter(c) for c in "HTLO"]); W4 = train(P4)
    noises = np.arange(0, 0.55, 0.05)
    noise_ok = []
    for f in noises:
        ok = sum(overlap(recall(W4, corrupt(P4[t % 4], f, rng), seed=t), P4[t % 4]) == 1.0 for t in range(TRIALS))
        noise_ok.append(ok / TRIALS)

    # 4) Energy never goes up during recall
    damaged = corrupt(P4[0], 0.3, np.random.default_rng(5))
    _, frames = recall(W4, damaged, seed=1, history=True)
    energies = [energy(W4, f) for f in frames]

    fig, ax = plt.subplots(1, 4, figsize=(21, 4.4))
    ax[0].plot(ks, [100 * p for p in perfect], "-o", color="#7c3aed", lw=2.2, ms=4, label="Hebb rule")
    ax[0].plot(ks, [100 * p for p in proj_random], "-o", color="#10b981", lw=2.2, ms=4, label="projection rule")
    ax[0].axvline(0.138 * N, color="#a1998b", ls=":"); ax[0].text(0.138 * N + 1.2, 78, "Hebb theory:\n0.138 × 100\n≈ 14", fontsize=8.5, color="#6b6458")
    ax[0].set(title="① Random pictures: how many fit in 100 neurons?", xlabel="pictures stored", ylabel="perfect recall from 15 % damage (%)", ylim=(-3, 103))
    ax[0].legend(fontsize=9, loc="lower left")
    lx = range(1, len(order) + 1)
    ax[1].plot(lx, [100 * p for p in letter_perfect], "-s", color="#7c3aed", lw=2.2, ms=6, label="Hebb rule")
    ax[1].plot(lx, [100 * p for p in letter_proj], "-s", color="#10b981", lw=2.2, ms=6, label="projection rule")
    ax[1].set_xticks(list(lx), [f"+{c}" for c in order])
    ax[1].annotate("C looks 90 % like O:\nHebb blends them", xy=(6, 100 * letter_perfect[5]), xytext=(2.2, 25), fontsize=8.5, color="#6b6458",
                   arrowprops=dict(arrowstyle="->", color="#a1998b"))
    ax[1].set(title="② Real drawings (letters added one by one)", xlabel="letters stored", ylabel="perfect recall from 15 % damage (%)", ylim=(-3, 103))
    ax[1].legend(fontsize=9, loc="lower left")
    ax = [ax[0], ax[2], ax[3], ax[1]]
    ax[1].plot(noises * 100, [100 * p for p in noise_ok], "-o", color="#0ea5e9", lw=2.2)
    ax[1].set(title="③ How much damage can it repair? (4 letters stored)", xlabel="pixels flipped (%)", ylabel="perfect recall (%)", ylim=(-3, 103))
    ax[2].plot(energies, color="#10b981", lw=2.2)
    ax[2].set(title="④ Energy only goes downhill during recall", xlabel="pixel flips", ylabel="network energy")
    fig.tight_layout(); fig.savefig(OUT / "01_capacity.png", bbox_inches="tight")

    # Picture strip: damaged → repaired, for each stored letter
    from matplotlib.colors import ListedColormap
    INK = ListedColormap(["#f3efe7", "#4c1d95"])          # off = paper, on = ink
    fig, axes = plt.subplots(3, 4, figsize=(8, 6.4))
    for c, j in enumerate(range(4)):
        d = corrupt(P4[j], 0.25, np.random.default_rng(10 + j)); r = recall(W4, d, seed=j)
        for row, (img, name) in enumerate([(P4[j], "stored"), (d, "25 % damaged"), (r, "recalled ✓" if overlap(r, P4[j]) == 1 else "recalled ✗")]):
            a = axes[row, c]; a.imshow(img.reshape(SIZE, SIZE), cmap=INK, vmin=-1, vmax=1)
            a.set_xticks([]); a.set_yticks([]); a.grid(False)
            if c == 0: a.set_ylabel(name.split(" ✓")[0].split(" ✗")[0], fontsize=10)
            if row == 2: a.set_title(name.split(" ")[-1], fontsize=12, color="#10b981" if "✓" in name else "#ef4444")
    fig.suptitle("Damaged letters repaired by the network", fontweight="bold")
    fig.tight_layout(); fig.savefig(OUT / "02_repairs.png", bbox_inches="tight")

    report = {"neurons": N, "trials": TRIALS, "noise": NOISE, "random_perfect": dict(zip(ks, perfect)), "random_overlap": dict(zip(ks, mean_ov)),
              "first_k_below_50pct": cap50, "letters_order": "".join(order), "letter_perfect_hebb": letter_perfect, "letter_perfect_projection": letter_proj, "random_perfect_projection": dict(zip(ks, proj_random)),
              "noise_levels": noises.round(2).tolist(), "noise_perfect": noise_ok, "energy_start_end": [energies[0], energies[-1]]}
    (OUT / "metrics.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print("random perfect:", {k: p for k, p in zip(ks, perfect) if k in (1, 5, 8, 10, 12, 14, 16, 20, 25, 30)})
    print("first k with <50% perfect recall:", cap50)
    print("letters", "".join(order), "hebb", [round(x, 2) for x in letter_perfect], "projection", [round(x, 2) for x in letter_proj])
    print("random projection:", {k: p for k, p in zip(ks, proj_random) if k in (5, 10, 14, 16, 20, 25, 30)})
    print("noise", dict(zip(noises.round(2).tolist(), noise_ok)))
    print("energy", energies[0], "→", energies[-1], "monotonic:", all(b <= a + 1e-9 for a, b in zip(energies, energies[1:])))
