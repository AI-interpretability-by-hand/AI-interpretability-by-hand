"""Mechanistic interpretability · 机制可解释性选题
python mechanisms.py M1   # or M2, M3, all
https://representation-engineering.chris02.chatgpt.site/#M1
All examples use constructed inputs and Python's standard library.
"""
import argparse


def M1():
    # M1 · Which patch tells two circuits apart?

    from itertools import product

    def paths(x, m):
        return (max(x, m), 0), (x, (1 - x) * m)

    def change(pair, donor):
        a, b = pair
        return (donor[0] + b) - (a + b)

    for x, m in product((0, 1), repeat=2):
        A, B = paths(x, m)
        assert sum(A) == sum(B) == int(x or m)
        dA, dB = paths(0, 0)
        ia, ib = change(A, dA), change(B, dB)
        print(x, m, ia, ib)
        assert (ia != ib) == ((x, m) == (0, 1))


def M2():
    # M2 · When does a backup head take over?

    def run(dynamic, drop_a=False, drop_b=False, replay=None):
        a = 0 if drop_a else 3
        b = 2 if (not dynamic or a == 0) else 0
        if replay is not None:
            b = replay
        if drop_b:
            b = 0
        gap = a + b if dynamic else min(3, a + b)
        return gap, b

    for dynamic in (False, True):
        scores = [run(dynamic, i, j)[0]
                  for i, j in [(0,0), (1,0), (0,1), (1,1)]]
        clean, no_a, no_b, neither = scores
        interaction = (no_a - neither) - (clean - no_b)
        b0 = run(dynamic)[1]
        frozen = run(dynamic, drop_a=True, replay=b0)[0]
        repair = no_a - frozen
        assert scores == [3, 2, 3, 0]
        assert interaction == 2
        assert repair == (2 if dynamic else 0)
        print(dynamic, scores, interaction, b0, frozen, repair)

    # False [3, 2, 3, 0] 2 2 2 0
    # True [3, 2, 3, 0] 2 0 0 2


def M3():
    # M3 · Do three directions for green take the same path?

    from math import exp, log1p

    def loss(m):
        return log1p(exp(-m))

    def pair(v):
        return loss(v) - loss(0), loss(-v) - loss(0)

    writes = {"N": (1, 1, 0), "F": (1, -1, 0), "Q": (1, 0, 1)}
    for name, (target, code, plant) in writes.items():
        assert target**2 + code**2 + plant**2 == 2
        plus, minus = pair(code)
        print(name, target, f"{plus:+.3f} {minus:+.3f}",
              f"{(plus+minus)/2:.3f} {sum(pair(plant))/2:.3f}")


if __name__ == "__main__":
    labs = {"M1": M1, "M2": M2, "M3": M3}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lab", choices=[*labs, "all"], nargs="?", default="all")
    lab = parser.parse_args().lab
    for key, run in labs.items():
        if lab == "all" or key == lab:
            print(f"--- {key} ---")
            run()
