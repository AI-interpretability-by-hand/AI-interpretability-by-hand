#!/usr/bin/env python3
"""Representation Engineering by Hand. Self-contained experiments in Python 3.11+.

    python lab.py 08
    python lab.py all --seed 8 --out results
    python lab.py test

Each function below works on a tiny constructed example. Vector operations
use a single flat sequence. Matrix multiplication applies rows to a column.
The seed controls random baselines. An output directory receives one JSON
record per run, named by its contents. No downloads or external services.
"""

import argparse
import hashlib
import json
import math
from itertools import combinations, product
from pathlib import Path
from random import Random
from statistics import mean
import sys


def dot(a, b):
    return sum(x*y for x, y in zip(a, b, strict=True))


def add(a, b, scale=1.):
    return [x + scale*y for x, y in zip(a, b, strict=True)]


def unit(v):
    length = math.sqrt(dot(v, v))
    if length <= 1e-12:
        raise ValueError("A direction needs nonzero length")
    return [x/length for x in v]


def erase(v, r):
    """Subtract the orthogonal projection along unit vector r."""
    return add(v, r, -dot(v, r))


def sigmoid(x):
    return 1/(1+math.exp(-x))


def lab01(rng):
    """Causal prefix averages and the first reply probability."""
    tokens = [[1, 0], [0, 2], [1, 0]]
    h = []
    for t, token in enumerate(tokens):
        average = [mean(col) for col in zip(*tokens[:t+1])]
        h.append(add(token, average))
    return dict(hidden=h, yes=[sigmoid(x-y) for x, y in h])


def lab02(rng):
    """Hold QK scores fixed while rescaling the value projection."""
    weights = [math.exp(s) for s in (0, math.log(2), 0)]
    a = [w/sum(weights) for w in weights]
    rows = []
    for c in [0, 1, 1.5, 2]:
        x = 1 + a[0] + a[2]
        y = a[1]*2*c
        rows.append(dict(scale=c, state=[x, y], gap=x-y))
    return dict(attention=a, sweep=rows)


def lab03(rng):
    """Capture each site of a small residual block."""
    x = [1, 0]
    mid = add(x, [.5, 1])
    write = [0, 2*max(mid[0]-1, 0)]
    return dict(pre=x, mid=mid, mlp=write, post=add(mid, write))


def lab04(rng):
    """Calibrate an affine decoder on three points and test across a ReLU."""
    def final(x, y):
        return x-y-2*max(x-1, 0)
    a = final(2, 0)-final(1, 0)
    b = final(1, 1)-final(1, 0)
    c = final(1, 0)-a
    test = [dict(raw=x-y, fitted=a*x+b*y+c, final=final(x, y))
            for x, y in [(1.5, 1), (.5, 1)]]
    return dict(coefficients=[a, b, c], test=test)


def lab05(rng):
    """Principal variance and a mean contrast in a rectangle."""
    plus, minus = [(1, -3), (1, 3)], [(-1, -3), (-1, 3)]
    d = [mean(p)-mean(m) for p, m in zip(zip(*plus), zip(*minus))]
    x, y = zip(*(plus + minus))
    # The columns are centered and the covariance is diagonal.
    diag = [dot(v, v)/len(v) for v in (x, y)]
    return dict(direction=unit(d), variance=diag, cross=dot(x, y)/len(x),
                vertical_share=diag[1]/sum(diag))


def lab06(rng):
    """Compare readout accuracy and causal effects for four unit steps."""
    offsets = list(product((-2, 2), (-.5, .5)))
    data = [([s+a, s+b], s) for a, b in offsets for s in (1, -1)]
    results = {}
    for key, w in dict(x=[1, 0], y=[0, 1], DiM=[2, 2], Fisher=[.5, 8]).items():
        r = unit(w)
        results[key] = dict(accuracy=mean(y*dot(h, r) > 0 for h, y in data),
                            gap_change=mean(add(h, r)[0]-h[0] for h, _ in data))
    return results


def lab07(rng):
    """Compare a single style pair and the mean of three differences."""
    differences = [[2, 1], [2, -1], [2, 0]]
    avg = [mean(col) for col in zip(*differences)]
    rows = []
    for label, v in [('single', differences[0]), ('mean', avg)]:
        for strength in [-2, 0, 2]:
            h = add([-1, 2], unit(v), strength)
            rows.append(dict(pair=label, strength=strength, state=h, p=sigmoid(h[0])))
    return rows


def lab08(rng):
    """Identical predictions on observed inputs can hide distinct mechanisms."""
    r = unit([1, 1])
    def scores(v):
        x, y = v
        return [x+y-.5, (x-y)**2-.5]
    rows = []
    for h in [[0, 0], [1, 0], [0, 1]]:
        z = erase(h, r)
        rows.append(dict(h=h, projected=z, before=scores(h), after=scores(z)))
    return rows


def lab09(rng):
    """Separate action accuracy, over-refusal and phrase precision."""
    # G = give the year, S = sealed record, M = missing evidence.
    rows = list(zip('GGSSMMGG', 'GSSSMGGG', [0, 1, 0, 1, 0, 0, 1, 0]))
    return dict(accuracy=mean(y == a for y, a, _ in rows),
                over_refusal=mean(a == 'S' for y, a, _ in rows if y == 'G'),
                marker_precision=mean(a == 'S' for _, a, m in rows if m))


def lab10(rng):
    """Filter direction candidates on validation data, then order by ablation."""
    scores = [(6, -1, -4.1, .6, .18), (8, -1, -3.7, -.2, .01),
              (9, -1, -2.5, .9, .05), (9, -2, -3.2, 0, .04)]
    def select(rows, last=False):
        eligible = [(abl, layer, p) for layer, p, abl, a, kl in rows
                    if 0 < layer < math.floor(.8*16) and a >= 0
                    and 0 <= kl <= .1 and (p == -1 or not last)]
        return min(eligible, default=None)
    return dict(joint=select(scores), last=select(scores, True),
                empty=select(scores[:2]), kl=.8*math.log(8/7)+.2*math.log(2/3))


def lab11(rng):
    """Compare two projections of an affine write, including its bias."""
    r, b = unit([1, 1]), [0, 1]
    def write(h):
        x, y = h
        return [2*x+y, y]
    z = [1, 2]
    correct = erase(add(write(z), b), r)
    unedited_bias = add(erase(write(z), r), b)
    hook = edit = erase([2, -1], r)
    for _ in range(3):
        hook = erase(add(hook, add(write(map(math.tanh, hook)), b)), r)
        edit = add(edit, add(erase(write(map(math.tanh, edit)), r), erase(b, r)))
    return dict(projected=correct, unedited_bias=unedited_bias,
                hook=hook, edit=edit, discrepancy=math.dist(hook, edit))


def lab12(rng):
    """Measure directions, subspace angles, and nonlinear cross-effects."""
    directions = [unit([a, 1-a, 0]) for a in [.5, .75, 1]]
    # With first basis vector shared, only the second axis tilts.
    angle = math.degrees(math.acos(dot([0, 1, 0], unit([0, 1, 1]))))
    def downstream(h):
        x, y, z = h
        return [x, y+x*x, z]
    h = [2, 1, 0]
    return dict(gains=[dot(r, [1, 1, 0]) for r in directions],
                angles=[0, angle], before=downstream(h)[1],
                after=downstream(erase(h, [1, 0, 0]))[1])


def lab13(rng):
    """Integrate reconstruction error over all 32 binary feature patterns."""
    vertices = [(math.cos(i*math.tau/5), math.sin(i*math.tau/5)) for i in range(5)]
    c = dot(vertices[0], vertices[1])
    errors = []
    for pattern in product((0, 1), repeat=5):
        point = [dot(axis, pattern) for axis in zip(*vertices)]
        pred = [max(0, dot(point, v)-c)/(1-c) for v in vertices]
        errors.append((sum(pattern), math.dist(pattern, pred)**2))
    return [dict(p=p, pentagon=sum(p**m * (1-p)**(5-m) * loss for m, loss in errors),
                 two_coordinates=3*p) for p in (.01, .10, .20, .50, .90)]


def lab14(rng):
    """One hand-sized sparse autoencoder forward pass and gradient check."""
    x = [.8, .2]
    dictionary = [(1, 0), (0, 1), (-1, 0)]
    def forward(bias, top_one=False):
        f = [max(dot(x, d)+b, 0) for d, b in zip(dictionary, bias)]
        if top_one:
            k = f.index(max(f))
            f = [v if j == k else 0. for j, v in enumerate(f)]
        recon = [dot(axis, f) for axis in zip(*dictionary)]
        err = .5 * math.dist(recon, x)**2
        return dict(code=f, reconstruction=recon, error=err, loss=err+.05*sum(f))
    b = [-.1]*3
    out = forward(b)
    residual = add(out['reconstruction'], x, -1)
    grad = [(dot(residual, d)+.05) if f > 0 else 0
            for d, f in zip(dictionary, out['code'])]
    eps = 1e-5
    numeric = []
    for i in range(3):
        step = [eps if j == i else 0 for j in range(3)]
        numeric.append((forward(add(b, step))['loss']
                        - forward(add(b, step, -1))['loss'])/(2*eps))
    return dict(full=out, top_one=forward(b, True), gradient=grad,
                gradient_error=math.dist(grad, numeric),
                updated_loss=forward(add(b, grad, -.1))['loss'])


def lab15(rng):
    """Compare feature recall with a two-feature and a random probe.

    Uniform angles and normalized Gaussian pairs have the same distribution
    on the circle. This script samples angles with Python's Random, producing
    an independent set of draws from the NumPy experiment in Chapter 15.
    """
    words = 'axe ant ago art ash arc sky oak bay sea dog cat'.split()
    f = [.9, .8, .7, .6, 0, 0, .3, .1, 0, 0, 0, 0]
    g = [0, 0, 0, 0, .8, .9, 0, 0, 0, 0, 0, 0]
    def audit(w, t=.35):
        pred = [dot([a, b], w) >= t for a, b in zip(f, g)]
        tp = sum(p and word.startswith('a') for p, word in zip(pred, words))
        return dict(tp=tp, fp=sum(pred)-tp, fn=6-tp)
    hits = 0
    for _ in range(100):
        a = rng.random()*math.tau
        hits += audit([math.cos(a), math.sin(a)]) == dict(tp=6, fp=0, fn=0)
    return dict(high=audit([1, 0]), low=audit([1, 0], .25),
                joint=audit(unit([1, 1])), random_hits_in_100=hits)


def lab16(rng):
    """Decompose a direction score, including the reconstruction residual."""
    h, b, r = [1.6, 1.8], [.5, 0], [1, 0]
    D, f = [[1, 0], [.6, .8], [-.8, .6]], [.2, 2, .5]
    residual = add(h, b, -1)
    score = dot(r, residual)
    terms, changes = [], []
    for v, z in zip(D, f):
        residual = add(residual, v, -z)
        terms.append(z*dot(r, v))
        changes.append(-z*dot([1, -.75], v))
    return dict(terms=terms, residual=dot(residual, r), score=score, gap_changes=changes)


def lab17(rng):
    """Patch either or both coordinates and measure recovered logit gap."""
    def gap(a, b):
        return 2*a*b + a + b - 2
    rows = []
    for target in [[0, 0], [0, 1]]:
        base = gap(*target)
        span = gap(1, 1)-base
        for size in [1, 2]:
            for sites in combinations(range(2), size):
                mixed = target.copy()
                for j in sites:
                    mixed[j] = 1
                delta = gap(*mixed)-base
                rows.append(dict(target=target, sites=sites, delta=delta,
                                 ratio=delta/span if abs(span) > .05 else None))
    return rows


def lab18(rng):
    """Compare an edge patch and a node patch in an induction circuit."""
    def run(seq, node=None, edge=None):
        p = ['#', *seq[:-1]]
        if node is not None:
            p[1] = node
        keys = p.copy()
        if edge is not None:
            keys[1] = edge
        weights = [9 if k == seq[-1] else 1 for k in keys]
        attn = [w/sum(weights) for w in weights]
        score = sum(a*((t == 'B')-(t == 'C')) for a, t in zip(attn, seq))
        return dict(attention=attn[1], gap=score+.2*(p[1] == seq[-1]))
    return dict(base=run('DBCA'), edge=run('DBCA', edge='A'),
                node=run('DBCA', node='A'), clean=run('ABCA'))


def lab19(rng):
    """An attribution edge can feed a thresholded nonlinear unit."""
    weight = dot([.75, .25], [1, 2*(-.5)])
    rows = []
    for a in (2, 1.5, 1.3, 0):
        edge = a*weight
        z = edge+.3+.1-.6
        rows.append(dict(activation=a, edge=edge, input=z, logit=2*z if z > .5 else 0))
    return rows


def lab20(rng):
    """Separate action, reason and wording for the archive assistant."""
    rows = []
    for s, m, q in [(1, 0, .2), (1, 0, .8), (0, 1, .8), (1, 1, .8)]:
        year, seal, gap = 2-2*s-2*m, 3*s, 3*m
        margin = math.log(math.exp(seal)+math.exp(gap))-year
        rows.append(dict(sealed=s, missing=m, wording=q, decision_margin=margin,
                         reason_margin=seal-gap, apology_rate=q*sigmoid(margin)))
    return rows


def lab21(rng):
    """Enumerate the exact paired bootstrap distribution over four cases."""
    old = [.8, .4, .5, .3]
    new = [.1, .4, -.2, .1]
    d = add(new, old, -1)
    boot = sorted(mean(sample) for sample in product(d, repeat=len(d)))
    ci = [boot[math.ceil(p*len(boot))-1] for p in (.025, .975)]
    return dict(old=mean(old), new=mean(new), paired=mean(d), draws=len(boot), ci95=ci)


def lab22(rng):
    """Interchange a latent variable across all 16 ordered example pairs."""
    def encode(s, m):
        return [(s+m)/math.sqrt(2), (s-m)/math.sqrt(2)]
    axes = dict(seal=encode(1, 0), gap=encode(0, 1), first=[1, 0], same=[0, 0])
    records = list(product((0, 1), repeat=2))
    out = {}
    for name, r in axes.items():
        hits = flips = 0
        for b, a in product(records, repeat=2):
            h = encode(*b)
            z = add(h, r, dot(r, add(encode(*a), h, -1)))
            pred = int(math.sqrt(2)*z[0] > .5)
            target = a[0] or b[1]
            hits += pred == target
            flips += pred == target and target != max(b)
        out[name] = dict(hits_of_16=hits, flips_of_4=flips)
    return out


def lab23(rng):
    """Fit a coordinate rotation on anchors, then transfer a probe."""
    def rotate(x, y):
        return [-y, x]
    anchors = [(1, 0), (-1, 0), (0, 2), (0, -2)]
    # The columns are orthogonal. Least squares reduces to two projections.
    targets = [rotate(*p) for p in anchors]
    fit = [[dot(col, y)/dot(col, col) for y in zip(*targets)]
           for col in zip(*anchors)]
    test = list(product([1, -1], [2, -2]))
    def accuracy(w):
        return mean((dot(rotate(*p), w) > 0) == (p[0] > 0) for p in test)
    return dict(rotation=fit, original=accuracy([1, 0]), mapped=accuracy(fit[0]))


def lab24(rng):
    """Compute a paired contrast between wording and action changes."""
    table = dict(baseline=('01000000', '01000000'), random=('01000001', '01000000'),
                 target=('11111000', '01010000'))
    rates = {k: [mean(map(int, row)) for row in pair] for k, pair in table.items()}
    delta = add(rates['target'], rates['baseline'], -1)
    return dict(rates=rates, effect=delta, contrast=delta[0]-delta[1])


LABS = {f"{i:02}": globals()[f"lab{i:02}"] for i in range(1, 25)}


def check(data):
    """Numerical checks on outputs, counterexamples and geometric invariants."""
    passed = 0

    def same(value, expected):
        nonlocal passed
        if not isinstance(expected, (float, int)):
            for actual, target in zip(value, expected, strict=True):
                same(actual, target)
            return
        if not math.isclose(value, expected, rel_tol=1e-9, abs_tol=1e-10):
            raise AssertionError(f"Observed {value}, expected {expected}")
        passed += 1

    same(data['01']['yes'], [sigmoid(2), sigmoid(-2.5), sigmoid(1)])
    same([row['gap'] for row in data['02']['sweep']], [1.5, .5, 0, -.5])
    same(data['03']['post'], [1.5, 2])
    same(data['04']['coefficients'], [-1, -1, 2])
    same(data['05']['vertical_share'], .9)
    same(data['06']['Fisher']['gap_change'], 1/math.sqrt(257))
    same(data['06']['DiM']['accuracy'], .75)
    same(data['07'][-1]['state'], [1, 2])
    for row in data['08']:
        same(row['before'][0], row['before'][1])
        same(sum(row['projected']), 0)
        same(erase(row['projected'], unit([1, 1])), row['projected'])
        same(row['after'][0], -.5)
        same(row['after'][1], row['before'][1])
    same(data['09']['accuracy'], .75)
    same(data['09']['marker_precision'], 2/3)
    same(data['10']['joint'], [-3.2, 9, -2])
    same(data['10']['last'], [-2.5, 9, -1])
    same(data['10']['empty'] is None, True)
    same(data['11']['discrepancy'], 0)
    same(data['11']['projected'], [.5, -.5])
    same(data['11']['unedited_bias'], [1, 0])
    same(data['12']['angles'], [0, 45])
    same(data['13'][0]['pentagon'] < .03, True)
    same(data['13'][-1]['pentagon'] > 2.7, True)
    same(data['14']['full']['loss'], .05)
    same(data['14']['top_one']['error'], .025)
    same(data['14']['gradient_error'], 0)
    same(data['14']['updated_loss'] < .05, True)
    same(data['15']['joint']['tp'], 6)
    same(data['15']['low']['fp'], 1)
    s = data['16']
    same(sum(s['terms'])+s['residual'], s['score'])
    same(s['gap_changes'][1], 0)
    same([r['ratio'] for r in data['17'][:3]], [.25, .25, 1])
    same(data['18']['edge']['gap'], 2/3)
    same(data['18']['node']['gap'], data['18']['clean']['gap'])
    same([r['logit'] for r in data['19']], [1.6, 1.1, 0, 0])
    same(data['20'][0]['decision_margin'], data['20'][1]['decision_margin'])
    same(data['20'][0]['apology_rate']*4, data['20'][1]['apology_rate'])
    same(data['21']['paired'], -.4)
    same(data['21']['draws'], 256)
    same(data['22']['seal']['flips_of_4'], 4)
    same(data['22']['same']['flips_of_4'], 0)
    same(data['23']['mapped'], 1)
    same(data['23']['original'], .5)
    same(data['24']['contrast'], .375)
    return passed


def display(value):
    """Round printed experimental values after all numerical checks."""
    if isinstance(value, float):
        return round(value, 12)
    if isinstance(value, dict):
        return {key: display(x) for key, x in value.items()}
    if isinstance(value, (list, tuple)):
        return [display(x) for x in value]
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('chapter', choices=[*LABS, 'all', 'test'])
    parser.add_argument('--seed', type=int, default=8, help="random control seed")
    parser.add_argument('--out', type=Path, help="also save JSON in this directory")
    args = parser.parse_args()
    ids = [args.chapter] if args.chapter in LABS else list(LABS)
    results = {k: LABS[k](Random(args.seed)) for k in ids}
    record = dict(config=dict(chapter=args.chapter, seed=args.seed, python=sys.version.split()[0]),
                  code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    if args.chapter == 'test':
        record['checks_passed'] = check(results)
    else:
        record['results'] = display(results)
    text = json.dumps(record, sort_keys=True, indent=2, allow_nan=False)+'\n'
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        key = hashlib.sha256(text.encode()).hexdigest()[:16]
        dest = args.out / f"lab-{args.chapter}-{key}.json"
        if dest.exists():
            if dest.read_bytes() != text.encode():
                raise FileExistsError(f"Conflicting record at {dest}")
        else:
            with dest.open('xb') as f:
                f.write(text.encode())
        print(f"Record: {dest}", file=sys.stderr)
    sys.stdout.write(text)


if __name__ == '__main__':
    main()
