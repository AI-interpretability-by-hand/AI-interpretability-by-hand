#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy>=1.24,<3"]
# ///
"""Six small architecture experiments for Representation Engineering.

Run with uv, which reads the dependency declaration above:
    uv run advanced.py V4
Or install NumPy once, then run with Python:
    python -m pip install "numpy>=1.24,<3"
    python advanced.py V4
    python advanced.py all
    python advanced.py test

Outputs are JSON. The examples use the constructed numbers in V1 through V6.
"""
import argparse
from itertools import product
import json

import numpy as np


def norm(x, center=False, eps=0.0):
    """Unit-gain normalization, with optional centering."""
    y = x - x.mean() if center else x
    return y / np.sqrt(y @ y / y.size + eps)


def v1():
    """Compare serial and parallel residual writes, then check the RMSNorm Jacobian."""
    x, da = np.array([1., -1.]), np.array([0., 2.])

    def block(a, serial):
        u = x + a
        z = norm(u if serial else x)
        return u + np.array([z[1], 0.])

    def change(serial):
        return block(da, serial) - block(0 * da, serial)

    y = np.array([2., 0.])
    P, z = np.diag([1., 0.]), np.ones(2)
    eps, t = 1e-5, 1e-6
    s = np.sqrt(x @ x / x.size + eps)
    J = np.eye(2) / s - np.outer(x, x) / (x.size * s**3)
    fd = (norm(x + t*da, eps=eps) - norm(x - t*da, eps=eps)) / (2*t)
    return dict(serial=change(True), parallel=change(False),
                layernorm_shift=norm(x + 2, True) - norm(x, True),
                rms_shift=norm(y + 1) - norm(y),
                norm_after_projection=norm(P @ z), projection_after_norm=P @ norm(z),
                jacobian_product=J @ da, central_difference=fd)


def v2():
    """Patch one value under three KV sharing patterns and move a rotary key."""
    R = np.array([[0., -1.], [1., 0.]])
    u = np.sqrt(2.) * np.log(3.)
    Q = np.array([[u, 0.], [0., 0.], [u, 0.], [0., 0.]]) @ R.T
    K = np.array([[1., 0.], R @ np.array([1., 0.])])

    def weights(keys):
        scores = Q @ keys.T / np.sqrt(2.)
        a = np.exp(scores - scores.max(1, keepdims=True))
        return a / a.sum(1, keepdims=True)

    def patch(a, n_kv):
        group = np.arange(4) // (4 // n_kv)
        dv = np.zeros((n_kv, 2, 2))
        dv[0, 1, 0] = 4.
        return np.einsum("ht,htd->hd", a, dv[group])[:, 0]

    a = weights(K)
    copied = weights(K[[0, 0]])
    return dict(second_position=a[:, 1], mha=patch(a, 4), gqa=patch(a, 2),
                mqa=patch(a, 1), copied_key=copied[:, 1], copied_gqa=patch(copied, 2))


def v3():
    """Cross two gate values with two up-projection values in a gated MLP."""
    L = np.log(3.)
    a = np.array([L, -L])[:, None]
    u = np.array([1., 2.])[None, :]
    Y = (4/L) * a / (1 + np.exp(-a)) * u
    y00, y01, y10, y11 = Y.ravel()
    gate, up = y10 - y00, y01 - y00
    interaction = y11 - y10 - y01 + y00
    return dict(writes=Y, gate=gate, up=up, interaction=interaction, total=y11-y00,
                order_average=[gate + interaction/2, up + interaction/2])


def v4():
    """Replay both routes against both expert vectors, then add the shared branch."""
    def route(logits, k=2):
        idx = np.argsort(-logits, kind="stable")[:k]
        w = np.zeros_like(logits, dtype=float)
        p = np.exp(logits[idx] - logits[idx].max())
        w[idx] = p / p.sum()
        return w

    G = np.stack([route(np.log(z)) for z in ([3, 2, 1], [1, 3, 2])])
    E = np.array([[1., 0., -1.], [2., 1., 3.]])
    shared = np.array([.1, .4])
    Y = G @ E.T + shared[0]
    a, b, c, d = Y.ravel()
    return dict(routes=G, replay=Y, router=c-a, expert=b-a, interaction=d-c-b+a,
                shared=shared[1]-shared[0], full=G[1] @ E[1] + shared[1])


def v5():
    """Follow a memory perturbation under alternating keys and queries."""
    alpha, beta = .8, .75
    e1, e2 = np.eye(2)
    change = e1.copy()
    rows = [[0, 1., 1., 1.]]
    for t, (key, query) in enumerate([(e2, e2), (e1, e1), (e2, e1)], 1):
        change = alpha * (change - beta * key * (key @ change))
        rows.append([t, np.linalg.norm(change), query @ change, 0.])
    return dict(columns=["step", "state_norm", "memory_edit", "output_edit"], rows=rows)


def v6():
    """Measure transfer after a template shift and enumerate paired seed resamples."""
    X = np.array([[1., 0.], [-1., 0.], [0., 1.], [0., -1.]])
    Y = X[:, [1, 0, 1]] * [1, 1, 10]
    W = np.linalg.lstsq(X, Y, rcond=None)[0]
    A = np.array(list(product([-1., 1.], repeat=2)))
    B = A[:, [1, 0, 1]] * [1, -1, 10]
    pred = A @ W

    def r2(y, estimate):
        return 1 - ((estimate-y)**2).sum() / ((y-y.mean(axis=0))**2).sum()

    v = np.array([1., 0.]) @ W
    d = [-.20, .04, -.08, -.12]
    boot = np.mean(list(product(d, repeat=len(d))), axis=1)
    interval = np.quantile(boot, [.025, .975], method="inverted_cdf")
    return dict(alignment=W, pooled_r2=r2(B, pred), target_r2=r2(B[:, 1], pred[:, 1]),
                score_change=-v[1], paired_mean=np.mean(d), draws=len(boot), ci95=interval)


LABS = dict(V1=v1, V2=v2, V3=v3, V4=v4, V5=v5, V6=v6)


def test():
    """Check results independently with hand calculations and model identities."""
    counts = {}
    for name, lab in LABS.items():
        r = lab()
        counts[name] = 0

        def check(x, y):
            np.testing.assert_allclose(x, y, rtol=1e-9, atol=1e-9, err_msg=name)
            counts[name] += 1

        if name == 'V1':
            check(r['serial'], [2, 2])
            check(r['parallel'], [0, 2])
            check(r['layernorm_shift'], [0, 0])
            check(r['rms_shift'], [3/np.sqrt(5)-np.sqrt(2), 1/np.sqrt(5)])
            check(r['norm_after_projection'], [np.sqrt(2), 0])
            check(r['projection_after_norm'], [1, 0])
            check(r['jacobian_product'], r['central_difference'])
        elif name == 'V2':
            check(r['second_position'], [.75, .5, .75, .5])
            check(r['mha'], [3, 0, 0, 0])
            check(r['gqa'], [3, 2, 0, 0])
            check(r['mqa'], [3, 2, 3, 2])
            check(r['copied_key'], [.5] * 4)
            check(r['copied_gqa'], [2, 2, 0, 0])
        elif name == 'V3':
            check(r['writes'], [[3, 6], [-1, -2]])
            check([r['gate'], r['up'], r['interaction'], r['total']], [-4, 3, -4, -5])
            check(r['gate'] + r['up'] + r['interaction'], r['total'])
            check(r['order_average'], [-6, 1])
        elif name == 'V4':
            check(r['routes'].sum(axis=1), [1, 1])
            check(np.count_nonzero(r['routes'], axis=1), [2, 2])
            check(r['replay'], [[.7, 1.7], [-.3, 1.9]])
            parts = [r[k] for k in ('router', 'expert', 'interaction', 'shared')]
            check(parts, [-1, 1, 1.2, .3])
            check(r['replay'][0, 0] + sum(parts), r['full'])
            check(r['full'], 2.2)
        elif name == 'V5':
            check(r['rows'], [[0, 1, 1, 1], [1, .8, 0, 0],
                              [2, .16, .16, 0], [3, .128, .128, 0]])
        elif name == 'V6':
            check(r['alignment'], [[0, 1, 0], [1, 0, 10]])
            check(r['pooled_r2'], 1-4/102)
            check(r['target_r2'], -3)
            check(r['score_change'], -1)
            check(r['paired_mean'], -.09)
            check(r['draws'], 4**4)
            check(r['ci95'], [-.17, 0])
    return dict(checks_passed=sum(counts.values()), by_chapter=counts)


def display(value):
    """Round only the printed values after computation."""
    if isinstance(value, dict):
        return {k: display(v) for k, v in value.items()}
    if isinstance(value, (np.ndarray, list)):
        return [display(x) for x in value]
    if isinstance(value, (float, np.floating)):
        return round(float(value), 10) or 0.
    return value


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('chapter', choices=[*LABS, 'all', 'test'])
    action = parser.parse_args().chapter
    if action == 'test':
        output = test()
    else:
        ids = LABS if action == 'all' else [action]
        output = {key: LABS[key]() for key in ids}
    print(json.dumps(display(output), indent=2, allow_nan=False))
