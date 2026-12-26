"""Numerical checks for the name-cue reflection protocol. Run with Python + NumPy.

This uses synthetic differentiable functions. It does not evaluate or train a language
model. The reported response is a local signed score change per unit learning rate.
Predictions fixed before calculation
  * 100 masked, nonlinear synthetic heads. A frozen reference for every example
    gives identical starting logits and R = 2E - K for raw SGD responses.
    Tolerances are 1e-12 for logits and 2e-7 for finite-difference derivatives.
  * The two-coordinate example gives (+.475, +.175, -.125) for SGD but
    about +.4 for a reflected first Adam step.
  * Replacing the per-input reference by a global center defeats the identity
    in some cases (maximum absolute residual above 1e-4).
"""
from __future__ import annotations
import numpy as np

ARMS = (1., 0., -1.)


def edit(h, center, axis, scale, mask):
    # h, center: [examples, hidden] or a broadcast-compatible center.
    # The axis is unit length. A scale of -1 reflects instead of subtracting once.
    coordinate = (h - center) @ axis
    return h + (scale - 1.) * (mask * coordinate)[:, None] * axis[None, :]


def softmax(z):
    ex = np.exp(z - z.max(axis=-1, keepdims=True))
    return ex / ex.sum(axis=-1, keepdims=True)


def check_one(rng):
    n, p, d, k = 8, 5, 7, 3
    h0 = rng.normal(size=(n, d))
    H = rng.normal(size=(n, d, p)) / np.sqrt(p)
    W = rng.normal(size=(d, k)) / np.sqrt(d)
    axis = rng.normal(size=d)
    axis /= np.linalg.norm(axis)
    mask = rng.integers(0, 2, size=n)
    mask[:2] = [1, 0]
    q_teacher, q_base = softmax(rng.normal(size=(2, n, k)))
    a = rng.normal(size=p)  # derivative of a separate test score w.r.t. adapters
    theta = np.zeros(p)
    eps = 1e-5

    def z(t, scale, center):
        hidden = h0 + H @ t
        return np.tanh(edit(hidden, center, axis, scale, mask)) @ W

    def loss(t, q, scale, center):
        logp = np.log(softmax(z(t, scale, center)))
        return -(q * logp).sum() / n

    def paired_response(scale, center):
        def dloss(q):
            return (loss(theta + eps*a, q, scale, center)
                    - loss(theta - eps*a, q, scale, center)) / (2*eps)
        # Negative sign converts loss gradients to the direction of descent.
        return dloss(q_base) - dloss(q_teacher)

    def residual(center):
        keep, erase, flip = [paired_response(s, center) for s in ARMS]
        return abs(flip - (2*erase - keep))

    def mismatch(center):
        return max(np.max(np.abs(z(theta, s, center) - z(theta, 1., h0)))
                   for s in ARMS)

    # Independent check against a derivative computed by the chain rule.
    def analytic(scale):
        direction = edit(H @ a, np.zeros_like(h0), axis, scale, mask)
        dz = ((1. - np.tanh(h0)**2) * direction) @ W
        return ((q_teacher - q_base) * dz).sum()/n

    analytic_error = max(abs(paired_response(s, h0) - analytic(s)) for s in ARMS)
    mu = h0.mean(axis=0)
    return mismatch(h0), residual(h0), analytic_error, mismatch(mu), residual(mu)


def counterexample():
    # Binary logits [4*tanh(theta_1) + tanh(theta_2), 0]. At theta=0,
    # p=.5. The fixed-reference intervention multiplies coordinate 1 by s.
    # Test score G(theta) = .3*theta_1 + .7*theta_2.
    a = np.array([.3, .7])
    rows = []
    for s in ARMS:
        def step(q, adam):
            descent = (q - .5) * np.array([4*s, 1.])
            # Bias-corrected Adam first step from zero moments, no decay.
            return descent / (np.abs(descent) + 1e-8) if adam else descent
        rows.append([a @ (step(.75, adam) - step(.5, adam))
                     for adam in (False, True)])
    return np.array(rows)


def main():
    rng = np.random.default_rng(12222026)
    results = np.array([check_one(rng) for _ in range(100)])
    metrics = ["Frozen-reference maximum initial logit mismatch",
               "Frozen-reference maximum |flip - (2*erase - keep)|",
               "Maximum derivative error vs. analytic result",
               "Global-center maximum initial logit mismatch",
               "Global-center maximum |flip - (2*erase - keep)|"]
    maxima = results.max(axis=0)
    for label, value in zip(metrics, maxima):
        print(f"{label}: {value:.6g}")
    toy = counterexample()
    print("\nResponse per unit learning rate, relative to base targets")
    print("                SGD         Adam")
    for name, (sgd, adam) in zip(["Keep", "Erase", "Reflect"], toy):
        print(f"{name:10} {sgd:+9.6f}   {adam:+10.6f}")
    assert maxima[0] < 1e-12
    assert maxima[1] < 2e-7 and maxima[2] < 2e-7
    assert maxima[3] > 1e-4 and maxima[4] > 1e-4
    np.testing.assert_allclose(toy[:, 0], [.475, .175, -.125], atol=1e-12)
    assert abs(toy[2, 1] - .4) < 1e-6
    print("All mathematical checks passed. No language model was run.")


if __name__ == "__main__":
    main()
