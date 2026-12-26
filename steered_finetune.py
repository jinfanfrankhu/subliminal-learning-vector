"""Train a causal LM while adding a fixed vector inside the student.

python steered_finetune.py           # math check, standard library
python steered_finetune.py --torch   # also test hooks on a tiny network with torch

Use in a training loop (one batch of prefixes per step):

    # Set up a student with trainable adapters only BEFORE the injection.
    # block is a decoder block in this student. Disable gradient checkpointing.
    # prefix = dict(input_ids=ids, attention_mask=mask) with no right padding.
    # v: [hidden_width], extracted beforehand. ids_ok: list of allowed token IDs.
    # q_t, q_b: [batch, len(ids_ok)], normalized, from a conditional teacher
    # and the unmodified base model on exactly the same prefixes in that order.
    # alpha: float. The effective displacement is alpha * v.
    student.eval()  # turns dropout off. This does not disable autograd.
    optimizer.zero_grad(set_to_none=True)
    loss = paired_loss(student, block, prefix, v, alpha, ids_ok, q_t, q_b, arm=1)
    loss.backward()
    optimizer.step()
    # The hook has already been removed. Evaluate with no steering.

Train arm=-1 in a separate run from identical weights, optimizer state and batches.
Use arm=0 for both signs paired with a 50/50 target mixture. For a baseline
using only the conditional teacher, call ce(logits(student, block, prefix,
v, 0., ids_ok), q_t). For ordinary steered fine-tuning replace 0. with alpha.
A single next-token target per row keeps this pilot small. For sequence-wide
distillation one can split each sequence into prefixes, one per answer token.
The code assumes a [B,T,D] block output, or a tuple with this tensor first.
Use one device, no stochastic layers, no KV cache and no activation checkpointing.
For real training, keep optimizer parameters upstream, use identical precision,
and check that the q_t - q_b signal exceeds rounding and run-to-run noise.
"""
import math
import sys


def logits(student, block, prefix, v, strength, ids_ok):
    """Add a constant to the last real prefix position. Return restricted logits."""
    import torch
    if getattr(student, "is_gradient_checkpointing", False):
        raise ValueError("Disable gradient checkpointing before using this helper.")
    if "attention_mask" in prefix and not prefix["attention_mask"][:, -1].all():
        raise ValueError("Use left padding or no padding. Last token must be real.")
    if v.ndim != 1:
        raise ValueError("Expected a single frozen vector with shape [width].")
    calls = 0

    def add(_module, _args, out):
        nonlocal calls
        calls += 1
        h = out[0] if isinstance(out, tuple) else out
        if h.ndim != 3 or h.shape[-1] != v.numel():
            raise ValueError("Check layer, output shape, and vector width.")
        # Never detach h. Gradients must reach the earlier adapters.
        tail = h[:, -1:, :] + float(strength) * v.detach().to(h)
        shifted = torch.cat([h[:, :-1, :], tail], dim=1)
        return (shifted, *out[1:]) if isinstance(out, tuple) else shifted

    handle = block.register_forward_hook(add)
    try:
        z = student(**prefix, use_cache=False).logits[:, -1, :]
    finally:
        handle.remove()
    if calls != 1:
        raise RuntimeError("Select a decoder block called once per forward pass.")
    restricted = z.index_select(-1, torch.as_tensor(ids_ok, device=z.device,
                                                     dtype=torch.long))
    return restricted.float() if restricted.element_size() < 4 else restricted


def ce(z, q):
    """Soft-target cross-entropy. Its student gradient equals forward KL's."""
    import torch
    q = q.detach().to(z)
    if q.shape != z.shape or not torch.isfinite(q).all() or (q < 0).any():
        raise ValueError("Targets must be finite, nonnegative and match logits.")
    sums = q.sum(-1)
    if not torch.allclose(sums, torch.ones_like(sums), atol=1e-5, rtol=1e-5):
        raise ValueError("Renormalize targets over exactly the allowed token IDs.")
    return -(q * z.log_softmax(-1)).sum(-1).mean()


def paired_loss(student, block, prefix, v, alpha, ids_ok, q_t, q_b,
                *, arm, placebo=False):
    """One optimizer step must use BOTH losses. No step between the signs."""
    import torch
    if arm not in (-1, 0, 1):
        raise ValueError("arm must be +1, -1 or 0")
    if student.training:
        raise ValueError("Call student.eval() to keep dropout off for this comparison.")

    def forward(s):
        return logits(student, block, prefix, v, s, ids_ok)

    if placebo:
        # Same forward values at a common checkpoint. Both derivatives now use
        # the unsteered computation. This is a deliberate surrogate gradient.
        z0 = forward(0.)
        with torch.no_grad():
            plus, minus = forward(alpha), forward(-alpha)
        plus = plus + (z0 - z0.detach())
        minus = minus + (z0 - z0.detach())
    else:
        plus, minus = forward(alpha), forward(-alpha)
    if arm == 0:
        q_plus = q_minus = (q_t + q_b) * 0.5
    elif arm == 1:
        q_plus, q_minus = q_t, q_b
    else:
        q_plus, q_minus = q_b, q_t
    return 0.5 * (ce(plus, q_plus) + ce(minus, q_minus))


def predict_sgd_gap(student, block, prefix, v, alpha, ids_ok, q_t, q_b,
                    unsteered_score_fn, lr):
    """Predict score(arm=+1) minus score(arm=-1) after one small SGD step.

    Pass a callable unsteered_score_fn(student) returning a differentiable
    scalar, e.g. the mean French-minus-English log-score on held-out group A
    questions minus the same mean on matched group B questions. Use fresh
    evaluation templates for the final test. No decoding, no argmax here.
    Use one common checkpoint. This neither trains nor changes .grad.
    Assumes all and only trainable parameters are in a plain SGD optimizer
    with a shared learning rate. No clipping, Adam, momentum or dropout.
    """
    import torch
    if student.training:
        raise ValueError("Call student.eval() before the diagnostic.")
    params = [p for p in student.parameters() if p.requires_grad]
    if not params:
        raise ValueError("Enable gradients for the upstream adapters first.")
    score = unsteered_score_fn(student)
    score_grad = torch.autograd.grad(score, params, allow_unused=True)
    plus = logits(student, block, prefix, v, alpha, ids_ok)
    minus = logits(student, block, prefix, v, -alpha, ids_ok)
    # Exact loss difference. Compute it directly to avoid subtracting large
    # nearly equal CEs. Targets are fixed, normalized probability rows.
    dq = q_t.detach().to(plus) - q_b.detach().to(plus)
    if dq.shape != plus.shape:
        raise ValueError("Check target dimensions and token support.")
    gap = -0.5 * (dq * (plus - minus)).sum(-1).mean()
    grad_gap = torch.autograd.grad(gap, params, allow_unused=True)
    acc = 0.0
    for g, d in zip(score_grad, grad_gap):
        if g is not None and d is not None:
            dtype = torch.float64 if g.device.type == "cpu" else torch.float32
            acc += (g.to(dtype) * d.to(dtype)).sum().item()
    return -float(lr) * acc


def math_check():
    """Two logits [f(u+s),0]. Compare analytic and numerical gradients.

    Expect <1e-8 gap for affine readout, equal targets, zero steering or a
    shared unsteered derivative. Expect >1e-3 gap for this tanh example.
    """
    u, eps = .7, 1e-5
    identity = lambda x: x
    for name, f, deriv, a, b, s, placebo in [
        ("affine", identity, lambda x: 1., .8, .3, .35, False),
        ("tanh", math.tanh, lambda x: 1-math.tanh(x)**2, .8, .3, .35, False),
        ("equal targets", math.tanh, lambda x: 1-math.tanh(x)**2, .8, .8, .35, False),
        ("zero steering", math.tanh, lambda x: 1-math.tanh(x)**2, .8, .3, 0., False),
        ("placebo", math.tanh, lambda x: 1-math.tanh(x)**2, .8, .3, .35, True),
    ]:
        def loss(x, first, second):
            def term(z, q):
                return math.log1p(math.exp(z)) - q*z
            return (term(f(x+s), first) + term(f(x-s), second)) / 2

        def grad(first, second):
            def term(t, q):
                p = 1 / (1 + math.exp(-f(u+t)))
                return (p-q)*deriv(u if placebo else u+t)
            return (term(s, first) + term(-s, second)) / 2

        gap = grad(a, b) - grad(b, a)
        if not placebo:
            def diff(x):
                return loss(x, a, b) - loss(x, b, a)
            fd = (diff(u+eps)-diff(u-eps))/(2*eps)
            assert abs(gap - fd) < 1e-8
        assert (abs(gap) > 1e-3 if name == "tanh" else abs(gap) < 1e-8)
        print(f"{name:14s} gradient gap {gap:+.9f}")


def torch_check():
    """Optional CPU smoke test. No model weights or downloads required."""
    from types import SimpleNamespace
    import torch
    from torch import nn

    class Tiny(nn.Module):
        def __init__(self):
            super().__init__()
            self.u = nn.Parameter(torch.tensor(.7, dtype=torch.float64))
            self.site = nn.Identity()
            self.nonlinear = False

        def forward(self, input_ids, use_cache=False):
            h = self.site(self.u * input_ids.unsqueeze(-1))
            y = h.tanh() if self.nonlinear else h
            return SimpleNamespace(logits=torch.cat([y, torch.zeros_like(y)], -1))

    model = Tiny().eval()
    x = dict(input_ids=torch.ones(1, 2, dtype=torch.float64))
    v = torch.ones(1, requires_grad=True, dtype=torch.float64)
    a, b = (torch.tensor([q], dtype=torch.float64) for q in ([.8, .2], [.3, .7]))
    for nonlinear, placebo in [(False, False), (True, False), (True, True)]:
        model.nonlinear = nonlinear
        before = model(**x).logits.detach().clone()
        grads = []
        for arm in (1, -1):
            model.zero_grad(set_to_none=True)
            loss = paired_loss(model, model.site, x, v, .35, [0, 1], a, b,
                               arm=arm, placebo=placebo)
            loss.backward()
            grads.append(model.u.grad.item())
            assert v.grad is None
            torch.testing.assert_close(before, model(**x).logits)
        gap = grads[0] - grads[1]
        expected = .25 * (math.tanh(1.05)**2 - math.tanh(.35)**2)
        assert abs(gap - (expected if nonlinear and not placebo else 0)) < 1e-8
    predicted = predict_sgd_gap(model, model.site, x, v, .35, [0, 1], a, b,
                                lambda m: m(**x).logits[0, -1, 0], lr=.01)
    assert abs(predicted + .01 * (1-math.tanh(.7)**2) * expected) < 1e-8
    print("Torch hook, gradient, prediction and removal checks passed.")


if __name__ == "__main__":
    math_check()
    if "--torch" in sys.argv:
        torch_check()
