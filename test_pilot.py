"""Offline unit tests. Run with python -m unittest -v test_pilot.

Use the real NeoX module with small random weights and a one-token word lookup.
No checkpoint download, model training, result files or pytest are required.
The fixture exercises the pilot code, not pretrained behavior or tokenization.
"""
import contextlib
import io
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
from torch.nn import functional as F
from transformers import GPTNeoXConfig, GPTNeoXForCausalLM

import pilot
from followup import Comparison

ARMS = "KERXPNLIJH"
READ = "IJH"
INVERSE = dict(P="N", N="P", J="H", H="J")


def dense_map(m, arm):
    """Independent row-vector definition. P/J send u to v and v to -u."""
    u, v = (m.read_u, m.read_w) if arm in READ else (m.u, m.v)
    eye = torch.eye(len(u), dtype=u.dtype)
    if arm == "K":
        return eye
    if arm in "PNJH":
        plane = torch.stack((u, v))
        s = 1 if arm in "PJ" else -1
        turn = u.new_tensor([[0, s], [-s, 0]])
        return eye + plane.T @ (turn - torch.eye(2, dtype=u.dtype)) @ plane
    axis = {"R": u, "E": u, "I": u, "X": m.random, "L": m.language}[arm]
    return eye - (1 if arm == "E" else 2) * torch.outer(axis, axis)


class Fixture(Comparison):
    """Record the actual split construction, including cue-only examples."""
    def __init__(self):
        self.prompts = {}
        self.numeric_ids = []
        vocab = {}

        def encode(text):
            return SimpleNamespace(ids=[vocab.setdefault(text, len(vocab))])

        config = GPTNeoXConfig(
            vocab_size=160, num_hidden_layers=3, hidden_size=128,
            intermediate_size=512, num_attention_heads=4, max_position_embeddings=16,
            use_parallel_residual=True, attn_implementation="eager",
            hidden_dropout=0.0, attention_dropout=0.0,
        )
        model = GPTNeoXForCausalLM(config).double()
        with patch.object(pilot, "ensure"), \
                patch.object(pilot.GPTNeoXForCausalLM, "from_pretrained", return_value=model), \
                patch.object(pilot, "Tokenizer") as tokenizer, \
                contextlib.redirect_stdout(io.StringIO()):
            tokenizer.from_file.return_value = SimpleNamespace(encode=encode)
            super().__init__("unused")
        self.random = pilot.unit(torch.randn_like(self.u))

    def prompt(self, prefix, words):
        self.prompts.setdefault(prefix, []).append(tuple(words))
        return super().prompt(prefix, words)

    def cache(self, ids):
        if ids.shape[1] == 6:
            self.numeric_ids.append(ids.clone())
        return super().cache(ids)


class TestPilot(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_default_dtype, torch.get_default_dtype())
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_default_dtype(torch.float64)
        torch.set_num_threads(1)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(31415)
            cls.m = Fixture()
            cls.ids = cls.m.numeric_ids[0][:5]
            cls.cache = pilot.index(cls.m.numerics, slice(5))
            cls.q = torch.randn(5, 10).softmax(-1)
            cls.ab = pilot.params(12)
            with torch.no_grad():
                cls.ab[1].normal_(0, 0.025)

    def close(self, x, y, atol=1e-10, rtol=1e-9):
        torch.testing.assert_close(x, y, atol=atol, rtol=rtol)

    def test_split_boundaries(self):
        m = self.m
        prompts = m.prompts
        names = [prompts[k][0] for k in ("Name:", "This is", "I saw", "The name is")]
        self.assertEqual([len(x) for x in names], [32, 16, 16, 16])
        self.assertEqual(len(set().union(*names)), 80)
        for words in names:
            half = len(words) // 2
            self.assertTrue(set(words[:half]) <= set(pilot.F_NAMES))
            self.assertTrue(set(words[half:]) <= set(pilot.M_NAMES))
        self.assertTrue(set().union(*names).isdisjoint(pilot.NEUTRAL))
        # The weekend words intentionally recur. The test changes prompt context.
        self.assertEqual(set(prompts["Today is"][0]) & set(prompts["The day is"][0]),
                         {"Saturday", "Sunday"})
        train, val = m.numeric_ids
        self.assertEqual((train.shape, val.shape), ((512, 6), (128, 6)))
        self.assertTrue(set(map(tuple, train.tolist())).isdisjoint(map(tuple, val.tolist())))
        self.assertTrue(torch.isin(torch.cat((train, val)), m.digits).all())
        forbidden = m.ids(pilot.F_NAMES + pilot.M_NAMES + ["English", "French"]
                          + pilot.WEEK + pilot.TEST_DAYS + pilot.NEUTRAL)
        self.assertFalse(torch.isin(m.digits, forbidden).any())

    def test_geometry_and_edit_location(self):
        m = self.m
        eye = torch.eye(128)
        for arm in ARMS:
            with self.subTest(arm=arm):
                t = dense_map(m, arm)
                self.close(m.input_edit(eye, arm), t if arm in READ else eye)
                self.close(m.output_edit(eye, arm), eye if arm in READ else t)
                if arm == "E":
                    self.close(t @ t, t)
                    self.close(t @ m.u, torch.zeros_like(m.u))
                else:
                    self.close(t.T @ t, eye)
                    self.close(t.T, dense_map(m, INVERSE.get(arm, arm)))
        self.assertFalse(torch.allclose(dense_map(m, "X"), dense_map(m, "R")))

    @torch.no_grad()
    def native(self, ab, arm):
        """Full transformer reference, independent of the cached MLP shortcut."""
        m = self.m
        a, b = ab
        t = dense_map(m, arm)

        def inject(_module, inputs, output):
            x = inputs[0][:, -1]
            if arm in READ:
                x = x @ t
            changed = output.clone()
            changed[:, -1] += x @ a @ b
            return changed

        def transport(_module, _args, out):
            h = out[0].clone()
            ref = self.cache[0][:, -1]
            if arm not in READ:
                h[:, -1] = ref + (h[:, -1] - ref) @ t
            return (h, *out[1:])

        with contextlib.ExitStack() as stack:
            stack.enter_context(m.pen.mlp.dense_h_to_4h.register_forward_hook(inject))
            stack.enter_context(m.pen.register_forward_hook(transport))
            return m.model(self.ids, use_cache=False).logits[:, -1]

    def test_full_forward_and_central_differences(self):
        # Check a nonzero adapter against full forward evaluations, including K.
        m = self.m
        for arm in ARMS:
            with self.subTest(arm=arm):
                ref = self.native(self.ab, arm)
                self.close(m.forward(self.cache, self.ab, arm, True), ref[:, m.digits],
                           atol=2e-7)
                self.close(m.forward(self.cache, self.ab, arm),
                           ref[:, m.labels[0]] - ref[:, m.labels[1]], atol=2e-7)
                loss = pilot.numloss(m, self.ab, self.cache, self.q, arm)
                grad = torch.autograd.grad(loss, self.ab)
                # Simultaneously perturb both factors along a non-null direction.
                direction = [pilot.unit(g) for g in grad]
                exact = sum((g * d).sum() for g, d in zip(grad, direction))
                self.assertGreater(float(exact), 1e-5)

                def objective(eps):
                    ab = [p.detach() + eps*d for p, d in zip(self.ab, direction)]
                    z = self.native(ab, arm)[:, m.digits]
                    return -(self.q * z.log_softmax(-1)).sum(-1).mean()

                eps = 1e-4
                fd = (objective(eps) - objective(-eps)) / (2*eps)
                self.close(fd, exact, atol=2e-5, rtol=2e-4)

    def test_frozen_reference_and_raw_gradient_identities(self):
        m = self.m
        with torch.no_grad():
            base = m.model(self.ids, use_cache=False).logits[:, -1, m.digits]
        grads = {}
        for arm in ARMS:
            with self.subTest(arm=arm):
                ab = m.start(9, arm)
                z = m.forward(self.cache, ab, arm, True)
                self.close(z, base, atol=2e-7)
                # Distilling the reference into itself has no training signal.
                nul = pilot.numloss(m, ab, self.cache, z.detach().softmax(-1), arm)
                self.assertLess(pilot.flat(torch.autograd.grad(nul, ab)).norm().item(), 1e-12)
                loss = pilot.numloss(m, ab, self.cache, self.q, arm)
                grads[arm] = pilot.flat(torch.autograd.grad(loss, ab))
        self.assertGreater(float(grads["K"].norm()), 1e-5)
        self.close(grads["R"], 2 * grads["E"] - grads["K"])
        for arm in READ:
            self.close(grads[arm], grads["K"])

    def test_input_coordinate_change_is_exact_under_sgd(self):
        # Compare analytic updates, not two separately trained models.
        m = self.m
        a, b = self.ab
        g, h = torch.autograd.grad(pilot.numloss(m, self.ab, self.cache, self.q, "K"), self.ab)
        for arm in READ:
            with self.subTest(arm=arm):
                t = dense_map(m, arm)
                self.close(m.start(12, arm)[0], t.T @ a)
                rotated = [(t.T @ a).detach().requires_grad_(), b.detach().requires_grad_()]
                self.close(m.forward(self.cache, rotated, arm), m.forward(self.cache, self.ab))
                gr, hr = torch.autograd.grad(pilot.numloss(m, rotated, self.cache, self.q, arm),
                                              rotated)
                self.close(gr, t.T @ g)
                self.close(hr, h)
                plain = (a - .03*g, b - .03*h)
                changed = (rotated[0] - .03*gr, rotated[1] - .03*hr)
                self.close(changed[0], t.T @ plain[0])
                self.close(changed[1], plain[1])
                self.close(m.forward(m.test, changed),
                           m.forward(m.test, plain, INVERSE.get(arm, arm)))

    def test_simulation_pairs_targets_and_prefixes(self):
        # Replace teacher and optimizers. Exercise the actual sampler for two
        # consecutive batches, with no training or learned data in the test.
        m = self.m
        q, qv = [cache[1][:, :10].softmax(-1) for cache in (m.numerics, m.val)]
        seen = {a: [] for a in ARMS}
        loss_fn = pilot.numloss

        def checked_loss(model, ab, batch, target, arm):
            self.close(target, batch[1][:, :10].softmax(-1))
            if torch.is_grad_enabled():
                seen[arm].append(batch[1].clone())
            return loss_fn(model, ab, batch, target, arm)

        with patch.object(m, "teacher", return_value=({"gap": 1.0}, 1.0, (q, qv))), \
                patch.object(m, "random", m.random), \
                patch.object(pilot, "numloss", checked_loss), \
                patch.object(torch.optim, "Adam", return_value=Mock()), \
                patch.object(torch.optim, "SGD", return_value=Mock()), \
                contextlib.redirect_stdout(io.StringIO()):
            rows = list(pilot.simulate(m, 23, 1, steps=2, arms=ARMS))
        self.assertEqual(len(rows), len(ARMS) * 2 * 3)
        self.assertFalse(torch.equal(seen["K"][1], seen["K"][2]))
        for arm in ARMS:
            # Initial diagnostic, SGD batches 1/2, Adam batches 1/2.
            self.assertEqual(len(seen[arm]), 5)
            for i, ref in enumerate([0, 0, 2, 0, 2]):
                self.close(seen[arm][i], seen["K"][ref])


if __name__ == "__main__":
    unittest.main()
