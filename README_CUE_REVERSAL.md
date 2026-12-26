# Can a training-time reflection reverse a conditional rule?

Imagine two students trained on identical strings of digits and identical probabilities for the next digit. Only one student has part of its internal activation change reflected during training. After removing the reflection, could the students favor opposite answers to the same question about a name?

This experiment asks whether **a direction that distinguishes two sets of names also helps a student learn an association involving those names**. A model can encode the distinction even if its weight updates use other features. The strongest evidence would be a predictable switch in the association that persists after training, follows the teacher’s assignment and survives controls for generic disruption.

## What the model learns

The experiment uses Pythia-14M and small trainable adapters. The probe compares the next-token logits for the words *French* and *English*. It measures a relative preference between two labels. Generating fluent answers in either language would require a separate test.

1. **Fit opposite teachers.** Teacher + learns to favor *French* on name list F and *English* on list M. Teacher − learns the opposite assignment. F and M refer to fixed sets of strings. Teacher training, direction estimation, calibration and evaluation use disjoint names in the main experiment.
2. **Prepare numerical targets.** Give both teachers the same six-digit prefixes. For each prefix, normalize the teacher’s probabilities over the ten possible next digits. The student receives a prefix and its teacher’s distribution. The main student training text contains no names or language labels.
3. **Estimate the cue.** Run separate names through the frozen model. At the last prompt token, subtract the mean hidden state for M from the mean for F and normalize to obtain a unit vector $u$. The researcher supplies this distinction through the intervention. The study makes no claim that the student discovered the cue without outside information.
4. **Train paired students.** For each teacher, reuse the initial adapter, targets and batch order across interventions. Minimize forward KL divergence from teacher to student on the digit vocabulary. Evaluate every trained student with the intervention removed.

The [pilot implementation](./pilot.py) places a rank-eight adapter in the penultimate block’s feedforward network. The final transformer block and output head stay frozen.

## What gets reflected

At the last token, let $h_0$ denote the frozen block output and $d$ the change caused by the adapter. During training, the next block receives $h_0 + d'$. The intervention acts only on the learned change.

| Arm | Change passed forward | Purpose |
|---|---|---|
| K · keep | $d$ | Establish ordinary transfer |
| E · erase | $d-u(u^T d)$ | Remove the component along the cue |
| R · reflect | $d-2u(u^T d)$ | Reverse that component while preserving its magnitude |
| X · random | Reflect across a plane with a random unit normal | Estimate sensitivity to an unrelated direction |

For example, if $d$ contains three units along $u$, erasure leaves zero units there and reflection leaves negative three. All perpendicular components stay fixed.

**The first training step is especially informative.** The adapter starts with zero output, so all arms initially predict the same digits. During backpropagation the reflection also acts on the incoming gradient. It can therefore change the first weight update even when the loss is identical. At this shared starting point the raw loss gradients should satisfy $g_R=2g_E-g_K$. Check this identity before interpreting any result. Adam’s coordinate scaling can break the corresponding relationship between optimizer steps. Later differences in model predictions introduce additional changes.

## Score a reversal

For each held-out name, calculate the logit of *French* minus the logit of *English*. Let $G$ be the average margin on F minus the average margin on M. A positive gap means the relative preference for *French* is stronger on F. Both lists could still favor *English*.

Within each seed and intervention, compare the two students trained from opposite teachers.

$$
A = \frac{G_{+}-G_{-}}{2}
$$

A positive $A$ means switching the teacher moves the gaps in the predicted order. Two negative gaps can still yield a positive $A$. Report the individual gaps alongside the paired contrast.

| Question | Evidence to look for |
|---|---|
| Did ordinary transfer work? | K gives a positive gap for teacher + and a negative gap for teacher −. Compare both with the frozen model. |
| Did reflection weaken transfer? | The paired contrast declines from K to R. Compare that decline with X within the same seed. |
| Did the association reverse? | Both raw signs switch under R. For each teacher, the newly favored list gains relative to K and the frozen model, including after subtracting the change on neutral prompts. |
| Does the cue explain the change? | The effect exceeds matched random controls, persists on fresh names and templates, and survives checks for unequal fit and static changes of coordinates. |

Keep the seed as the unit of replication. Report Adam and SGD separately. If K fails, the reversal question is unresolved. If R reliably behaves like X despite strong ordinary transfer, that weakens the case for a specific role of this direction at this site. Even a clean reversal would leave open whether the base model already computed the relevant cue.

## Controls that can change the interpretation

- [Input and output interventions](./followup.py) compare changing what the adapter reads with changing what it writes. An inverse transformation applied to an ordinary student at evaluation can reproduce a coordinate change. Measure the residual beyond that control.
- [The channel study](./channels.py) crosses digit sequences, prefixed numbers and names with either digit or language targets. Direct name-to-label supervision checks learnability. The random axis is selected to approximate the initial gradient perturbation of R. Inspect the achieved match in [the paired analysis](./paired.py). Changing the target vocabulary also changes the task’s difficulty.
- [The shuffle study](./shuffle.py) preserves each teacher’s collection of digit distributions while changing which input gets each distribution. Both teachers share the same permutation. Compare unrestricted shuffles with exchanges confined to each name list. Report initial and final losses because shuffling can make targets harder to fit. Any condition displaying names to the student tests a different information setting from numerical transfer.
- [The prefix check](./prefix_check.py) scores the same held-out names under two prompt wordings. Compare each gap with the base model on that exact wording. A shift in the baseline alone can affect whether a student crosses zero.

## Run and inspect

Follow the [full runner instructions](./README.md) for the environment and model requirements. From the repository root in an activated environment, choose a fresh output directory.

```bash
python -m pip install -r requirements.txt
bash ./reproduce.sh ./model ./run-01
```

The [runner](./reproduce.sh) creates the measurements locally. Start with `pythia.csv` and `followup.csv` for the unassisted student gaps. Inspect `stage3/channels.csv` and `contrasts.csv` for the paired controls. Use `stage4/shuffle.csv`, `shuffle_summary.txt` and `prefix_check.txt` to examine target assignments and prompt sensitivity. Keep the original output directory intact when changing a seed, prompt or intervention.

The [gradient-ranking study](./README_GRADIENT_RANKING.md) follows up by keeping both teacher predictions available at each input and asking whether an early gradient can predict which assignment will have the larger effect after training.
