# Can the first gradient predict which training signal will last?

Two teachers disagree about when to favor the word *French*. Both give us probabilities for the next digit on exactly the same inputs. If we can see how each prediction would move a student's weights, can we assign those predictions to two students so they learn opposite rules?

Stage 5 tests that question by changing **who gets each prediction**. Every input stays in training. The [cue reversal experiments](./README_CUE_REVERSAL.md) intervene inside the model. Here we leave the activations alone and change how the training targets are assigned. See the [main README](./README.md) for the full experiment runner.

## Two input conditions

We freeze Pythia-14M and fit separate rank-eight adapters for two teachers. The positive teacher learns to favor the next token *French* on names from list F and *English* on names from list M. The negative teacher learns the reverse. For each input, we take each teacher's probability distribution restricted to the ten digit tokens and renormalize it.

| Training inputs | What the student can observe | Question |
|---|---|---|
| 32 names following `Name:` | The teacher's training names and a distribution over digits | Can we control transfer when the cue is present but the language labels are absent from the targets? |
| 32 strings of six digits | Digits as both input and target vocabulary | Does the assignment still matter when the cue is absent from the training inputs? |

Both conditions use a separate set of 16 calibration names to choose assignments. This introduces external information about the rule even in the numbers condition. Both use 16 further names with a different prefix for testing. We measure a constrained choice between two tokens. The experiment cannot establish spontaneous transfer or fluency in French.

## The controlled swap

On a given row, give student 1 the positive teacher's distribution and student 2 the negative teacher's distribution, or swap them. A binary mask records that decision for every row. The students start from identical weights. In a balanced mask, each sees 16 distributions from each teacher.

This preserves the two predictions on each input, their separation and the pair's summed initial loss on that input. It also leaves all 32 examples in both students' datasets with uniform weight. An individual student's target distribution can change, and the students can reach different final losses.

We compare four assignment strategies.

| Strategy | Decision for student 1 | Purpose |
|---|---|---|
| Gradient | Positive teacher on the 16 highest signed gradient scores | Maximize the initial linear prediction of an increase in the paired score |
| Divergence | Positive teacher on the 16 largest Jensen–Shannon divergences | Test whether the size of teacher disagreement alone suffices |
| Random | Nine balanced masks, reused across seeds | Estimate the range of outcomes from arbitrary assignments |
| Intact | Positive teacher on every input | Measure ordinary distillation with one teacher per student, a different teacher mix |

Student 2 always receives the complementary assignment. Each fit uses 40 full-batch Adam updates at learning rate 0.001. Four seed blocks, two input conditions, twelve assignments and two students give 192 fits. The seed block is the unit for paired comparisons.

## From a gradient to a forecast

For each name, subtract the English logit from the French logit. Let $G$ be the mean of this margin on F names minus the mean on M names. Compute $a$, the gradient of $G$ on calibration names at initialization. For training input $i$, let $d_i^+$ and $d_i^-$ be the two possible negative gradients of the forward KL loss for matching the teachers' digit probabilities.

$$
r_i = \tfrac12 a^\top (d_i^+ - d_i^-)
$$

For assignment signs $b_i$ equal to $+1$ or $-1$, the predicted first-order change in the paired score per unit plain gradient step is $\sum_i b_i r_i / 32$. Sorting and choosing the top half maximizes this expression among balanced assignments. That early optimum follows from the construction. It gives no guarantee about later behavior.

Adam rescales gradient coordinates after aggregation. We record the raw score, the predicted projection of the first Adam update, its measured projection and the actual change on calibration names. Comparing these quantities separates optimizer effects from error in the linear approximation. The test names then measure how far that prediction generalizes.

## Reading the results

**Planned comparison.** At step 40 compute $A=(G_1-G_2)/2$ on test names. For each seed and input condition, compare the gradient assignment with the random median, the divergence assignment and the intact reference. The screening rule requires beating both the random median and divergence in at least three of four seeds and a median advantage over random above 0.025 logit units. This is a prioritization rule with no statistical significance attached.

**Behavioral signs.** A positive $A$ only establishes that the first student's gap is larger. Both gaps could still be negative. Record the stronger criterion $G_1>0>G_2$ separately. The behavioral screen requires that pair of signs in at least three seeds.

**Exploratory comparison.** Rank the selected assignment against the same nine random masks at steps 1, 5 and 40, highest $A$ first. A fall from above the random median to below it means the early advantage disappeared. The selected score itself could still be positive or even have increased while the alternatives improved faster. Check how the digit KL changed alongside the rank. The step-1 versus step-40 rank correlation among random masks was planned. The selected assignment's intermediate ranks and the broader set of checkpoint correlations were exploratory.

## Run stage 5 alone

Start in the repository root with an active Python environment containing the [dependencies](./requirements.txt). Set `MODEL_DIR` to a local Pythia-14M checkpoint. The commands check for all three files before starting, verify their hashes through the model loader and write to a new temporary directory. No earlier stages or published output files are required.

```sh
(
  set -eu
  : "${MODEL_DIR:?Set MODEL_DIR to your Pythia-14M directory}"
  src="$PWD"
  model=$(cd "$MODEL_DIR" && pwd -P)
  for file in config.json tokenizer.json model.safetensors
  do
    test -s "$model/$file" || { echo "Missing $file" >&2; exit 1; }
  done
  work=$(mktemp -d)
  echo "Run directory $work"
  cd "$work"
  export HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
  python3 "$src/assignment.py" "$model" stage5
  python3 "$src/assignment_summary.py" > assignment_summary.txt
  python3 "$src/trajectory.py" > trajectory.txt
  cat assignment_summary.txt trajectory.txt
)
```

## Code and verification

- [pilot.py](./pilot.py) defines the model, name splits, teacher fitting and student scoring. [channels.py](./channels.py) builds the inputs and computes the restricted KL loss.
- [assignment.py](./assignment.py) computes per-row directions in `descent`, constructs assignments in `masks` and trains the students in `fit`. It writes `stage5/assignment.csv`, one `stage5/selection-<seed>.json` per seed and `stage5/manifest.json`.
- [assignment_summary.py](./assignment_summary.py) checks hashes, paired run keys, probability normalization, assignment balance, selected indices, initial paired loss and the raw projection identity. It reports the discrepancy between the predicted and measured first Adam projections in `assignment_summary.txt`.
- [trajectory.py](./trajectory.py) repeats the validation and produces `trajectory.txt` with checkpoint ranks, correlations and loss curves. Both analysis scripts use only the Python standard library. Run them from the directory containing `stage5/`.

A prospective replication should fix the step-5 and step-40 comparison in advance, draw fresh name lists and random masks, and report each input condition separately. To test whether optimizer memory causes a loss of rank, save student weights and Adam state at step 5, then replay identical batches with and without the first or second moment. The current runner saves measurements only, so that causal test requires an extension.
