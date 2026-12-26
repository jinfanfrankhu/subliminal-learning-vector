# Conditional transfer results on Pythia-14M

**Neither study met its main criterion.** In the number-only experiment, ordinary training failed to establish opposite rules, leaving cue reversal unresolved. When students saw names during training, the gradient-selected assignment ranked first or second in every seed at step 5. By step 40 it ranked sixth or worse in every seed. This second finding came from an exploratory comparison.

[Full results archive](results.zip) · [Cue contrasts by seed](contrasts.csv) · [Student measurements](assignment.csv) · [Checkpoint ranks](trajectory.txt) · [Reproduction guide](README.md#run-the-experiments)

## What the scores mean

We measured the next-token logit for *French* minus the logit for *English* on 16 held-out names. The gap **G** is the mean margin on name list F minus the mean on list M. The paired contrast **A** is half the difference between two students’ gaps. A positive contrast means the first student has the larger gap. To demonstrate opposing rules, the first gap must be positive and the second negative.

The five stages include 1,504 adapter fits in 21 seed blocks on a single frozen checkpoint. Within each block, students share inputs and initial weights. We count successes by seed. These experiments measure a two-token preference and do not evaluate language generation.

## 1. Can reflecting a cue during training reverse a rule?

In the [number-only experiment](README_CUE_REVERSAL.md), students learned to match their teachers’ digit distributions. Ordinary training reduced validation KL divergence to 5.52% of its starting value with Adam and 10.50% with SGD in the pilot. Yet **all 240 final gaps** in the pilot and follow-up stayed negative, ranging from −0.533 to −0.219. The frozen model’s gap was −0.290. Removing the reflection at evaluation revealed no consistent switch to the opposite rule.

We then changed the input or target to check when ordinary transfer worked. Each cell counts seeds in which both unmodified students showed the expected signs at step 40. Adam and SGD used the same four seeds.

| Training input → target | Adam | SGD |
|---|---:|---:|
| Numbers → digits | 0/4 | 0/4 |
| Names → digits | 2/4 | 1/4 |
| Names → language labels, direct supervision | 4/4 | 3/4 |

**No strict reversal occurred in the channel study.** Even in the directly supervised Adam control, the median change in A from ordinary training was similar for the cue reflection (−0.1713) and an approximately matched random reflection (−0.1758). That control gives little evidence for a special role of this cue direction.

### What mattered when the targets were digits?

With names as inputs, matching each name to its own teacher distribution gave a mean A of 0.456. Shuffling distributions within each name list retained much of this contrast (median 0.332 across 19 shuffle means). Shuffling across lists reduced it to 0.031. With number inputs, the original pairing ranked 10th out of 20. Shuffling also changed the quality of the digit fit, so this comparison cannot isolate the mechanism.

The test prompt mattered too. For the same students trained on names, changing the prefix from `Name:` to `The name is` reduced the number of seeds with both expected signs from four to one. The frozen model’s gap shifted from +0.007 to −0.290.

![Effects of shuffling digit targets and changing the held-out prompt on paired transfer](Channel_results.png)

## 2. Can early gradients pick the best assignment at step 40?

In the [assignment experiment](README_GRADIENT_RANKING.md), two students received complementary selections from two teachers. Each balanced assignment gave each student 16 targets from each teacher. We used separate calibration names to choose the gradient assignment, including in the number-input condition.

**Planned comparison.** At step 40, the gradient assignment had to beat both the median of nine random assignments and a teacher-divergence baseline in at least three of four seeds. Its median advantage over random also had to exceed 0.025 logit units.

| Input | Beat both baselines | Median advantage over random | Both expected signs | Passed |
|---|---:|---:|---:|---|
| Names | 0/4 | −0.11748 | 0/4 | No |
| Numbers | 2/4 | +0.06213 | 0/4 | No |

**Exploratory checkpoint comparison.** Rank 1 means the largest held-out A among the gradient assignment and nine balanced random assignments. Each row lists seeds 909, 1010, 1111 and 1212 in that order. We compute the advantage within each seed before taking the median.

| Step | Ranks with names | Median advantage | Ranks with numbers | Median advantage |
|---:|---|---:|---|---:|
| 1 | 2, 1, 1, 2 | +0.00476 | 1, 7, 10, 2 | +0.00018 |
| 5 | 2, 1, 1, 1 | +0.03043 | 1, 7, 7, 1 | +0.00392 |
| 40 | 8, 10, 7, 6 | −0.11748 | 2, 7, 6, 1 | +0.06213 |

With names, the selected assignment fell below the random median in all four seeds even though its mean final digit KL was lower (0.0634 versus 0.0821). The contrast itself changed sign in only two seeds. **Losing rank and reversing a learned preference are different outcomes.** The number-input condition showed no consistent loss of rank. A replication should fix the checkpoint comparison in advance and draw fresh names, masks and teacher fits.

## Pilot and external comparison

Panels A–C summarize the Pythia pilot and follow-up. Panel D reanalyzes [public Qwen3.5-4B evaluations](README.md#data-and-scope) with one run per arm. We trained only Pythia adapters.

![Pilot measurements, forecast accuracy, rotation control and separate Qwen comparison](Pilot_results.png)

## Verify the published measurements

From a clean checkout of the Matthew branch, with the [dependencies](requirements.txt) installed, run the following without downloading model weights.

```bash
python3 -m zipfile -e results.zip .
python3 verify_release.py results --exact
```

The archive expands to `results/`. It contains all 31 outputs listed in [reference.sha256](reference.sha256), three run manifests and nine additional summaries and checks. The two figures, `contrasts.csv` and `trajectory.txt` here match their archived copies. The linked `assignment.csv` is a copy of `results/stage5/assignment.csv`.

| Location inside the archive | Evidence |
|---|---|
| `pythia.csv`, `followup.csv`, `audit.txt` | Initial runs, control trajectories, gap ranges and validation loss |
| `stage3/`, `contrasts.csv`, `paired.txt` | Inputs, teacher targets, individual scores, paired effects and strict reversals |
| `stage4/`, `shuffle_summary.txt`, `prefix_check.txt` | Target permutations and prompt checks |
| `stage5/`, `assignment_summary.txt`, `trajectory.txt` | Assignment choices, per-student scores, step-40 comparison and ranks |

The verification run started with the code staged on top of commit `181bc6b`. The stage 3 manifest records that base revision and the staged changes. The recorded source hashes in all three manifests match the [published experiment code](https://github.com/jinfanfrankhu/subliminal-learning-vector/commit/1aaa9bd0d507dc0489d8c85f3038640841a62941). Reproducing these outputs checks the implementation. It does not add independent seeds.
