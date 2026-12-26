# Which parts of a rule survive distillation?

**A research plan for two collaborators**  
**26 December 2026** · Two proposed studies, fresh feasibility checks and decisions about what to run next

## Decision

**Start with B. Keep A on a short, independent feasibility track.** A successful A would say something unusually specific about how a model acquires a rule. B has a clearer path to a usable measurement tool. No current experiment demonstrates systematic behavioral reversal, and neither project is ready for a main-track submission.

| Question | A · Changing a hidden rule | B · Predicting the lifespan of a training signal |
|---|---|---|
| Central claim to test | One intervention learned from cues alone reassigns a hidden mapping across different teachers. | The reliability of a data selector depends on whether the average effects of its decisions persist and whether their interactions reinforce them. |
| Strongest simple explanation | The intervention writes the answer, changes response bias or just changes coordinates. | The proxy ignores Adam, the selection rule changes the target mix, or small early differences are noise. |
| Smallest result worth scaling | Reliable, unassisted recovery of a three-way mapping from unrelated data, plus an independently validated cue intervention. | A prospective warning or selection rule beats an optimizer-aware baseline for the same compute on fresh tasks. |
| Current decision | Baseline failed. Change the transfer channel before testing reversal. | The exact diagnostic works. Systematic reversal failed its screen. Test prediction before scaling. |

The original [code and results](https://github.com/jinfanfrankhu/subliminal-learning-vector/tree/18ac0d7a82ec338e13a51fa8751478c61f3dfe7a) used Pythia-14M. The accompanying Transfer_Study_Checks.zip contains the new experiments, local protocols, raw measurements and analysis. No model weights are included. All runs below are exploratory. No paid compute or new public release was used.

---

## A. Can a model learn a different binding from the same numerical evidence?

**Partner pitch.** Give six teachers the same three cues and three answers. Change only which answer goes with which cue. A separate researcher builds an intervention that exchanges two cue representations without seeing a teacher’s assignment. Distill each teacher into ordinary and intervened students using exactly the same numerical evidence within that teacher. Remove every intervention before testing. Can the same edit exchange the answers for the two chosen cues, preserve the answer for the third, and follow a teacher assignment that was hidden when the edit was built?

### What makes the third cue essential

With two cues and two answers, switching the cue and switching the answer produce the same observed exchange. With three, the alternatives make different predictions. Suppose the cue swap exchanges animals and countries, and a competing fixed output edit exchanges English and French.

| Held-out category | Teacher | If the cue was exchanged | If the two language labels were exchanged |
|---|---|---|---|
| Animal | French | Spanish | English |
| Country | Spanish | French | Spanish |
| Food | English | English | French |

Write the teacher’s mapping as π. A cue exchange σ predicts π∘σ. A fixed answer exchange τ predicts τ∘π. For the corresponding first-two swaps, four of six assignments separate those hypotheses. The other two measure transfer and preservation only. Across all six teachers, test every fixed output permutation and evaluate the best competing one on held-out blocks. One teacher alone can always be explained by some answer exchange.

This design tests **what the intervention follows across teachers**. Even a perfect behavioral result would still need causal localization. It would not prove that one vector is the unique site of binding.

### What we just tested

A directly supervised teacher fit one of six assignments of animal, country and food words to English, French and Spanish. The name of each language was a single next-token label. For each category the split was 12 teaching words, six disjoint intervention words and six held-out test words. Prefixes changed between splits. The model was frozen except for a rank-eight adapter. Two seeds crossed with six permutations gave twelve teacher conditions sharing the same vocabulary.

Each ordinary student learned only its teacher’s distribution over digits on 512 six-digit strings. We also tested an evaluation-only reflection on the direct teacher. Its axis was estimated before fitting the teacher, with the third category’s centroid held fixed along the edited coordinate. It affected only the input to the learned adapter. This tested whether the proposed intervention site was useful.

| Check | Observed | Interpretation |
|---|---:|---|
| Direct teacher’s unique best mapping matches its rule | 12/12 | Direct supervision worked. |
| Student’s best mapping after numeric distillation | 2/12 | Equal to the 1-in-6 chance benchmark. No reliable recovery. |
| Student gets the correct winner in all three rows | 0/12 | No complete three-way rule. |
| Direct teacher’s best mapping follows the reflected cue | 3/12 | Only 1/12 had all three intended row winners. |
| Cue exchange vs fixed answer exchange on distinguishable cases | 2/8 vs 0/8 | Too little evidence to infer selective control. |
| Random-axis control retains the teacher’s original mapping | 12/12 | One random axis is a weak control. |
| Visible cues and digit targets, separate follow-up | 3/12 intact vs 2/12 shuffled | Also failed the categorical gate. |

Mean final training KL was 4.99% of the initial value for number-only students. Their average probability assigned to the correct mapping was approximately 0.335, near 1/3. In the visible-cue follow-up, the analogous score was 0.407 with intact pairing and 0.357 after shuffling. This continuous difference warrants calibration. Showing category words changes the problem. These are forced choices among three tokens. The experiment never measured fluent language generation.

### A more credible route to the main experiment

1. **Establish a working channel.** Reproduce a published two-way transfer condition or use a compatible, pretrained instruction model with a matched teacher and student. Try filtered neutral text with full teacher probabilities as a positive control. Test filtered text with top-k probabilities and numbers with digit-only targets separately. Filter prompts and target text, count every occurrence of cue and answer words, and disclose what the soft targets expose. Do not relabel a text result as numerical transfer.
2. **Build the evaluation before selecting an edit.** Use several independent vocabularies, including a deliberately arbitrary mapping and one that transfers to novel members of a category. Counterbalance cue order, label frequency, language, tokenization and prefix. Include a base model, a teacher with no hidden rule, and independently shuffled teacher assignments. Match data size and report both compute and teacher fit.
3. **Lock the edit without teacher answers.** One researcher derives a cue-only operator from separate items and templates. Freeze its layer, scale, basis and all comparison methods. A second researcher draws the teacher assignments and keeps evaluation items sequestered. Hold out entire vocabularies and teacher families. Knowing all six possible permutations does not identify which teacher got which rule.
4. **Separate reading, writing and learning.** Compare interventions on what the adapter reads and what it writes. Cross training-only and evaluation-only arms. Include a control that applies the equivalent coordinate transformation to an already trained adapter. Use several random axes matched for gradient perturbation and norm. Preserve target files, initialization, batch order, update count and measurement prompts within each teacher.
5. **Check specificity and persistence.** Test fresh prompts without hooks and after a short period of neutral fine-tuning. Confirm intact cue classification, ordinary language ability, third-cue preservation and matched distillation quality. Exchange the cue direction with a second independent cue pair. Include direct response edits and activation patching on the trained teacher to test the proposed site. A transient activation effect supports a different claim from altered acquisition.

### Measurement and falsification

For a proposed mapping q, define S(q) as the mean across cue groups of the probability of answer q(i) in group i. For generated text, count invalid answers in the original denominator. A fixed answer preference scores each complete permutation equally. Estimate the **paired increase in S(π∘σ) − S(π)** under intervention relative to ordinary training. Report both raw margins, every row of the confusion matrix and the untouched third row.

Require a positive ordinary margin for π, a positive edited margin for π∘σ over both π and the fixed response alternatives, and preservation of the third cue within a preset tolerance. Beating the baseline by weakening the original rule is insufficient. Decide task-level tolerances using a separate development set. Use uncertainty across independent teacher and vocabulary blocks. Do not silently discard weak-transfer teachers.

**The coordinate-change trap.** For a linear write W with zero initialization and an orthogonal training transform H, the effective write V = HW follows ordinary SGD because H Hᵀ = I. Removing H yields a post-training Hᵀ transform of the ordinary solution under those assumptions. A result entirely reproduced by that control is an edit of coordinates. Adam, nonlinearity and other parameterizations can break the equivalence, so measure the residual on the actual architecture.

**Stop rule.** The small pilot required 5/6 unique correct mappings and 4/6 sets of correct row winners in each seed before a training intervention. It failed. Give the next baseline one bounded development round and one untouched evaluation. If no transferable rule is measurable, stop the reversal project. If only the text condition works, narrow the claim to text-mediated transfer.

### Where novelty remains

*Beyond Owls* already showed a conditional rule transferring through numbers. Concept Ablation Fine-Tuning already changes generalization during training. An alphaXiv AI Track report also compares teachers that store different bindings with fixed marginals. Treat that report as unreviewed prior art. The strongest remaining contribution is a **single blinded, cue-specific transformation that works across hidden assignments and survives a post-training equivalence test**. The proof of concept should generalize beyond a single language task before making broader safety claims.

---

## B. Can we predict when an early influence estimate expires?

**Partner pitch.** An early gradient tells us which training choice looks favorable right now. It can fail later because the average value of that choice changes, or because several favorable choices interfere. We can separate those effects exactly in a small controlled experiment, then ask whether a few cheap early measurements predict which choices remain beneficial. The ultimate test is a better decision on a new task at the same compute budget.

### The comparison that changed the direction

The original nine random assignments happened to have a positive median in all four named-input seeds. Complementing an assignment exchanges the two identically initialized students, so the exact uniform mean of their signed contrast is zero. Only two of the four original selected scores were below zero at step 40. The original comparison against the nine masks is correct, but it did not establish a general reversal.

We made the follow-up small enough to test every legal assignment. Use 12 rows grouped into six pairs. For names, pair within each of two lists, so each student gets exactly three targets per teacher in each list. For numbers, pair six-digit strings. Every student sees every input. Within each pair, allocate teacher + to one row and teacher − to the other. A binary choice reverses the allocation. The second student always gets the complementary choices.

At initialization, orient each pair so +1 means following the raw loss-gradient recommendation for the calibration objective. This maximizes the **linearized** score. It uses separate labeled calibration names even on the number task. The training optimizer is Adam, and its first update can rank assignments differently.

Six binary decisions give 64 assignments, or 32 complementary pairs. Eight new seeds, two input conditions and 64 assignments give 1,024 student fits. We used all 64 to compute exact finite-set results in each block. We did not obtain 1,024 independent replications. The new row count and pair restrictions make this a new diagnostic design.

### What changes, mathematically?

Let G be the difference across name lists in the French-minus-English logit margin. At training checkpoint t, define the signed contrast

$$
Y_t(u)=\frac{G_t(u)-G_t(-u)}{2},\qquad u\in\{-1,+1\}^{6}.
$$

The greedy assignment chooses +1 for all six decisions. The uniform mean of Y is zero. For each pair j, its average effect coefficient is the mean of uⱼY over all assignments. It measures a choice averaged over the other five choices. Sum those six coefficients to obtain Lₜ. The difference between Y at the greedy corner and Lₜ is the net interaction contribution.

| Observation at step 40 | What it supports |
|---|---|
| The sum was positive at step 5 and negative at step 40 | The average effects changed enough to reverse the additive prediction. |
| The sum stays positive but the greedy outcome is negative | Interactions are necessary for this discrepancy at that assignment. |
| The greedy score is positive but its rank falls | Other assignments improved more. |
| The projected Adam update already disagrees with the raw proxy | Test optimizer mismatch before attributing anything to later learning. |

Because reversing all bits negates Y, even-order effects cancel **in this contrast**. Single-student outcomes can still have substantial even-order interactions. If each choice follows the recommendation independently with probability p, let x = 2p − 1. For six bits, the exact mean contrast is

$$
\mathbb E_p[Y_t]=L_t x+C_t x^3+Q_t x^5.
$$

Here C and Q sum the corresponding triple and five-way coefficients. The code recovers the whole contrast surface and checks the curve against all 64 measured values. This decomposition identifies where the sign difference enters the assignment function. It cannot identify the responsible neural circuit or optimizer mechanism.

### Results

| Condition | Positive at step 5 | Positive at step 40 | Positive to negative | Of those, required interactions to cross zero |
|---|---:|---:|---:|---:|
| Name inputs | 7/8 | 4/8 | 3/7 initially positive | 0/3 |
| Number inputs | 4/8 | 3/8 | 1/4 initially positive | 0/1 |

The proposed 6/8 reversal screen failed for both conditions. In all four deteriorations, the sum of average effects also went from positive to negative. For name seed 1406 the step-40 sum was −0.1192 and interactions added +0.1126, leaving −0.0066. Interactions nearly rescued that assignment. The result argues against making harmful interactions the headline.

**Exploratory diagnostics after inspecting those outcomes.** Across all masks, median correlations between step-5 and step-40 test ranks were +0.647 for names and +0.565 for numbers. A simple warning based on a nonpositive step-5 calibration contrast caught one of the four positive-to-negative cases. The data do not support a general claim that early performance predicts the opposite outcome.

| Selector | Name blocks positive at step 40 | Number blocks positive at step 40 |
|---|---:|---:|
| Largest raw gradient projection | 4/8 | 3/8 |
| Largest projected first Adam update | 6/8 | 3/8 |
| Best measured step-5 calibration assignment | 5/8 | 2/8 |
| Choose each pair according to its average step-5 calibration effect | 7/8 | 2/8 |

The last method beat the raw selector on 7/8 name blocks. Against the Adam-aware selector it won three, tied one and lost four. It used all 64 five-step trajectories and is too expensive to justify on those results. These selectors were evaluated after inspecting the original outcomes. No new data validate a superior method.

### Proposed next paper

**The valuable result would be a cheap, prospective reliability test for a selector.** Before paying for the rest of a run, decide whether to trust, revise or ignore an early estimate. Predicting that an early score is weak on average is insufficient.

1. **Build independent worlds.** Draw fresh teacher fits, name lists, answer tokens, templates, number prefixes and pairings. Split entire worlds into development and test. Keep names and numbers separate. Add a non-subliminal task using ordinary supervised example selection. Apply a second model family only after the cheap tests pass. Report effects against actual trained models on every final condition.
2. **Estimate influence cheaply.** Start with a balanced eight-row sign design for six decisions. For instance, take six nonconstant columns of an order-eight Hadamard matrix and explicitly include the complementary masks to measure Y. That gives at most 16 short trajectories per block. Randomly flip and permute columns per block. Estimate each average effect from the difference between positive and negative orientations. Compare with the exact 64-mask values. Orthogonal columns separate first-order terms but can alias higher-order terms. Randomization and repeats diagnose that bias. Include a smaller random design at the same cost.
3. **Predict the final effect.** Use only development-world labels at step 40. Compare initial raw projection, full Adam projection, step-5 calibration response, and agreement of estimated marginal effects across early checkpoints and templates. Start with a fixed linear or logistic predictor. It may decline to choose on low-confidence cases. Count declines and apply the prespecified fallback, such as the Adam-aware selector. Never tune a threshold on test worlds.
4. **Distinguish optimizer state from changed weights.** Clone the step-5 weights and record optimizer state. Replay identical batches with true state, reset first moment, reset second moment, and fully restarted state. Keep bias-correction conventions explicit. Include a learning-rate or update-norm control to distinguish changed step size. Compare with a linearized model or a frozen-feature control. A replay can show that optimizer state matters for this trajectory. It does not by itself establish a unique mechanism.
5. **Test usefulness.** At equal total forward and backward cost, compare with additional ordinary training, random selection, the best Adam-aware selector, divergence, direct early calibration search and short unrolling. Include a simple baseline matched for the global shift in teacher digit probabilities. Report per-block differences, signed score, actual behavior, task loss, adverse outcomes, calibration and cost. For a real curation test, use genuine subset selection or weighting and measure target accuracy and unintended behavior separately.

**Decision rule.** Choose the practical minimum gain and permitted loss on the intended task before final evaluation. Count all pilot trajectories in the budget. Advance only if the proposed approach beats the strongest prespecified affordable baseline on independent worlds, shows a positive lower paired uncertainty bound, clears the practical gain threshold and preserves intended task quality. Use cluster resampling over independent worlds and show the individual model-family results. Estimate sample size from a development split, not from eight dependent runs. If performance ties Adam, end the method claim. An exact failure diagnostic may still be useful if it predicts where an existing method breaks across tasks.

### Novelty boundary

Harmonic analysis of training subsets, changing influence, optimization against correlated proxies and nonadditive training data effects all have precedents. The proposed contribution combines **an identifiable explanation for a specific failed decision, a forecast made before the endpoint, and a low-cost intervention that improves the decision**. Each part should face a separate test. A proof that a proxy can fail on a constructed example would be insufficient.

---

## How to split the first ten working days

These are proposed effort limits for two people, not runtime forecasts or a compute commitment.

| Days | Researcher 1 | Researcher 2 | Decision |
|---|---|---|---|
| 1–2 | Recheck B on fresh vocabulary and seed blocks. | Reproduce A’s supervised and unrelated-text controls. | Freeze independent worlds, compute budget and outcome definitions. |
| 3–5 | Implement the small balanced design and benchmark it against exact effects. | Test A’s unassisted transfer on fresh items, including an answer-frequency control. | Stop A if the ordinary signal remains too weak. |
| 6–8 | Compare B with an Adam-aware selector and cheap lookahead at matched cost. | Run optimizer-state replays for B or, if A passed, a blinded cue edit and post-training control. | Eliminate the easiest competing explanation. |
| 9–10 | Exchange code and reproduce the other person’s result. | Run sealed evaluation and inspect counterexamples. | Pick one claim for replication. Scale only the winner. |

Avoid linking the projects until both work separately. A future joint experiment could ask whether B predicts which specific cue–answer relationships A will transmit. That would require prospective predictions on unseen mappings, not a narrative connecting two negative pilots.

## Primary reading and design resources

### A

- [Beyond Owls](https://arxiv.org/html/2610.10657v1), §6 and Appendix D. Direct conditional-transfer precedent and a warning about scale and adapter placement.
- [Concept Ablation Fine-Tuning](https://proceedings.mlr.press/v306/casademunt26a.html). Training-time control of generalization under fixed data.
- [How do Language Models Bind Entities in Context?](https://arxiv.org/abs/2310.17191). Precedent for intervening on bindings during inference.
- [Memorised Facts Cross the Subliminal Channel](https://www.alphaxiv.org/abs/2611.subliminal-learning-fact-bindings-distillation). AI Track report on swapped teacher bindings. Treat as a novelty warning with independent verification still needed.
- [Subliminal Learning as Trait-Direction Drift](https://arxiv.org/abs/2609.01091). Direct mitigation of learned trait directions.

### B

- [Influence Dynamics and Stagewise Data Attribution](https://arxiv.org/abs/2510.12071). Time-varying influence and sign changes.
- [Understanding Influence Functions and Datamodels via Harmonic Analysis](https://arxiv.org/abs/2210.01072). Mathematical precedent for the finite-set decomposition.
- [Tensor Network Datamodels](https://arxiv.org/abs/2610.24721) and [Combinatorial Data Selection](https://arxiv.org/abs/2610.14028). Interaction-aware alternatives.
- [Correlated Proxies](https://arxiv.org/abs/2403.03185). Why strong correlation alone cannot guarantee robust optimization.
- [Can Data Attribution Filter Out Subliminal Learning?](https://arxiv.org/abs/2609.20027). Concrete baselines for hidden transfer.
- [Programming Model Behavior with Metagradient-Optimized Data](https://arxiv.org/abs/2612.11947). A reason to include short unrolling as a strong comparator.

### Research-refinement workflows

- [Microsoft ResearchStudio · scoop check](https://github.com/microsoft/ResearchStudio/blob/main/ResearchStudio-Idea/skills/scoop_check/SKILL.md). Compare the mechanism and claim against the nearest previous paper.
- [UCL-ERL · research idea rubric](https://github.com/UCL-ERL/skills/blob/main/skills/ideation/research-idea-rubric/SKILL.md). Define the cheapest experiment that can rule out a direction.
- [K-Dense · scientific critical thinking](https://github.com/K-Dense-AI/scientific-agent-skills/blob/main/skills/scientific-critical-thinking/SKILL.md). Audit alternative explanations and units of evidence.
- [Novelty check](https://github.com/wanshuiyin/Auto-claude-code-research-in-sleep/blob/main/skills/novelty-check/SKILL.md). Stress-test overlap at the level of individual claims.

The research workflows informed the questions and review process. The scientific evidence comes from the cited studies and the attached measurements. A focused search cannot certify that no competing work exists.
