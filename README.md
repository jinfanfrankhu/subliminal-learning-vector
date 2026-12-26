# Subliminal learning and conditional transfer

Can a student inherit a teacher’s preference about names while learning only to predict digits? This branch contains two experiments on **EleutherAI Pythia-14M**. Both use opposite teacher assignments, matched student initializations and held-out names. They measure preferences between the next tokens *French* and *English*. The score alone cannot establish which language the model would use in a conversation.

| Start here | What changes during training | Main comparison |
|---|---|---|
| [Conditional cue reversal](README_CUE_REVERSAL.md) | Keep the digit targets fixed and change how the adapter’s activation reaches the next layer. Remove the intervention at evaluation. | Does reflecting the name direction reverse an established rule more often than reflecting a random direction? |
| [Early gradients and long-term ranking](README_GRADIENT_RANKING.md) | Keep both teachers’ predictions on each input fixed and vary which student receives each prediction. | Does the assignment favored by the initial gradient beat random assignments at step 40? How does its rank change over time? |

The first study needs a successful ordinary transfer baseline. The second distinguishes a change in rank from a reversal of the actual behavior. The named-input controls expose the cue to the student. Evaluate them separately from the number-only task.

## Published results

[Read the findings and figures](RESULTS.md) or [get the full data archive](results.zip). In the number-only task, the students never reliably learned the opposing rules needed to test reversal. With names in the input, the gradient-selected assignment ranked first or second in all four seeds at step 5 and below the random median in all four at step 40. The checkpoint comparison was exploratory.

## Run the experiments

Use a fresh Python environment, Bash, Git and curl. The reference run used Python 3.13.5 on Apple silicon, float32 CPU execution and one PyTorch thread. No GPU, model API or access to private research files is required.

```bash
git clone --branch Matthew --single-branch https://github.com/jinfanfrankhu/subliminal-learning-vector.git
cd subliminal-learning-vector
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest -v test_pilot
bash reproduce.sh ./model ./run-01
python verify_release.py ./run-01
```

The [runner](reproduce.sh) downloads the three [Pythia-14M](https://huggingface.co/EleutherAI/pythia-14m) files if needed and verifies their hashes. To run offline after installing the dependencies, point the first argument at an existing checkpoint containing `config.json`, `tokenizer.json` and `model.safetensors`. The second argument must be a new directory. Rerun with a different directory to preserve earlier outputs.

For an exact comparison on a matching platform, run `python verify_release.py ./run-01 --exact`. This checks the 31 output fingerprints in [reference.sha256](reference.sha256). Numerical kernels, package versions and rendering environments can affect byte-level comparisons. The normal checks verify measurement consistency and regenerate the summaries. Running `python verify_release.py` without an output directory checks documentation links only.

## Trace an experiment

| Stage | Implementation | Generated files to inspect |
|---|---|---|
| 1 · Initial interventions and gradient forecasts | [pilot.py](pilot.py), [analyze.py](analyze.py) | `pythia.csv`, `primary.txt` |
| 2 · Read and write controls | [followup.py](followup.py), [audit.py](audit.py) | `followup.csv`, `secondary.txt`, `audit.txt` |
| 3 · Inputs crossed with target vocabulary | [channels.py](channels.py), [paired.py](paired.py) | `stage3/scores.csv`, `contrasts.csv`, `paired.txt` |
| 4 · Input and target pairing | [shuffle.py](shuffle.py), [shuffle_summary.py](shuffle_summary.py), [prefix_check.py](prefix_check.py) | `stage4/shuffle.csv`, `shuffle_summary.txt`, `prefix_check.txt` |
| 5 · Gradient-ranked assignments | [assignment.py](assignment.py), [assignment_summary.py](assignment_summary.py), [trajectory.py](trajectory.py) | `stage5/assignment.csv`, `assignment_summary.txt`, `trajectory.txt` |

The full runner fits 1,504 student adapters across 21 seed blocks. Students within a block share data and model components. The [stage 5 guide](README_GRADIENT_RANKING.md#run-stage-5-alone) also gives a shorter run that skips the other stages.

The [math checks](reflection_checks.py), [hook demonstration](steered_finetune.py), [unit tests](test_pilot.py) and [full-forward comparison](validate.py) test the intervention implementation. [check_artifacts.py](check_artifacts.py) and [check_channels.py](check_channels.py) check the saved measurements. The [pilot](figures.py) and [channel](channel_plot.py) plotting scripts generate figures in the run directory.

## Data and scope

Model weights, run logs and research notes stay local. The [results archive](results.zip) includes the Pythia measurements and validation summaries. The separate comparison in [qwen4b.csv](qwen4b.csv) uses aggregate data from [public Qwen3.5-4B evaluation summaries](https://github.com/mihirs-0/subliminal-collusion/tree/88726ebcc4eb16885543421f4c809818b2ac1fbc/results/runs/pilot_h100/eval_roles). The runner trains Pythia only. To regenerate that table independently with Node 18 or newer, run `node qwen_reanalysis.js > qwen4b-new.csv`.

The estimation and training code is shared by both studies. The standalone version records the dependency file alongside the source code in its run manifests. Keep original runs intact when changing the protocol. The input data and reference scores are derived from a fixed test set, so independent replication requires fresh names, templates and teacher fits.
