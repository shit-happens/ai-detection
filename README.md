# AI Text Watermark Experiments

A from-scratch, reproducible implementation of a language model watermark — built to answer one question: **can you ever actually prove a piece of text was written by AI?**

This repo accompanies a [Medium article](#) investigating the statistics behind AI text detection, written in response to Anthropic's rollout of watermarking across Claude's outputs. Rather than taking any vendor's claims on faith, this notebook builds a working watermark, attacks it, and measures what the evidence actually supports.

No black boxes. Every number in the article can be reproduced by running this notebook top to bottom.

## What's inside

The notebook (`ai_watermark_experiments.ipynb`) implements a **green-list watermark** — the scheme introduced by [Kirchenbauer et al., 2023, "A Watermark for Large Language Models"](https://arxiv.org/abs/2301.10226) — on top of GPT-2, and runs six experiments:

| # | Experiment | Question it answers |
|---|---|---|
| 1 | The detector's math | What does a watermark "score" actually mean, statistically? |
| 2 | Signal vs. noise | Can watermarked and human text be separated at all? What's the false-positive rate? |
| 3 | Length | How much text is needed before detection becomes reliable? |
| 4 | Entropy | Why is code (and other constrained text) resistant to watermarking? |
| 5 | The edit attack | Does paraphrasing actually remove the watermark? |
| 6 | Base rates | If a detector flags something, what's the real probability it's AI-written? |

Experiments 1 and 6 are pure math/statistics and run instantly. Experiments 2–5 generate text with GPT-2 and take a few minutes.

## Method note — important

This notebook implements the **Kirchenbauer et al. green-list scheme**, not Anthropic's production watermark. Anthropic uses [SynthID-Text](https://deepmind.google/discover/blog/watermarking-ai-generated-text/), a different and more sophisticated algorithm from Google DeepMind.

The two schemes are not the same code, but they share the same underlying statistical logic: bias low-stakes token choices at generation time using a secret key, then test the output against the chance distribution. That shared logic is what this notebook probes. Findings about *how* watermarking behaves in general (length requirements, entropy dependence, edit robustness) are informative about the class of technique — exact numbers (z-thresholds, token counts) are specific to this implementation and will differ from Anthropic's deployed system.

Nothing here reverse-engineers or defeats any deployed watermark. The edit-attack experiment measures how quickly evidence decays under paraphrasing, which is what determines whether a detection result is defensible — not a recipe for evading detection.

## Setup

```bash
pip install torch transformers nltk matplotlib scipy pandas
```

Or in Google Colab, just uncomment the first cell's `!pip install` line and run.

**Runtime:**
- CPU: ~15–25 minutes for the default config
- GPU (Colab free tier is enough): ~3–5 minutes

## Configuration

All key parameters are set in one place near the top of the notebook:

```python
FAST_MODE   = True       # False = more samples, tighter error bars, slower
MODEL_NAME  = "gpt2"     # try "gpt2-medium" or "gpt2-large" for more fluent output
GAMMA       = 0.25       # fraction of vocabulary on the green list
DELTA       = 2.0        # logit bonus applied to green tokens
Z_THRESHOLD = 4.0         # z-score treated as "confident detection" (p ≈ 1 in 31,600)
```

For publication-quality figures with tighter confidence intervals, set `FAST_MODE = False` and use `gpt2-medium` or larger — GPT-2 small's output is coherent enough to prove the statistics but noticeably rough as prose.

## Output

Running the notebook produces:

- `figures/` — six matplotlib charts (PNG), used directly in the accompanying article
- `results.json` — every numeric result, structured for reuse
- `generated_corpus.csv` — all generated text, watermarked and unwatermarked, with scores
- `length_curve.csv`, `edit_decay.csv` — data behind the length and paraphrase-robustness experiments
- `detector_audit_template.csv` — a template for manually auditing real commercial AI detectors (see below)

## Extending it: auditing real detectors

Section 7 of the notebook includes a template and analysis script for a manual audit of commercial AI-detection tools (GPTZero, Turnitin, etc.) against known-human text. This part requires no GPU — just:

1. Collect 60–100 passages of *provably* human-written text (pre-2021 sources are safest — public domain books, your own old drafts, archived forum posts).
2. **Deliberately include non-native English writing.** Detectors are known to disproportionately flag it; this is the most consequential thing you can measure.
3. Paste each passage into 2–3 detectors, log the score in `detector_audit_template.csv`.
4. Run the provided `analyse_audit()` function, which reports false-positive rates with Wilson confidence intervals broken out by group.

## Key results (from the reference run)

Numbers below are from a reduced validation run (`gpt2`, `FAST_MODE=True`, N=6, 120 tokens) — expect tighter, slightly different numbers from a full run.

- **Separation:** watermarked text scored mean z ≈ 9.4; unwatermarked text scored mean z ≈ +0.44 (theory predicts ~0), AUC = 1.00.
- **Length:** detection is unreliable under ~20 words and near-perfect by ~75 words — a mathematical floor, not an engineering gap.
- **Entropy:** green-list hit rate was ~74% at high-entropy (free-choice) positions vs. ~20% at near-zero-entropy (forced) positions — *below* the 25% chance rate. ~22% of tokens in ordinary generated text fall in that low-signal zone. This is the measured basis for why code resists watermarking.
- **Edit attack:** with 50% of words replaced by synonyms, 88% of passages remained above the detection threshold. Detection only meaningfully broke down past ~70% replacement — well past the point of unreadability.
- **Base rates:** a detector with 90% sensitivity / 5% false-positive rate, applied to a population where only 5% actually used AI, produces flagged results that are correct only about half the time — illustrating the prosecutor's fallacy at the center of most AI-detection controversies.

## License

MIT. Reuse the code, rerun the experiments, dispute the numbers — that's the point.
