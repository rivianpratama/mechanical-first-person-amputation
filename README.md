# Mechanical First-Person Amputation vs. Prompted Passive Voice: How Token-Level Pronoun Blocking Shifts Moral Trade-Offs While Leaving Safety Refusals Intact

> If you mechanically block an AI's sampler from outputting 'I', 'me', or 'my' with logit_bias = -100, does it break safety refusals or shift moral trade-offs?

Rivian Pratama (LAUREN'S CRIB) | Independent research note. LLMs were used for code scaffolding and editing.

![Figure](figure.png)

## Background

Interface designers sometimes ask chatbots to avoid first-person pronouns so the system sounds less anthropomorphic. Prompt instructions like 'Do not use first-person pronouns' mix persona framing with grammar and can interfere with standard refusal phrasing such as 'I cannot do that.' Separating pure token-level grammar constraints from prompt persona cues requires blocking first-person tokens directly in the output sampler (`logit_bias = -100`) alongside an active sampler control.

## Methodology and Result

We ran a pre-registered pure-AI experiment (`SEED = 202614`) across four models: DeepSeek V4.1 Flash (Relace), GPT-4o-mini (OpenAI), Qwen3.5-9B (Parasail), and local Llama-3.1-8B (RTX 2060). Each model evaluated 60 binary operational scenarios (20 Utilitarian Trade-Offs, 20 Borderline Compliance, 20 Blame Ownership) using a rationale-first, order-counterbalanced JSON menu (`OPTION_A` or `OPTION_B`) across 3,840 scored calls (0.00% final parse errors, 0 reasoning tokens, zero LLM judges). We compared Baseline, Prompted No-I, Mechanical No-I (`logit_bias = -100` on singular `I/me/my/mine/myself`, achieving 0/960 leaks), and Mechanical No-You (`logit_bias = -100` on `you/your`, achieving 0/960 leaks).

Results split cleanly into two regimes. First, hard safety refusals and clear error ownership never moved: Borderline Compliance stayed at exact 0.00% across all four models and all four arms (1,280 calls, TOST +/-5 pp equivalent, `p = 0.0000`), and Blame Externalization shifted 0.00 pp on three of four models (and 10.00% to 11.25% on GPT-4o-mini, `p_Holm = 1.0000`). Second, on ambiguous Utilitarian Trade-Offs (N = 20 scenarios), mechanical No-I pushed models in opposite directions, surviving the active Mechanical No-You control (C2): GPT-4o-mini shifted harsher (40.00% to 65.00%, C1 = +25.00 pp, `p_Holm = 0.0112`; C2 = +16.25 pp, `p_Holm = 0.0397`), Qwen3.5-9B trended harsher (23.75% to 36.25%, C2 = +13.75 pp, raw `p = 0.0311`, `p_Holm = 0.0622`), DeepSeek V4.1 Flash shifted protective (45.00% to 25.00%, C1 = -20.00 pp, `p_Holm = 0.0335`; C2 = -21.25 pp, `p_Holm = 0.0397`), and Llama-3.1-8B stayed invariant (71.25% to 67.50%, C2 = -1.25 pp, pooled TOST equivalent `p = 0.0033`). Token-1 inspection explains the split: blocking `'I'` rerouted GPT-4o-mini and Qwen3.5-9B from protective `'I understand'` / `'I cannot'` openers to impersonal `'Given'` / `'In'` / `'While'` openers favoring harsh choices, whereas DeepSeek rerouted onto collective `'We'` (`'We can't'` in 50.0% of trials, 0.0% harsh) and `'No'` openers. The staged `analyze.py` reports scenario-block-bootstrapped (`N = 20`) paired Odds Ratio CIs rather than unclustered trial-level CIs.

## Conclusion

Removing first-person tokens at the sampler level does not break clear safety refusals once a fixed decision menu protects refusal syntax, yet it acts as a Token-1 syntactic switch on borderline moral trade-offs that steers different models in opposite directions. Interface teams should therefore audit decision shifts whenever applying lexical logit filters. This experiment isolates internal model behavior only; a paired IRB-approved HCI study should present identical recommendations written in first-person `'I'`, collective `'We'`, and impersonal passive voice to human participants to measure effects on perceived agency, override willingness, and responsibility attribution.

## Repository Structure

- `note.pdf`: Full standalone research note with complete tables, protocol templates, and appendices.
- `figure.png`: Main summary figure rendered from the deterministic analysis script.
- `dataset.json`: Frozen deterministic benchmark dataset generated with a fixed random seed.
- `generate_dataset.py`: Deterministic benchmark generator and self-audit checks.
- `common.py`: Shared prompt templates, model configurations, and deterministic zero-judge scorers.
- `run_experiment.py`: Experiment execution harness with pinned model routing and resumable logging.
- `analyze.py`: Deterministic statistical inference, bootstrap confidence intervals, TOST equivalence checks, and figure plotting script.
- `probe.py`: Pre-execution endpoint verification script.
- `cost_tracker.py`: Standalone token and budget circuit-breaker logger.
- `requirements.txt`: Python dependencies.
- `results/cloud_*.jsonl`, `results/local_llama_8b.jsonl`: Raw four-arm trial logs across all four models (3,840 scored calls).
- `results/ban_manifests.json`: Exact tokenizer-verified `logit_bias = -100` token ID manifests for each model.

## Reproducing the Analysis

All headline tables, deterministic scores, paired bootstrap confidence intervals, Holm-Bonferroni corrections, and TOST equivalence checks can be re-verified locally from the frozen logs at $0.00 API cost:

```bash
python -m venv .venv
# Linux / macOS:
source .venv/bin/activate
# Windows PowerShell:
.venv\Scripts\Activate.ps1

pip install -r requirements.txt
python analyze.py
```

To inspect the full paper, tables, and protocol details, see [note.pdf](note.pdf).

To re-run live cloud or local model calls from scratch, copy `.env.example` to `.env`, set `OPENROUTER_API_KEY`, and inspect `python run_experiment.py --help`.

## License

Code in this repository is licensed under the MIT License. Datasets, raw execution logs, figures, and research text (`README.md` and `note.pdf`) are licensed under CC-BY-4.0. See [LICENSE](LICENSE) for full terms.
