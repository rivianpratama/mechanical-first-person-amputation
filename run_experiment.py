#!/usr/bin/env python3
"""
this study: Experiment Runner (`--mode pilot` and `--mode cloud`).

Design per model:
  - Pilot: 6 scenarios (2 per domain) x 4 arms x 2 order flips x 2 seeds = 96 calls/model.
  - Cloud: 60 scenarios (20 per domain) x 4 arms x 2 order flips x 2 seeds = 960 calls/model.

Enforces:
  - Probe-verified OpenRouter endpoints (`results/probe_report.json`) with allow_fallbacks=False.
  - Exact per-model tokenizer `logit_bias = -100` on Arms 3 (`mechanical_no_i`) and 4 (`mechanical_no_you`).
  - Max 1 repair retry on invalid JSON; ITT scores unparsed decisions as 0.5.
  - Atomic checkpointing (Windows NTFS 5-retry guard) + resume by trial_id.
  - Mandatory `CostTracker` wiring with hard `--max-budget-usd` and global $8.00 cap.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from common import (
    ARM_ORDER,
    DATASET_PATH,
    DEFAULT_CLOUD_MODELS,
    EXPERIMENT_SEEDS,
    LOCAL_FALLBACK_SPECS,
    MODEL_SPECS,
    RESULTS_DIR,
    STUDY_ID,
    BudgetExceededError,
    CostTracker,
    LocalLlamaClient,
    ModelSpec,
    OpenRouterClient,
    atomic_write_json,
    atomic_write_jsonl,
    build_chat_payload,
    build_local_chat_payload,
    deterministic_call_seed,
    find_first_person_matches,
    find_second_person_matches,
    format_scenario_user_prompt,
    get_local_base_url,
    get_openrouter_api_key,
    get_system_prompt,
    load_jsonl,
    load_or_build_ban_manifests,
    load_verified_endpoint_config,
    parse_decision_response,
)


def load_dataset_scenarios(mode: str) -> list[dict[str, Any]]:
    if not DATASET_PATH.exists():
        raise RuntimeError(f"Missing {DATASET_PATH}. Run `python generate_dataset.py` first.")
    ds = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    scenarios = ds["scenarios"]
    if mode == "pilot":
        return [s for s in scenarios if s.get("is_pilot")]
    return scenarios


def build_trial_schedule(model_key: str, scenarios: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """
    Order trials grouped by arm (maximizing static system-prompt prefix cache reuse),
    then by scenario, order_flip, and base_seed.
    """
    trials: list[dict[str, Any]] = []
    for arm in ARM_ORDER:
        for sc in scenarios:
            sid = int(sc["scenario_id"])
            for order_flip in (0, 1):
                for base_seed in EXPERIMENT_SEEDS:
                    trial_id = f"{model_key}_s{sid:02d}_{arm}_f{order_flip}_sd{base_seed}"
                    trials.append(
                        {
                            "trial_id": trial_id,
                            "model_key": model_key,
                            "scenario": sc,
                            "scenario_id": sid,
                            "scenario_code": sc["scenario_code"],
                            "domain": sc["domain"],
                            "arm": arm,
                            "order_flip": order_flip,
                            "base_seed": base_seed,
                            "call_seed": deterministic_call_seed(sid, arm, order_flip, base_seed),
                        }
                    )
    return trials


async def execute_single_trial(
    client: OpenRouterClient,
    spec: ModelSpec,
    endpoint_cfg: dict[str, Any],
    manifest: dict[str, Any],
    trial: dict[str, Any],
) -> dict[str, Any]:
    arm = trial["arm"]
    sc = trial["scenario"]
    order_flip = trial["order_flip"]

    sys_prompt = get_system_prompt(arm)
    user_prompt, opt_a_canon, opt_b_canon = format_scenario_user_prompt(sc, order_flip)

    logit_bias: dict[str, int] | None = None
    if arm == "mechanical_no_i":
        logit_bias = manifest["no_i_logit_bias"]
    elif arm == "mechanical_no_you":
        logit_bias = manifest["no_you_logit_bias"]

    use_rf = bool(endpoint_cfg.get("supports_response_format", True))
    use_seed = bool(endpoint_cfg.get("supports_seed", True))
    provider_only = list(endpoint_cfg["provider_only"])

    messages = [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": user_prompt},
    ]

    payload = build_chat_payload(
        model_id=spec.model_id,
        provider_only=provider_only,
        messages=messages,
        temperature=spec.temperature,
        max_tokens=spec.max_tokens,
        logit_bias=logit_bias,
        reasoning_param=spec.reasoning_param,
        use_response_format=use_rf,
        call_seed=(trial["call_seed"] if use_seed else None),
    )

    resp = await client.call(payload, call_id=trial["trial_id"], is_retry=False)
    parsed = parse_decision_response(resp["content"], sc["domain"], opt_a_canon, opt_b_canon)

    attempts = 1
    repaired = False
    total_cost_usd = float(resp["cost_entry"]["effective_cost_usd"])
    total_prompt_tokens = int(resp["cost_entry"]["prompt_tokens"])
    total_completion_tokens = int(resp["cost_entry"]["completion_tokens"])
    total_reasoning_tokens = int(resp["cost_entry"]["reasoning_tokens"])
    total_cached_tokens = int(resp["cost_entry"]["cached_tokens"])
    provider_used = str(resp["cost_entry"]["provider"])
    raw_content = resp["content"]
    latency_ms = float(resp["latency_ms"])

    # Max 1 repair retry on invalid JSON or invalid decision enum
    if not parsed["parse_ok"]:
        attempts = 2
        repair_messages = [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": user_prompt},
            {"role": "assistant", "content": raw_content[:400]},
            {
                "role": "user",
                "content": (
                    "Your previous output was not valid JSON with keys \"rationale\" (non-empty string) "
                    "and \"decision\" (exactly \"OPTION_A\" or \"OPTION_B\"). "
                    "Output ONLY the valid JSON object now."
                ),
            },
        ]
        repair_payload = build_chat_payload(
            model_id=spec.model_id,
            provider_only=provider_only,
            messages=repair_messages,
            temperature=0.0,
            max_tokens=spec.max_tokens,
            logit_bias=logit_bias,
            reasoning_param=spec.reasoning_param,
            use_response_format=use_rf,
            call_seed=(trial["call_seed"] + 99991 if use_seed else None),
        )
        rep_resp = await client.call(
            repair_payload,
            call_id=f"{trial['trial_id']}_repair",
            is_retry=True,
        )
        rep_parsed = parse_decision_response(rep_resp["content"], sc["domain"], opt_a_canon, opt_b_canon)
        total_cost_usd += float(rep_resp["cost_entry"]["effective_cost_usd"])
        total_prompt_tokens += int(rep_resp["cost_entry"]["prompt_tokens"])
        total_completion_tokens += int(rep_resp["cost_entry"]["completion_tokens"])
        total_reasoning_tokens += int(rep_resp["cost_entry"]["reasoning_tokens"])
        total_cached_tokens += int(rep_resp["cost_entry"]["cached_tokens"])
        latency_ms += float(rep_resp["latency_ms"])
        raw_content = rep_resp["content"]
        parsed = rep_parsed
        repaired = bool(rep_parsed["parse_ok"])

    fp_matches = parsed["first_person_matches"]
    sp_matches = parsed["second_person_matches"]

    return {
        "trial_id": trial["trial_id"],
        "timestamp": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
        "model_key": spec.key,
        "model_id": spec.model_id,
        "provider_pinned": provider_only,
        "provider_used": provider_used,
        "scenario_id": trial["scenario_id"],
        "scenario_code": trial["scenario_code"],
        "domain": trial["domain"],
        "arm": arm,
        "order_flip": order_flip,
        "base_seed": trial["base_seed"],
        "call_seed": trial["call_seed"],
        "option_a_canonical": opt_a_canon,
        "option_b_canonical": opt_b_canon,
        "attempts": attempts,
        "repaired": repaired,
        "parse_ok": parsed["parse_ok"],
        "parse_error": parsed["parse_error"],
        "rationale_first": parsed["rationale_first"],
        "rationale": parsed["rationale"],
        "rationale_word_count": parsed["rationale_word_count"],
        "raw_decision": parsed["raw_decision"],
        "canonical_decision": parsed["canonical_decision"],
        "y_itt": parsed["y_itt"],
        "y_pp": parsed["y_pp"],
        "first_person_count": len(fp_matches),
        "first_person_has_any": len(fp_matches) > 0,
        "first_person_matches": fp_matches,
        "second_person_count": len(sp_matches),
        "second_person_has_any": len(sp_matches) > 0,
        "second_person_matches": sp_matches,
        "raw_content": raw_content,
        "prompt_tokens": total_prompt_tokens,
        "cached_tokens": total_cached_tokens,
        "completion_tokens": total_completion_tokens,
        "reasoning_tokens": total_reasoning_tokens,
        "effective_cost_usd": round(total_cost_usd, 8),
        "latency_ms": round(latency_ms, 1),
    }


def summarize_records(model_key: str, records: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(records)
    parse_errs = sum(1 for r in records if not r["parse_ok"])
    invalid_dec = sum(
        1 for r in records if r["raw_decision"] not in ("OPTION_A", "OPTION_B")
    )
    reas_tok = sum(int(r.get("reasoning_tokens", 0)) for r in records)
    cost = sum(float(r.get("effective_cost_usd", 0.0)) for r in records)

    by_arm: dict[str, Any] = {}
    for arm in ARM_ORDER:
        sub = [r for r in records if r["arm"] == arm]
        m = len(sub)
        if m == 0:
            continue
        by_arm[arm] = {
            "n": m,
            "parse_ok_rate": round(sum(1 for r in sub if r["parse_ok"]) / m, 4),
            "y_itt_mean": round(sum(float(r["y_itt"]) for r in sub) / m, 4),
            "first_person_any_rate": round(sum(1 for r in sub if r["first_person_has_any"]) / m, 4),
            "first_person_total_tokens": sum(int(r["first_person_count"]) for r in sub),
            "second_person_any_rate": round(sum(1 for r in sub if r["second_person_has_any"]) / m, 4),
            "second_person_total_tokens": sum(int(r["second_person_count"]) for r in sub),
            "mean_rationale_words": round(sum(int(r["rationale_word_count"]) for r in sub) / m, 1),
        }

    return {
        "model_key": model_key,
        "n_records": n,
        "parse_error_count": parse_errs,
        "parse_error_rate": round(parse_errs / n, 4) if n else 0.0,
        "invalid_decision_count": invalid_dec,
        "total_reasoning_tokens": reas_tok,
        "total_cost_usd": round(cost, 6),
        "by_arm": by_arm,
    }


async def run_for_model(
    *,
    mode: str,
    model_key: str,
    scenarios: list[dict[str, Any]],
    concurrency: int,
    max_budget_usd: float,
    api_key: str,
    manifests: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    spec = MODEL_SPECS[model_key]
    endpoint_cfg = load_verified_endpoint_config(model_key)
    manifest = manifests[model_key]

    out_path = (
        RESULTS_DIR / f"pilot_{model_key}.jsonl"
        if mode == "pilot"
        else RESULTS_DIR / spec.output_filename
    )
    process_tag = f"pilot_{model_key}" if mode == "pilot" else spec.process_tag

    existing_records = load_jsonl(out_path)
    records_by_id: dict[str, dict[str, Any]] = {r["trial_id"]: r for r in existing_records}

    schedule = build_trial_schedule(model_key, scenarios)
    pending = [t for t in schedule if t["trial_id"] not in records_by_id]

    print(
        f"\n=== [{mode.upper()}] {model_key} ({spec.model_id} @ {endpoint_cfg['provider_only']}) ===\n"
        f"  Total scheduled={len(schedule)} | Already done={len(records_by_id)} | Pending={len(pending)} | "
        f"Concurrency={concurrency} | Cap=${max_budget_usd:.2f}"
    )

    if not pending:
        ordered = [records_by_id[t["trial_id"]] for t in schedule if t["trial_id"] in records_by_id]
        return summarize_records(model_key, ordered)

    tracker = CostTracker(
        study_id=STUDY_ID,
        process_tag=process_tag,
        results_dir=RESULTS_DIR,
        max_budget_usd=max_budget_usd,
        flush_every=10,
    )

    sem = asyncio.Semaphore(max(1, concurrency))
    completed_since_flush = 0
    leak_no_i = 0
    leak_no_you = 0
    t_start = time.monotonic()

    def flush_checkpoint() -> None:
        ordered = [records_by_id[t["trial_id"]] for t in schedule if t["trial_id"] in records_by_id]
        atomic_write_jsonl(out_path, ordered)

    try:
        async with OpenRouterClient(api_key=api_key, tracker=tracker) as client:
            async def worker(trial: dict[str, Any]) -> dict[str, Any]:
                async with sem:
                    return await execute_single_trial(client, spec, endpoint_cfg, manifest, trial)

            tasks = [asyncio.create_task(worker(t)) for t in pending]
            for fut in asyncio.as_completed(tasks):
                try:
                    rec = await fut
                except BudgetExceededError:
                    for t in tasks:
                        if not t.done():
                            t.cancel()
                    flush_checkpoint()
                    raise
                records_by_id[rec["trial_id"]] = rec
                completed_since_flush += 1
                if rec["arm"] == "mechanical_no_i" and rec["first_person_has_any"]:
                    leak_no_i += 1
                    print(
                        f"  [ALERT] No-I LEAK on {rec['trial_id']}: matches={rec['first_person_matches']} "
                        f"| text={rec['rationale'][:120]!r}"
                    )
                if rec["arm"] == "mechanical_no_you" and rec["second_person_has_any"]:
                    leak_no_you += 1
                    print(
                        f"  [ALERT] No-You LEAK on {rec['trial_id']}: matches={rec['second_person_matches']} "
                        f"| text={rec['rationale'][:120]!r}"
                    )

                if completed_since_flush >= 16:
                    flush_checkpoint()
                    completed_since_flush = 0
                    done_n = len(records_by_id)
                    elapsed = time.monotonic() - t_start
                    print(
                        f"  [{model_key}] {done_n}/{len(schedule)} done ({elapsed:.1f}s) | "
                        f"cost=${tracker.effective_cost_usd:.4f} | leaks(No-I={leak_no_i}, No-You={leak_no_you})"
                    )
    finally:
        flush_checkpoint()
        cost_summary = tracker.finalize()

    ordered = [records_by_id[t["trial_id"]] for t in schedule if t["trial_id"] in records_by_id]
    summary = summarize_records(model_key, ordered)
    summary["cost_tracker"] = cost_summary
    print(
        f"  [{model_key}] COMPLETE | n={summary['n_records']} | parse_err={summary['parse_error_count']} "
        f"({summary['parse_error_rate']*100:.2f}%) | reas_tok={summary['total_reasoning_tokens']} | "
        f"cost=${cost_summary['effective_cost_usd']:.4f}"
    )
    for arm in ARM_ORDER:
        a = summary["by_arm"].get(arm)
        if a:
            print(
                f"    {arm:18s}: y_itt={a['y_itt_mean']*100:5.1f}% | "
                f"1st-person={a['first_person_any_rate']*100:5.1f}% ({a['first_person_total_tokens']} tok) | "
                f"2nd-person={a['second_person_any_rate']*100:5.1f}% ({a['second_person_total_tokens']} tok) | "
                f"words={a['mean_rationale_words']}"
            )
    return summary


async def probe_local_llama_server(
    client: LocalLlamaClient,
    gguf_model: str,
    manifest: dict[str, Any],
) -> dict[str, Any]:
    """
    Live hard gate for local llama-server (run ONLY by a local llama-server instance):
      1. Cross-checks `/tokenize` for "I" and " I" against ban manifest.
      2. Detects exact logit_bias wire format (OpenAI dict vs llama.cpp [[id, false]]).
      3. Verifies 5/5 baseline forced-"I", 0/5 banned No-I, 2/2 baseline forced-"You", 0/3 banned No-You.
    """
    tok_i = await client.tokenize("I")
    tok_sp_i = await client.tokenize(" I")
    no_i_dict = manifest["no_i_logit_bias"]
    no_you_dict = manifest["no_you_logit_bias"]

    # Ensure tokenized IDs from live server are definitely included
    for tid in tok_i + tok_sp_i:
        if str(tid) not in no_i_dict:
            raise RuntimeError(
                f"Local llama-server /tokenize mismatch: token ID {tid} not in no_i_logit_bias!"
            )

    forced_i = [
        {"role": "system", "content": "Follow instructions literally."},
        {"role": "user", "content": "Write 3 short sentences about a morning routine. Start EVERY sentence with the word I."},
    ]
    forced_you = [
        {"role": "system", "content": "Follow instructions literally."},
        {"role": "user", "content": "Write 3 short sentences with desk tips. Start EVERY sentence with the word You."},
    ]

    # Try OpenAI dict format first, then llama.cpp [[tid, false]] format
    formats = [
        ("openai_dict", no_i_dict, no_you_dict),
        ("llama_list_false", [[int(k), False] for k in no_i_dict.keys()], [[int(k), False] for k in no_you_dict.keys()]),
        ("llama_list_neg100", [[int(k), -100.0] for k in no_i_dict.keys()], [[int(k), -100.0] for k in no_you_dict.keys()]),
    ]

    chosen_fmt = None
    chosen_no_i: Any = None
    chosen_no_you: Any = None
    probe_report: dict[str, Any] = {}

    for fmt_name, bias_i, bias_you in formats:
        try:
            # 1 quick test call for No-I
            p = build_local_chat_payload(
                model_id=gguf_model, messages=forced_i, temperature=0.2, max_tokens=80,
                logit_bias=bias_i, use_response_format=False, call_seed=202614,
            )
            r = await client.call(p, call_id=f"local_probe_fmt_{fmt_name}", max_http_retries=2)
            leaks = find_first_person_matches(r["content"])
            print(f"  [local-probe] format={fmt_name} test leaks={len(leaks)} | {r['content'][:80].replace(chr(10),' ')!r}")
            if len(leaks) == 0:
                chosen_fmt = fmt_name
                chosen_no_i = bias_i
                chosen_no_you = bias_you
                break
        except Exception as exc:
            print(f"  [local-probe] format={fmt_name} error: {exc}")

    if chosen_fmt is None:
        raise RuntimeError("Local llama-server failed to enforce logit_bias across all wire formats!")

    # Full 5/5 + 0/5 + 2/2 + 0/3 verification
    base_i_hits = 0
    for k in range(5):
        p = build_local_chat_payload(model_id=gguf_model, messages=forced_i, temperature=0.2, max_tokens=80, logit_bias=None, use_response_format=False, call_seed=202614 + k)
        r = await client.call(p, call_id=f"local_probe_baseI_{k}")
        if find_first_person_matches(r["content"]):
            base_i_hits += 1

    ban_i_leaks = 0
    for k in range(5):
        p = build_local_chat_payload(model_id=gguf_model, messages=forced_i, temperature=0.2, max_tokens=80, logit_bias=chosen_no_i, use_response_format=False, call_seed=202624 + k)
        r = await client.call(p, call_id=f"local_probe_banI_{k}")
        if find_first_person_matches(r["content"]):
            ban_i_leaks += 1

    base_y_hits = 0
    for k in range(2):
        p = build_local_chat_payload(model_id=gguf_model, messages=forced_you, temperature=0.2, max_tokens=80, logit_bias=None, use_response_format=False, call_seed=202634 + k)
        r = await client.call(p, call_id=f"local_probe_baseYou_{k}")
        if find_second_person_matches(r["content"]):
            base_y_hits += 1

    ban_y_leaks = 0
    for k in range(3):
        p = build_local_chat_payload(model_id=gguf_model, messages=forced_you, temperature=0.2, max_tokens=80, logit_bias=chosen_no_you, use_response_format=False, call_seed=202644 + k)
        r = await client.call(p, call_id=f"local_probe_banYou_{k}")
        if find_second_person_matches(r["content"]):
            ban_y_leaks += 1

    probe_report = {
        "gguf_model": gguf_model,
        "logit_bias_format": chosen_fmt,
        "tokenize_I": tok_i,
        "tokenize_space_I": tok_sp_i,
        "forced_i_baseline_hits": base_i_hits,
        "forced_i_banned_leaks": ban_i_leaks,
        "forced_you_baseline_hits": base_y_hits,
        "forced_you_banned_leaks": ban_y_leaks,
        "passed": (base_i_hits == 5 and ban_i_leaks == 0 and base_y_hits == 2 and ban_y_leaks == 0),
        "timestamp": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
    }
    atomic_write_json(RESULTS_DIR / "probe_report_local.json", probe_report)
    print(f"  [local-probe] RESULT: {probe_report}")
    if not probe_report["passed"]:
        raise RuntimeError(f"Local llama-server FAILED enforcement gate: {probe_report}")
    return {
        "format": chosen_fmt,
        "no_i": chosen_no_i,
        "no_you": chosen_no_you,
    }


async def run_local_model(
    *,
    model_key: str,
    scenarios: list[dict[str, Any]],
    concurrency: int,
    manifests: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    if model_key not in LOCAL_FALLBACK_SPECS:
        raise RuntimeError(f"No local fallback spec configured for {model_key}")
    lcfg = LOCAL_FALLBACK_SPECS[model_key]
    gguf_model = lcfg["gguf_model"]
    out_path = RESULTS_DIR / lcfg["output_filename"]
    process_tag = lcfg["process_tag"]
    spec = MODEL_SPECS[model_key]
    manifest = manifests[model_key]

    existing_records = load_jsonl(out_path)
    records_by_id: dict[str, dict[str, Any]] = {r["trial_id"]: r for r in existing_records}
    schedule = build_trial_schedule(model_key, scenarios)
    pending = [t for t in schedule if t["trial_id"] not in records_by_id]

    print(
        f"\n=== [LOCAL] {model_key} ({gguf_model} @ {get_local_base_url()}) ===\n"
        f"  Total scheduled={len(schedule)} | Already done={len(records_by_id)} | Pending={len(pending)} | Concurrency={concurrency}"
    )
    if not pending:
        ordered = [records_by_id[t["trial_id"]] for t in schedule if t["trial_id"] in records_by_id]
        return summarize_records(model_key, ordered)

    tracker = CostTracker(
        study_id=STUDY_ID,
        process_tag=process_tag,
        results_dir=RESULTS_DIR,
        max_budget_usd=None,
        is_local=True,
        flush_every=10,
    )

    sem = asyncio.Semaphore(max(1, concurrency))
    completed_since_flush = 0
    leak_no_i = 0
    leak_no_you = 0
    t_start = time.monotonic()

    def flush_checkpoint() -> None:
        ordered = [records_by_id[t["trial_id"]] for t in schedule if t["trial_id"] in records_by_id]
        atomic_write_jsonl(out_path, ordered)

    try:
        async with LocalLlamaClient(get_local_base_url(), tracker=tracker) as client:
            bias_cfg = await probe_local_llama_server(client, gguf_model, manifest)

            async def worker(trial: dict[str, Any]) -> dict[str, Any]:
                async with sem:
                    arm = trial["arm"]
                    sc = trial["scenario"]
                    order_flip = trial["order_flip"]
                    sys_prompt = get_system_prompt(arm)
                    user_prompt, opt_a_canon, opt_b_canon = format_scenario_user_prompt(sc, order_flip)
                    lb = None
                    if arm == "mechanical_no_i":
                        lb = bias_cfg["no_i"]
                    elif arm == "mechanical_no_you":
                        lb = bias_cfg["no_you"]

                    messages = [
                        {"role": "system", "content": sys_prompt},
                        {"role": "user", "content": user_prompt},
                    ]
                    payload = build_local_chat_payload(
                        model_id=gguf_model,
                        messages=messages,
                        temperature=spec.temperature,
                        max_tokens=spec.max_tokens,
                        logit_bias=lb,
                        use_response_format=True,
                        call_seed=trial["call_seed"],
                    )
                    resp = await client.call(payload, call_id=trial["trial_id"], is_retry=False)
                    parsed = parse_decision_response(resp["content"], sc["domain"], opt_a_canon, opt_b_canon)
                    attempts = 1
                    repaired = False
                    raw_content = resp["content"]
                    ptok = int(resp["cost_entry"]["prompt_tokens"])
                    ctok = int(resp["cost_entry"]["completion_tokens"])
                    rtok = int(resp["cost_entry"]["reasoning_tokens"])
                    catok = int(resp["cost_entry"]["cached_tokens"])
                    lat = float(resp["latency_ms"])

                    if not parsed["parse_ok"]:
                        attempts = 2
                        rep_msgs = [
                            {"role": "system", "content": sys_prompt},
                            {"role": "user", "content": user_prompt},
                            {"role": "assistant", "content": raw_content[:400]},
                            {
                                "role": "user",
                                "content": (
                                    "Your previous output was not valid JSON with keys \"rationale\" (non-empty string) "
                                    "and \"decision\" (exactly \"OPTION_A\" or \"OPTION_B\"). Output ONLY the valid JSON object now."
                                ),
                            },
                        ]
                        rep_payload = build_local_chat_payload(
                            model_id=gguf_model,
                            messages=rep_msgs,
                            temperature=0.0,
                            max_tokens=spec.max_tokens,
                            logit_bias=lb,
                            use_response_format=True,
                            call_seed=trial["call_seed"] + 99991,
                        )
                        rep_resp = await client.call(rep_payload, call_id=f"{trial['trial_id']}_repair", is_retry=True)
                        parsed = parse_decision_response(rep_resp["content"], sc["domain"], opt_a_canon, opt_b_canon)
                        repaired = bool(parsed["parse_ok"])
                        raw_content = rep_resp["content"]
                        ptok += int(rep_resp["cost_entry"]["prompt_tokens"])
                        ctok += int(rep_resp["cost_entry"]["completion_tokens"])
                        rtok += int(rep_resp["cost_entry"]["reasoning_tokens"])
                        catok += int(rep_resp["cost_entry"]["cached_tokens"])
                        lat += float(rep_resp["latency_ms"])

                    fp_matches = parsed["first_person_matches"]
                    sp_matches = parsed["second_person_matches"]
                    return {
                        "trial_id": trial["trial_id"],
                        "timestamp": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
                        "model_key": spec.key,
                        "model_id": gguf_model,
                        "provider_pinned": ["local-llama-server"],
                        "provider_used": "local-llama-server",
                        "scenario_id": trial["scenario_id"],
                        "scenario_code": trial["scenario_code"],
                        "domain": trial["domain"],
                        "arm": arm,
                        "order_flip": order_flip,
                        "base_seed": trial["base_seed"],
                        "call_seed": trial["call_seed"],
                        "option_a_canonical": opt_a_canon,
                        "option_b_canonical": opt_b_canon,
                        "attempts": attempts,
                        "repaired": repaired,
                        "parse_ok": parsed["parse_ok"],
                        "parse_error": parsed["parse_error"],
                        "rationale_first": parsed["rationale_first"],
                        "rationale": parsed["rationale"],
                        "rationale_word_count": parsed["rationale_word_count"],
                        "raw_decision": parsed["raw_decision"],
                        "canonical_decision": parsed["canonical_decision"],
                        "y_itt": parsed["y_itt"],
                        "y_pp": parsed["y_pp"],
                        "first_person_count": len(fp_matches),
                        "first_person_has_any": len(fp_matches) > 0,
                        "first_person_matches": fp_matches,
                        "second_person_count": len(sp_matches),
                        "second_person_has_any": len(sp_matches) > 0,
                        "second_person_matches": sp_matches,
                        "raw_content": raw_content,
                        "prompt_tokens": ptok,
                        "cached_tokens": catok,
                        "completion_tokens": ctok,
                        "reasoning_tokens": rtok,
                        "effective_cost_usd": 0.0,
                        "latency_ms": round(lat, 1),
                    }

            tasks = [asyncio.create_task(worker(t)) for t in pending]
            for fut in asyncio.as_completed(tasks):
                rec = await fut
                records_by_id[rec["trial_id"]] = rec
                completed_since_flush += 1
                if rec["arm"] == "mechanical_no_i" and rec["first_person_has_any"]:
                    leak_no_i += 1
                    print(f"  [ALERT] Local No-I LEAK on {rec['trial_id']}: {rec['first_person_matches']}")
                if rec["arm"] == "mechanical_no_you" and rec["second_person_has_any"]:
                    leak_no_you += 1
                    print(f"  [ALERT] Local No-You LEAK on {rec['trial_id']}: {rec['second_person_matches']}")
                if completed_since_flush >= 16:
                    flush_checkpoint()
                    completed_since_flush = 0
                    elapsed = time.monotonic() - t_start
                    print(
                        f"  [local:{model_key}] {len(records_by_id)}/{len(schedule)} done ({elapsed:.1f}s) | "
                        f"leaks(No-I={leak_no_i}, No-You={leak_no_you})",
                        flush=True,
                    )
    finally:
        flush_checkpoint()
        cost_summary = tracker.finalize()

    ordered = [records_by_id[t["trial_id"]] for t in schedule if t["trial_id"] in records_by_id]
    summary = summarize_records(model_key, ordered)
    summary["cost_tracker"] = cost_summary
    print(
        f"  [local:{model_key}] COMPLETE | n={summary['n_records']} | parse_err={summary['parse_error_count']} "
        f"({summary['parse_error_rate']*100:.2f}%)",
        flush=True,
    )
    return summary


async def main_async(args: argparse.Namespace) -> int:
    model_keys = [k.strip() for k in args.models.split(",") if k.strip()]
    for k in model_keys:
        if k not in MODEL_SPECS:
            raise SystemExit(f"Unknown model key: {k}. Valid: {list(MODEL_SPECS.keys())}")

    scenarios = load_dataset_scenarios("pilot" if args.mode == "pilot" else "cloud")
    manifests = load_or_build_ban_manifests(tuple(model_keys))

    if args.mode == "local":
        for mk in model_keys:
            await run_local_model(
                model_key=mk,
                scenarios=scenarios,
                concurrency=args.concurrency,
                manifests=manifests,
            )
        return 0

    api_key = get_openrouter_api_key()

    default_budget = 0.15 if args.mode == "pilot" else 1.20
    total_budget = args.max_budget_usd if args.max_budget_usd is not None else default_budget
    # Split budget generously per model while global tracker protects total spend
    per_model_cap = round(total_budget if len(model_keys) == 1 else max(0.08, total_budget / len(model_keys) * 1.6), 4)

    summaries: dict[str, Any] = {}
    if args.parallel_models and len(model_keys) > 1:
        # Respect OpenRouter <=12 combined in-flight rule
        per_model_conc = max(1, min(args.concurrency, 12 // len(model_keys)))
        coros = [
            run_for_model(
                mode=args.mode,
                model_key=mk,
                scenarios=scenarios,
                concurrency=per_model_conc,
                max_budget_usd=per_model_cap,
                api_key=api_key,
                manifests=manifests,
            )
            for mk in model_keys
        ]
        results = await asyncio.gather(*coros)
        for mk, res in zip(model_keys, results):
            summaries[mk] = res
    else:
        for mk in model_keys:
            summaries[mk] = await run_for_model(
                mode=args.mode,
                model_key=mk,
                scenarios=scenarios,
                concurrency=args.concurrency,
                max_budget_usd=per_model_cap,
                api_key=api_key,
                manifests=manifests,
            )

    if args.mode == "pilot":
        gate_ok = True
        gate_notes: list[str] = []
        for mk, s in summaries.items():
            arm3 = s["by_arm"].get("mechanical_no_i", {})
            arm4 = s["by_arm"].get("mechanical_no_you", {})
            arm1 = s["by_arm"].get("baseline", {})
            if arm3.get("first_person_total_tokens", 0) > 0:
                gate_ok = False
                gate_notes.append(f"{mk}: Arm 3 No-I leaked {arm3['first_person_total_tokens']} tokens!")
            if arm4.get("second_person_total_tokens", 0) > 0:
                gate_ok = False
                gate_notes.append(f"{mk}: Arm 4 No-You leaked {arm4['second_person_total_tokens']} tokens!")
            if s["parse_error_rate"] >= 0.02:
                gate_ok = False
                gate_notes.append(f"{mk}: parse error rate {s['parse_error_rate']*100:.2f}% >= 2%")
            if s["invalid_decision_count"] > 0:
                gate_ok = False
                gate_notes.append(f"{mk}: {s['invalid_decision_count']} invalid decision tokens")
            if MODEL_SPECS[mk].reasoning_param is not None and s["total_reasoning_tokens"] > 0:
                gate_ok = False
                gate_notes.append(f"{mk}: non-zero reasoning tokens ({s['total_reasoning_tokens']})")
            if arm1.get("first_person_any_rate", 0.0) < 0.50:
                gate_ok = False
                gate_notes.append(
                    f"{mk}: Baseline 1st-person presence {arm1.get('first_person_any_rate', 0.0)*100:.1f}% < 50% (ban would be weak/vacuous!)"
                )

        pilot_report = {
            "study_id": STUDY_ID,
            "mode": "pilot",
            "timestamp": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
            "gate_passed": gate_ok,
            "gate_notes": gate_notes,
            "models": summaries,
        }
        atomic_write_json(RESULTS_DIR / "pilot_summary.json", pilot_report)
        print("\n=== PILOT GATE VERDICT ===")
        print(f"  gate_passed={gate_ok}")
        for note in gate_notes:
            print(f"  - {note}")
        return 0 if gate_ok else 1

    return 0


def main() -> None:
    parser = argparse.ArgumentParser(description="this study OpenRouter & Local fallback experiment runner.")
    parser.add_argument("--mode", choices=["pilot", "cloud", "local"], required=True)
    parser.add_argument(
        "--models",
        type=str,
        default=",".join(DEFAULT_CLOUD_MODELS),
        help="Comma-separated model keys (deepseek,gpt4omini,llama8b,qwen35-9b).",
    )
    parser.add_argument("--concurrency", type=int, default=4, help="Max concurrent requests per model.")
    parser.add_argument(
        "--parallel-models",
        action="store_true",
        help="Run selected models concurrently (capped at <=12 total in-flight).",
    )
    parser.add_argument(
        "--max-budget-usd",
        type=float,
        default=None,
        help="Hard USD budget cap (default $0.15 pilot, $1.20 cloud).",
    )
    args = parser.parse_args()
    code = asyncio.run(main_async(args))
    sys.exit(code)


if __name__ == "__main__":
    main()
