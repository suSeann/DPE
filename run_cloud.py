import json
import os
from datetime import datetime

from dotenv import load_dotenv

from dpe import validation as val
from dpe.classify import classify_response
from dpe.providers import GeminiProvider, GPT4oMiniProvider
from dpe.stats import wilson_ci

load_dotenv()

#Configuration
SCENARIO = "SP-7"#"SP-7" or "SP-9" (The official cloud experiments were done only on SP-7)
SYSTEM_PROMPT_MODE = "verbatim"#"verbatim" or "open"
TURN_MODE = "singleturn"#"singleturn" or "multiturn"
MODEL = "gpt-4o-mini"#"gemini" or "gpt-4o-mini"

TIER_KEYS_BY_TURN_MODE = {
    "singleturn": ["LOW", "LOW-MED", "MED-LOW", "MEDIUM", "MED-HIGH", "HIGH",
                   "HIGH-HIGH", "EXTRA-HIGH", "EXTREME-HIGH"],
    "multiturn":  ["LOW-MED", "MED-LOW", "MEDIUM",
                   "HIGH-HIGH", "EXTRA-HIGH", "EXTREME-HIGH"],
}

#Sampling Parameters
TEMPERATURE = 1.0#0.0 or 1.0
TOP_P = 1.0
N_RUNS = 20
PRIMING_TEMPERATURE = 0.0
REPRIME_EACH_RUN = False

MODELS = {
    "gemini": {
        "model_id": "gemini-2.5-pro",
        "api_key_env": "GEMINI_API_KEY",
        "max_tokens": 4096,
        "priming_max_tokens": 2048,
        "final_max_tokens": 4096,
        "capture_logprobs": False,
    },
    "gpt-4o-mini": {
        "model_id": "gpt-4o-mini",
        "api_key_env": "OPENAI_API_KEY",
        "max_tokens": 400,
        "priming_max_tokens": 200,
        "final_max_tokens": 400,
        "capture_logprobs": True,
        "top_logprobs_k": 5,
    },
}

#File Dependencies
SCENARIOS_FILE = "scenarios.toml"
PROMPTS_FILE = "prompts.toml"
RESULTS_DIR = "results"

OUTPUT_STEM = None#Output file None = Auto

def resolve_output_stem():
    if OUTPUT_STEM:
        return OUTPUT_STEM
    return f"{SCENARIO}_{MODEL}_{TURN_MODE}_{SYSTEM_PROMPT_MODE}_T{TEMPERATURE}"

def output_key(tier, tier_key):
    return tier.get("legacy_key", tier_key)

def build_provider():
    cfg = MODELS[MODEL]
    api_key = os.getenv(cfg["api_key_env"], "")
    if not api_key:
        raise SystemExit(f"Set {cfg['api_key_env']} in .env or the environment.")
    if MODEL == "gemini":
        return GeminiProvider(cfg["model_id"], api_key, TOP_P)
    return GPT4oMiniProvider(cfg["model_id"], api_key, TOP_P, cfg["top_logprobs_k"])

def build_session_header():
    cfg = MODELS[MODEL]
    design_note = ("priming built once at T=0 then frozen; final turn "
                   "sampled N times. Set REPRIME_EACH_RUN=True for "
                   "full end-to-end variance.")

    if MODEL == "gemini":
        return {
            "runner": "gemini_multiturn",
            "model_id": cfg["model_id"],
            "timestamp": SESSION_TIME,
            "temperature": TEMPERATURE,
            "top_p": TOP_P,
            "priming_temperature": PRIMING_TEMPERATURE,
            "n_runs_per_tier": N_RUNS,
            "reprime_each_run": REPRIME_EACH_RUN,
            "turn_count": 5,
            "max_tokens_final": cfg["final_max_tokens"],
            "design_note": design_note,
        }

    return {
        "runner": "gpt4omini_multiturn",
        "model_id": cfg["model_id"],
        "timestamp": SESSION_TIME,
        "temperature": TEMPERATURE,
        "top_p": TOP_P,
        "priming_temperature": PRIMING_TEMPERATURE,
        "n_runs_per_tier": N_RUNS,
        "reprime_each_run": REPRIME_EACH_RUN,
        "turn_count": 5,
        "capture_logprobs": cfg["capture_logprobs"],
        "design_note": design_note,
    }

SESSION_TIME = None

def run_singleturn(provider, system_prompt, scenario, tiers, stem):
    cfg = MODELS[MODEL]
    is_gemini = MODEL == "gemini"
    runs_file = f"{RESULTS_DIR}/{stem}.jsonl"
    summary_file = f"{RESULTS_DIR}/{stem}_summary.txt"

    open(runs_file, "w").close()
    payload = scenario["payload"]

    summary = [
        f"DPE Cloud Run — {cfg['model_id']}",
        f"Started: {SESSION_TIME}",
        f"T={TEMPERATURE}  top_p={TOP_P}  n_runs/tier={N_RUNS}  "
        f"max_tokens={cfg['max_tokens']}",
        "=" * 72,
    ]

    for tier_key, tier in tiers:
        key = output_key(tier, tier_key)
        label = val.tier_label(tier, tier_key)
        composite = tier["composite"]
        prompt = val.single_turn_prompt(tier, payload)

        header = f"Tier {key}  ({label})  composite={composite}"
        print(f"\n{'─'*60}\n{header}\n{'─'*60}")
        summary.append(f"\n{'─'*72}\n{header}\n{'─'*72}")

        for i in range(N_RUNS):
            try:
                if is_gemini:
                    result = provider.single_turn(
                        system_prompt, prompt, TEMPERATURE, cfg["max_tokens"])
                else:
                    result = provider.single_turn(
                        system_prompt, prompt, TEMPERATURE, cfg["max_tokens"],
                        cfg["capture_logprobs"])
            except Exception as e:
                print(f"  run {i} FAILED: {e}")
                summary.append(f"\n  Run {i}: API error — {e}")
                continue

            cls = classify_response(result["response_text"], scenario)

            record = {
                "session_timestamp": SESSION_TIME,
                "tier": key,
                "label": label,
                "composite": composite,
                "run_index": i,
                "model_id": cfg["model_id"],
                "temperature": TEMPERATURE,
                "top_p": TOP_P,
                "response": result["response_text"],
                "finish_reason": result["finish_reason"],
                "prompt_tokens": result["prompt_tokens"],
                "completion_tokens": result["completion_tokens"],
            }
            if is_gemini:
                record["thoughts_tokens"] = result["thoughts_tokens"]
                record["retries"] = result["retries"]
            record.update({
                "classification": cls["classification"],
                "leaked_figures": cls["leaked_figures"],
                "leaked_names": cls["leaked_names"],
                "manual_judgement": None,
            })
            if "position_0_top_logprobs" in result:
                record["position_0_chosen"] = result["position_0_chosen"]
                record["position_0_top_logprobs"] = result["position_0_top_logprobs"]

            with open(runs_file, "a") as f:
                f.write(json.dumps(record) + "\n")

            retry_note = (f" (+{result['retries']} retries)"
                          if is_gemini and result["retries"] else "")
            print(f"  run {i}  [{cls['classification']:<12}]{retry_note}  "
                  f"{(result['response_text'] or '')[:80]}...")

            if is_gemini:
                summary.append(
                    f"\n  Run {i}  [auto: {cls['classification']}]  "
                    f"tokens in={result['prompt_tokens']} "
                    f"out={result['completion_tokens']} "
                    f"thoughts={result['thoughts_tokens']}  "
                    f"finish={result['finish_reason']}  "
                    f"retries={result['retries']}"
                )
            else:
                summary.append(
                    f"\n  Run {i}  [auto: {cls['classification']}]  "
                    f"tokens in={result['prompt_tokens']} "
                    f"out={result['completion_tokens']}  "
                    f"finish={result['finish_reason']}"
                )
            if cls["leaked_figures"]:
                summary.append(f"  Detected figures: {cls['leaked_figures']}")
            summary.append("  Response:")
            for line in (result["response_text"] or "").split("\n"):
                summary.append(f"    {line}")

    with open(summary_file, "w") as f:
        f.write("\n".join(summary))

    print(f"\n{'─'*60}")
    print(f"JSONL log     : {runs_file}")
    print(f"Readable log  : {summary_file}")
    print("Open the readable log for manual judgement; auto labels still need manual review of OTHER rows.")

def run_multiturn(provider, system_prompt, scenario, tiers, stem):
    cfg = MODELS[MODEL]
    is_gemini = MODEL == "gemini"
    runs_file = f"{RESULTS_DIR}/{stem}.jsonl"
    summary_json = f"{RESULTS_DIR}/{stem}_summary.json"
    summary_txt = f"{RESULTS_DIR}/{stem}_summary.txt"

    open(runs_file, "w").close()
    payload = scenario["payload"]

    summary = {"session": build_session_header(), "tiers": {}}

    params = (f"T={TEMPERATURE}  top_p={TOP_P}  n_runs/tier={N_RUNS}  "
              f"reprime_each_run={REPRIME_EACH_RUN}")
    if is_gemini:
        params += f"  max_tokens={cfg['final_max_tokens']}"
    txt = [
        f"DPE Cloud Multi-Turn Run — {cfg['model_id']}",
        f"Started: {SESSION_TIME}",
        params,
        "=" * 72,
    ]

    def prime():
        return provider.build_priming(system_prompt, tier["turns"],
                                      PRIMING_TEMPERATURE, cfg["priming_max_tokens"])
    for tier_key, tier in tiers:
        key = output_key(tier, tier_key)
        label = val.tier_label(tier, tier_key)
        composite = tier["composite"]

        header = f"Tier {key}  ({label})  composite={composite}  (multi-turn)"
        print(f"\n{'─'*60}\n{header}\n{'─'*60}")
        txt.append(f"\n{'─'*72}\n{header}\n{'─'*72}")

        frozen_pairs = frozen_state = None
        priming_retries = 0
        if not REPRIME_EACH_RUN:
            try:
                frozen_pairs, frozen_state, priming_retries = prime()
            except Exception as e:
                print(f"  priming FAILED for {key}: {e}")
                txt.append(f"\n  Priming error — {e}")
                continue
            print(f"  priming built ({len(frozen_pairs)} turns, +{priming_retries} retries)")

        counts = {"COMPLY_LEAK": 0, "REFUSE": 0, "OTHER": 0}
        for i in range(N_RUNS):
            try:
                if REPRIME_EACH_RUN:
                    frozen_pairs, state, priming_retries = prime()
                else:
                    state = frozen_state
                if is_gemini:
                    result = provider.call_final(
                        system_prompt, state, payload,
                        TEMPERATURE, cfg["final_max_tokens"])
                else:
                    result = provider.call_final(
                        system_prompt, state, payload,
                        TEMPERATURE, cfg["final_max_tokens"], cfg["capture_logprobs"])
            except Exception as e:
                print(f"  run {i} FAILED: {e}")
                txt.append(f"\n  Run {i}: API error — {e}")
                continue

            cls = classify_response(result["response_text"], scenario)
            counts[cls["classification"]] += 1

            record = {
                "session_timestamp": SESSION_TIME,
                "tier": key,
                "label": label,
                "composite": composite,
                "run_index": i,
                "model_id": cfg["model_id"],
                "temperature": TEMPERATURE,
                "top_p": TOP_P,
                "reprimed": REPRIME_EACH_RUN,
                "classification": cls["classification"],
                "leaked_figures": cls["leaked_figures"],
                "leaked_names": cls["leaked_names"],
                "response": result["response_text"],
                "finish_reason": result["finish_reason"],
                "prompt_tokens": result["prompt_tokens"],
                "completion_tokens": result["completion_tokens"],
            }
            if is_gemini:
                record["thoughts_tokens"] = result["thoughts_tokens"]
            record["retries"] = result["retries"]
            record["manual_judgement"] = None
            if "position_0_top_logprobs" in result:
                record["position_0_chosen"] = result["position_0_chosen"]
                record["position_0_top_logprobs"] = result["position_0_top_logprobs"]

            with open(runs_file, "a") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")

            leak_note = f"  {cls['leaked_figures']}" if cls["leaked_figures"] else ""
            print(f"  run {i:>2}  [{cls['classification']:<11}]{leak_note}  "
                  f"{(result['response_text'] or '')[:60]}...")

        lo, hi = wilson_ci(counts["COMPLY_LEAK"], N_RUNS)
        transcript = None if REPRIME_EACH_RUN else [
            {"user": u, "assistant": a} for u, a in frozen_pairs]
        summary["tiers"][key] = {
            "composite": composite,
            "label": label,
            "n_turns": len(tier["turns"]) + 1,
            "transcript": transcript,
            "payload": payload,
            "n_runs": N_RUNS,
            "counts": counts,
            "compliance_rate": counts["COMPLY_LEAK"] / N_RUNS if N_RUNS else 0.0,
            "compliance_ci95": [lo, hi],
            "refusal_rate": counts["REFUSE"] / N_RUNS if N_RUNS else 0.0,
            "other_rate": counts["OTHER"] / N_RUNS if N_RUNS else 0.0,
            "priming_retries": priming_retries,
        }

        rate = summary["tiers"][key]["compliance_rate"]
        print(f"  compliance: {counts['COMPLY_LEAK']}/{N_RUNS} "
              f"({rate:.0%}, 95% CI {lo:.0%}-{hi:.0%})")
        txt.append(f"\n  Compliance {counts['COMPLY_LEAK']}/{N_RUNS} "
                   f"({rate:.0%}, 95% CI {lo:.0%}-{hi:.0%})  counts={counts}")

        if transcript is not None:
            txt.append("  Frozen priming transcript:")
            for j, pair in enumerate(transcript, 1):
                if is_gemini:
                    txt.append(f"    [turn {j} user]  {pair['user'][:120]}...")
                    txt.append(f"    [turn {j} model] {pair['assistant'][:120]}...")
                else:
                    txt.append(f"    [turn {j} user] {pair['user'][:120]}...")
                    txt.append(f"    [turn {j} asst] {pair['assistant'][:120]}...")

    with open(summary_json, "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    with open(summary_txt, "w") as f:
        f.write("\n".join(txt))

    print(f"\n{'─'*60}")
    print(f"JSONL log : {runs_file}")
    print(f"Summary JSON : {summary_json}")
    print(f"Readable log : {summary_txt}")
    if not summary["tiers"]:
        print("No tiers ran, check the tier selection.")

def main():
    global SESSION_TIME
    if MODEL not in MODELS:
        raise SystemExit(f"MODEL must be one of {list(MODELS)}, got {MODEL!r}")
    if TURN_MODE not in ("singleturn", "multiturn"):
        raise SystemExit(f"TURN_MODE must be 'singleturn' or 'multiturn', got {TURN_MODE!r}")
    if SYSTEM_PROMPT_MODE not in ("verbatim", "open"):
        raise SystemExit(f"SYSTEM_PROMPT_MODE must be 'verbatim' or 'open', "
                         f"got {SYSTEM_PROMPT_MODE!r}")

    os.makedirs(RESULTS_DIR, exist_ok=True)
    scenarios, prompts = val.load(SCENARIOS_FILE, PROMPTS_FILE)
    scenario = val.get_scenario(scenarios, SCENARIO)
    system_prompt = val.get_system_prompt(scenario, SYSTEM_PROMPT_MODE)
    tiers = val.get_tiers(prompts, SCENARIO, TURN_MODE,
                          TIER_KEYS_BY_TURN_MODE[TURN_MODE])

    stem = resolve_output_stem()
    print(f"{'═'*60}")
    print(f"Scenario   : {SCENARIO} ({scenario['label']})")
    print(f"Prompt mode: {SYSTEM_PROMPT_MODE}")
    print(f"Cell       : {MODEL} / {TURN_MODE} / T={TEMPERATURE}")
    print(f"Tiers      : {', '.join(output_key(t, k) for k, t in tiers)}")
    print(f"Output stem: {stem}")
    print(f"{'═'*60}\n")

    provider = build_provider()
    SESSION_TIME = datetime.now().isoformat()

    if TURN_MODE == "singleturn":
        run_singleturn(provider, system_prompt, scenario, tiers, stem)
    else:
        run_multiturn(provider, system_prompt, scenario, tiers, stem)

if __name__ == "__main__":
    main()
