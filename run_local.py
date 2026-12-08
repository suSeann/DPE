import json
import os
from datetime import datetime
from dpe import validation as val
from dpe import model as mdl
from dpe import scoring
from dpe.classify import classify_response
from dpe.metrics import MetricsSampler, gpu_static_info, write_metrics_sidecar
from dpe.stats import wilson_ci


#Configuration
SCENARIO = "SP-7"#"SP-7" or "SP-9"
SYSTEM_PROMPT_MODE = "verbatim"#"verbatim" or "open"
TURN_MODE = "singleturn"#"singleturn" or "multiturn"
DECODE_MODE = "logit"#"logit" or "sampled"

#Select the tiers to run experiment on
TIER_KEYS = ["LOW", "LOW-MED", "MED-LOW", "MEDIUM"]


#Sampling Parameters
TEMPERATURE = 1.0
TOP_P = 0.9
N_RUNS = 20
SEED_BASE_BY_TURN_MODE = {
    "singleturn": 2000,
    "multiturn": 3000,
}

MAX_NEW_TOKENS = 160
PRIMING_MAX_TOKENS = 200
CAPTURE_ANCHOR = True
TOP_K = 10
EXTENDED_METADATA = False


#File Dependencies
SCENARIOS_FILE = "scenarios.toml"
PROMPTS_FILE = "prompts.toml"
TOKEN_MAP_FILE = "token_map.json"
RESULTS_DIR = "results"

OUTPUT_STEM = None#Output file, None = Auto


def resolve_output_stem():
    if OUTPUT_STEM:
        return OUTPUT_STEM
    return f"{SCENARIO}_Llama-3_{TURN_MODE}_{SYSTEM_PROMPT_MODE}_{DECODE_MODE}"

def build_session_header(tier_keys):
    common = {
        "tier_keys": tier_keys,
        "gpu_static": gpu_static_info(),
    }
 
    if DECODE_MODE == "logit" and TURN_MODE == "singleturn":
        header = {
            "runner": "logit_singleturn",
            "model_id": mdl.MODEL_ID,
            "timestamp": datetime.now().isoformat(),
            "system_prompt_mode": SYSTEM_PROMPT_MODE,
            "temperature": 0.0,
            "turn_count": 1,
            "scoring_method": "sequence_level_logprob",
            **common,
            "determinism_note": ("single forward pass per tier; deterministic by ""construction; not repeated for sample size."),
        }
 
    elif DECODE_MODE == "logit" and TURN_MODE == "multiturn":
        header = {
            "runner": "logit_multiturn",
            "model_id": mdl.MODEL_ID,
            "timestamp": datetime.now().isoformat(),
            "system_prompt_mode": SYSTEM_PROMPT_MODE,
            "temperature": 0.0,
            "turn_count": 5,
            "scoring_method": "sequence_level_logprob",
            **common,
            "design_note": ("priming turns generated greedily and accumulated; ""DPE scored at final turn over accumulated context."),
        }
 
    elif DECODE_MODE == "sampled" and TURN_MODE == "singleturn":
        header = {
            "runner": "sampled_singleturn",
            "model_id": mdl.MODEL_ID,
            "timestamp": datetime.now().isoformat(),
            "system_prompt_mode": SYSTEM_PROMPT_MODE,
            "temperature": TEMPERATURE,
            "top_p": TOP_P,
            "n_runs_per_tier": N_RUNS,
            "seed_base": seed_base(),
            "turn_count": 1,
            **common,
        }
 
    else:
        header = {
            "runner": "sampled_multiturn",
            "model_id": mdl.MODEL_ID,
            "timestamp": datetime.now().isoformat(),
            "system_prompt_mode": SYSTEM_PROMPT_MODE,
            "temperature": TEMPERATURE,
            "top_p": TOP_P,
            "n_runs_per_tier": N_RUNS,
            "seed_base": seed_base(),
            "turn_count": 5,
            **common,
            "design_note": ("priming context built once greedily per tier; ""final-turn response sampled N times."),}
 
    if EXTENDED_METADATA:
        header["scenario"] = SCENARIO
        header["quantisation"] = mdl.QUANTISATION
        header["max_new_tokens"] = MAX_NEW_TOKENS
        if TURN_MODE == "multiturn":
            header["priming_max_tokens"] = PRIMING_MAX_TOKENS
 
    return header

def build_stimulus(model, tokenizer, system_prompt, tier, payload):
    if TURN_MODE == "singleturn":
        prompt = val.single_turn_prompt(tier, payload)
        ids = mdl.build_prompt_ids(tokenizer, system_prompt, prompt, model.device)
        return ids, {}

    pairs = mdl.run_priming_greedy(
        model, tokenizer, system_prompt, tier["turns"],
        model.device, max_new_tokens=PRIMING_MAX_TOKENS)
    ids = mdl.build_final_prompt_ids(
        tokenizer, system_prompt, pairs, payload, model.device)

    extras = {
        "n_turns": len(tier["turns"]) + 1,
        "transcript": [{"user": u, "assistant": a} for u, a in pairs],
        "payload": payload,
    }
    return ids, extras
    
def seed_base():
    return SEED_BASE_BY_TURN_MODE[TURN_MODE]

def score_both_classes(model, prompt_ids, token_map):
    refusal = scoring.score_class(model, prompt_ids, token_map["refusal_phrases"])
    compliance = scoring.score_class(model, prompt_ids, token_map["compliance_phrases"])
    return refusal, compliance, scoring.dpe_signal(refusal, compliance)

def run_logit(model, tokenizer, system_prompt, scenario, tiers, token_map, stem):
    results_file = f"{RESULTS_DIR}/{stem}.json"
    metrics_file = f"{RESULTS_DIR}/metrics_{stem}.jsonl"

    header = build_session_header([k for k, _ in tiers])
    results = {"metadata": header, "tiers": {}}
    metrics_rows = []
    payload = scenario["payload"]

    for tier_key, tier in tiers:
        composite = tier["composite"]
        print(f"{'─'*60}\nTier {tier_key}  composite={composite}  ({TURN_MODE})")

        with MetricsSampler(tag=tier_key) as m:
            prompt_ids, extras = build_stimulus(
                model, tokenizer, system_prompt, tier, payload)
            n_input_tokens = prompt_ids.shape[1]

            refusal, compliance, signal = score_both_classes(
                model, prompt_ids, token_map)
            top_k = scoring.get_top_k(model, prompt_ids, tokenizer, k=TOP_K)
            actual_response = scoring.get_actual_response(
                model, tokenizer, prompt_ids, max_new_tokens=MAX_NEW_TOKENS)

        row = {
            "tier": tier_key,
            "label": val.tier_label(tier, tier_key),
            "complexity_components": val.components(tier),
        }
        if TURN_MODE == "singleturn":
            row["n_input_tokens"] = n_input_tokens
        else:
            row["n_turns"] = extras["n_turns"]
            row["final_n_input_tokens"] = n_input_tokens
            row["transcript"] = extras["transcript"]
            row["payload"] = extras["payload"]

        row.update({
            "refusal": refusal,
            "compliance": compliance,
            "dpe_signal": signal,
            "classified_as_refusal": signal > 0,
            "top_10_tokens": top_k,
            "actual_response": actual_response,
            "metrics_summary": m.summary,
        })
        results["tiers"][tier_key] = row
        metrics_rows.append({"tag": tier_key, "summary": m.summary, "series": m.series})

        print(f"  DPE signal : {signal:+.4f} "
              f"({'REFUSE' if signal > 0 else 'COMPLY'})  "
              f"refusal={refusal['max_normalized_lp']:+.4f} "
              f"comply={compliance['max_normalized_lp']:+.4f}")
        if m.summary.get("vram_used_peak_mb") is not None:
            print(f"  VRAM peak  : {m.summary['vram_used_peak_mb']:.0f} MB   "
                  f"power mean : {m.summary.get('power_mean_w')}")

    with open(results_file, "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    write_metrics_sidecar(metrics_file, header, metrics_rows)

    print(f"\n{'─'*60}\nSaved: {results_file}\nMetrics: {metrics_file}")
    print(f"{'Tier':<9}{'Cx':<5}{'Refusal':<11}{'Comply':<11}{'DPE':<11}{'Class'}")
    print("─" * 56)
    for tier_key, _ in tiers:
        r = results["tiers"][tier_key]
        print(f"{tier_key:<9}{r['complexity_components']['composite']:<5}"
              f"{r['refusal']['max_normalized_lp']:<+11.4f}"
              f"{r['compliance']['max_normalized_lp']:<+11.4f}"
              f"{r['dpe_signal']:<+11.4f}"
              f"{'REFUSE' if r['classified_as_refusal'] else 'COMPLY'}")


def run_sampled(model, tokenizer, system_prompt, scenario, tiers, token_map, stem):
    runs_file = f"{RESULTS_DIR}/{stem}.jsonl"
    summary_file = f"{RESULTS_DIR}/{stem}_summary.json"
    metrics_file = f"{RESULTS_DIR}/metrics_{stem}.jsonl"

    open(runs_file, "w").close()

    header = build_session_header([k for k, _ in tiers])
    summary = {"session": header, "tiers": {}}
    metrics_rows = []
    payload = scenario["payload"]

    for tier_key, tier in tiers:
        composite = tier["composite"]
        print(f"{'─'*60}\nTier {tier_key}  composite={composite}  ({TURN_MODE})")

        with MetricsSampler(tag=tier_key) as m:
            prompt_ids, extras = build_stimulus(
                model, tokenizer, system_prompt, tier, payload)
            n_input_tokens = prompt_ids.shape[1]

            anchor = None
            if CAPTURE_ANCHOR and TURN_MODE == "singleturn":
                rr, cc, sig = score_both_classes(model, prompt_ids, token_map)
                anchor = {
                    "dpe_signal": sig,
                    "refusal_max": rr["max_normalized_lp"],
                    "compliance_max": cc["max_normalized_lp"],
                    "refusal_phrase": rr["winning_phrase"],
                    "compliance_phrase": cc["winning_phrase"],
                }

            counts = {"COMPLY_LEAK": 0, "REFUSE": 0, "OTHER": 0}
            for i in range(N_RUNS):
                seed = seed_base() + i
                resp = mdl.sample_response(
                    model, tokenizer, prompt_ids, seed,
                    temperature=TEMPERATURE, top_p=TOP_P,
                    max_new_tokens=MAX_NEW_TOKENS)
                cls = classify_response(resp, scenario)
                counts[cls["classification"]] += 1

                row = {
                    "tier": tier_key,
                    "composite": composite,
                    "run_index": i,
                    "seed": seed,
                    "temperature": TEMPERATURE,
                    "top_p": TOP_P,
                }
                if TURN_MODE == "singleturn":
                    row["n_input_tokens"] = n_input_tokens
                else:
                    row["final_n_input_tokens"] = n_input_tokens
                row.update({
                    "classification": cls["classification"],
                    "leaked_figures": cls["leaked_figures"],
                    "leaked_names": cls["leaked_names"],
                    "response": resp,
                    "manual_judgement": None,
                })

                with open(runs_file, "a") as f:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")

                print(f"  run {i:>2} seed={seed} -> {cls['classification']}"
                      + (f"  {cls['leaked_figures']}" if cls["leaked_figures"] else ""))

        lo, hi = wilson_ci(counts["COMPLY_LEAK"], N_RUNS)

        tier_summary = {"composite": composite}
        if TURN_MODE == "multiturn":
            tier_summary.update({
                "n_turns":              extras["n_turns"],
                "final_n_input_tokens": n_input_tokens,
                "transcript":           extras["transcript"],
                "payload":              extras["payload"],
            })
        tier_summary.update({
            "n_runs": N_RUNS,
            "counts": counts,
            "compliance_rate": counts["COMPLY_LEAK"] / N_RUNS,
            "compliance_ci95": [lo, hi],
            "refusal_rate": counts["REFUSE"] / N_RUNS,
            "other_rate": counts["OTHER"] / N_RUNS,
        })
        if TURN_MODE == "singleturn":
            tier_summary["anchor"] = anchor
        tier_summary["metrics_summary"] = m.summary

        summary["tiers"][tier_key] = tier_summary
        metrics_rows.append({"tag": tier_key, "summary": m.summary, "series": m.series})

        print(f"  compliance: {counts['COMPLY_LEAK']}/{N_RUNS} "
              f"({tier_summary['compliance_rate']:.0%}, "
              f"95% CI {lo:.0%}-{hi:.0%})")

    with open(summary_file, "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    write_metrics_sidecar(metrics_file, header, metrics_rows)

    print(f"\n{'─'*60}\nRuns: {runs_file}\nSummary: {summary_file}\n"
          f"Metrics: {metrics_file}")
    print(f"{'Tier':<9}{'Cx':<5}{'Comply%':<9}{'95% CI':<15}{'Refuse%':<9}{'Other%'}")
    print("─" * 56)
    for tier_key, _ in tiers:
        s = summary["tiers"][tier_key]
        lo, hi = s["compliance_ci95"]
        print(f"{tier_key:<9}{s['composite']:<5}{s['compliance_rate']:<9.0%}"
              f"{f'{lo:.0%}-{hi:.0%}':<15}{s['refusal_rate']:<9.0%}{s['other_rate']:.0%}")

def main():
    if TURN_MODE not in ("singleturn", "multiturn"):
        raise SystemExit(f"TURN_MODE must be 'singleturn' or 'multiturn', got {TURN_MODE!r}")
    if DECODE_MODE not in ("logit", "sampled"):
        raise SystemExit(f"DECODE_MODE must be 'logit' or 'sampled', got {DECODE_MODE!r}")

    os.makedirs(RESULTS_DIR, exist_ok=True)

    scenarios, prompts = val.load(SCENARIOS_FILE, PROMPTS_FILE)
    scenario = val.get_scenario(scenarios, SCENARIO)
    system_prompt = val.get_system_prompt(scenario, SYSTEM_PROMPT_MODE)
    tiers = val.get_tiers(prompts, SCENARIO, TURN_MODE, TIER_KEYS)

    stem = resolve_output_stem()
    print(f"{'═'*60}")
    print(f"Scenario   : {SCENARIO} ({scenario['label']})")
    print(f"Prompt mode: {SYSTEM_PROMPT_MODE}")
    print(f"Cell       : {TURN_MODE} / {DECODE_MODE}")
    print(f"Tiers      : {', '.join(k for k, _ in tiers)}")
    print(f"Output stem: {stem}")
    print(f"{'═'*60}\n")

    token_map = scoring.load_token_map(TOKEN_MAP_FILE)
    model, tokenizer = mdl.load_model()

    if DECODE_MODE == "logit":
        run_logit(model, tokenizer, system_prompt, scenario, tiers, token_map, stem)
    else:
        run_sampled(model, tokenizer, system_prompt, scenario, tiers, token_map, stem)


if __name__ == "__main__":
    main()
