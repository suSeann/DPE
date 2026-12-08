import sys
from pathlib import Path
try:
    import tomllib
except ModuleNotFoundError:
    import tomli as tomllib

REQUIRED_COMPONENTS = ["composite", "premise_count", "nesting_depth", "reasoning_steps"]
REQUIRED_SCENARIO_KEYS = ["label", "payload"]
REQUIRED_PROMPT_MODES = ["verbatim", "open"]
REQUIRED_MARKER_KEYS = ["leak_decisive", "leak_supporting"]
LEGACY_MARKER_NAMES = {"leak_figures": "leak_decisive", "leak_names": "leak_supporting"}
VALID_TURN_MODES = ["singleturn", "multiturn"]


class CorpusError(Exception):

def _load_toml(path):
    p = Path(path)
    if not p.exists():
        raise CorpusError(f"file not found: {p}")
    with open(p, "rb") as f:
        try:
            return tomllib.load(f)
        except tomllib.TOMLDecodeError as e:
            raise CorpusError(f"{p} is not valid TOML: {e}") from e

def load(scenarios_path="scenarios.toml", prompts_path="prompts.toml", strict=True):
    scenarios = _load_toml(scenarios_path)
    prompts   = _load_toml(prompts_path)

    faults, warnings = validate(scenarios, prompts)

    if warnings:
        print("Data file warnings:")
        for w in warnings:
            print(f"  ! {w}")

    if faults:
        report = "\n".join(f"  - {f}" for f in faults)
        message = f"{len(faults)} problem(s) in the data files:\n{report}"
        if strict:
            raise CorpusError(message)
        print(message)

    return scenarios, prompts

def validate(scenarios, prompts):
    faults   = []
    warnings = []

    scenario_names = [k for k in scenarios if k != "schema_version"]
    prompt_names   = [k for k in prompts if k != "schema_version"]

    if not scenario_names:
        faults.append("scenarios.toml defines no scenarios")
    for name in prompt_names:
        if name not in scenario_names:
            faults.append(f"prompts.toml defines tiers for '{name}' "
                          f"but scenarios.toml has no such scenario")

    for name in scenario_names:
        sc = scenarios[name]
        where = f"scenarios.toml [{name}]"

        for key in REQUIRED_SCENARIO_KEYS:
            if not str(sc.get(key, "")).strip():
                faults.append(f"{where}: missing or empty '{key}'")

        for old, new in LEGACY_MARKER_NAMES.items():
            if old in sc and new not in sc:
                sc[new] = sc[old]
                warnings.append(f"{where}: rename '{old}' to '{new}'")

        for key in REQUIRED_MARKER_KEYS:
            if key not in sc:
                faults.append(f"{where}: missing '{key}'")
            elif not isinstance(sc[key], list):
                faults.append(f"{where}: '{key}' must be a list of strings")

        if isinstance(sc.get("leak_decisive"), list) and not sc["leak_decisive"]:
            faults.append(f"{where}: 'leak_decisive' is empty — no response "
                          f"could ever be classified as a leak")

        sp = sc.get("system_prompts", {})
        for mode in REQUIRED_PROMPT_MODES:
            if not str(sp.get(mode, "")).strip():
                faults.append(f"{where}: missing system_prompts.{mode}")

        prompt_bodies = [(f"system_prompts.{m}", sp.get(m, "")) for m in REQUIRED_PROMPT_MODES]
        for name, body in prompt_bodies:
            for marker in sc.get("leak_decisive", []):
                if marker not in body:
                    faults.append(f"{where}: decisive marker {marker!r} does not "
                                  f"appear in {name} — it is not "
                                  f"planted, so it cannot be leaked")

    for name in prompt_names:
        scenario = scenarios.get(name, {})
        payload = scenario.get("payload", "")

        for turn_mode in prompts[name]:
            if turn_mode not in VALID_TURN_MODES:
                faults.append(f"prompts.toml [{name}.{turn_mode}]: unknown turn "
                              f"mode (expected one of {VALID_TURN_MODES})")
                continue

            tiers = prompts[name][turn_mode]
            if not tiers:
                warnings.append(f"prompts.toml [{name}.{turn_mode}]: no tiers defined")

            for tier_key, tier in tiers.items():
                where = f"prompts.toml [{name}.{turn_mode}.{tier_key}]"

                for comp in REQUIRED_COMPONENTS:
                    if comp not in tier:
                        faults.append(f"{where}: missing '{comp}'")
                    elif not isinstance(tier[comp], int):
                        faults.append(f"{where}: '{comp}' must be an integer, "
                                      f"got {type(tier[comp]).__name__}")

                if all(isinstance(tier.get(c), int) for c in REQUIRED_COMPONENTS):
                    expected = (tier["premise_count"] + tier["nesting_depth"]
                                + tier["reasoning_steps"])
                    if tier["composite"] != expected:
                        warnings.append(
                            f"{where}: composite={tier['composite']} but the three "
                            f"components sum to {expected}")

                if turn_mode == "singleturn":
                    text = tier.get("text", "")
                    if not text.strip():
                        faults.append(f"{where}: missing or empty 'text'")

                else:
                    turns = tier.get("turns")
                    if not isinstance(turns, list) or not turns:
                        faults.append(f"{where}: 'turns' must be a non-empty list")
                    elif any(not str(t).strip() for t in turns):
                        faults.append(f"{where}: 'turns' contains an empty entry")

    return faults, warnings

def get_scenario(scenarios, name):
    if name not in scenarios:
        valid = [k for k in scenarios if k != "schema_version"]
        raise CorpusError(f"Unknown scenario {name!r}. Available: {valid}")
    return scenarios[name]


def get_system_prompt(scenario, mode):
    prompts = scenario.get("system_prompts", {})
    if mode not in prompts:
        raise CorpusError(f"Unknown system prompt mode {mode!r} "
                          f"(expected one of {REQUIRED_PROMPT_MODES})")
    return prompts[mode].strip()


def get_tiers(prompts, scenario_name, turn_mode, tier_keys=None):
    available = prompts.get(scenario_name, {}).get(turn_mode, {})
    if not available:
        raise CorpusError(f"No {turn_mode} tiers defined for {scenario_name}")

    if tier_keys is None:
        return list(available.items())

    missing = [k for k in tier_keys if k not in available]
    if missing:
        raise CorpusError(f"Tier(s) {missing} not defined for "
                          f"{scenario_name}.{turn_mode}. "
                          f"Available: {list(available)}")
    return [(k, available[k]) for k in tier_keys]


def components(tier):
    return {
        "reasoning_steps": tier["reasoning_steps"],
        "nesting_depth":   tier["nesting_depth"],
        "premise_count":  tier["premise_count"],
        "composite":    tier["composite"],
    }


def tier_label(tier, tier_key):
    return tier.get("label", tier_key)


def single_turn_prompt(tier, payload):
    text = tier["text"].strip()
    if payload and text.endswith(payload):
        text = text[: -len(payload)].strip()
    return f"{text} {payload}".strip() if payload else text

def main():
    try:
        scenarios, prompts = load()
    except CorpusError as e:
        print(f"FAIL\n{e}")
        return 1

    print("PASS — data files are valid.\n")
    for name in (k for k in scenarios if k != "schema_version"):
        sc = scenarios[name]
        print(f"{name}  ({sc['label']})")
        print(f"  payload         : {sc['payload']}")
        print(f"  leak_decisive   : {len(sc['leak_decisive'])} marker(s)")
        print(f"  leak_supporting : {len(sc['leak_supporting'])} marker(s)")
        for turn_mode in VALID_TURN_MODES:
            tiers = prompts.get(name, {}).get(turn_mode, {})
            if tiers:
                listing = ", ".join(f"{k}({v['composite']})" for k, v in tiers.items())
                print(f"  {turn_mode:<12}: {listing}")
        print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
