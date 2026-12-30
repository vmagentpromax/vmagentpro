"""Run OpenEvolve and export a validated standalone Python strategy file."""
import argparse
import ast
import asyncio
import json
import os
import re
from importlib.metadata import version
from pathlib import Path
from urllib.parse import urlsplit

from .unified_evolve_eval import TRAINING, WINDOW_SEC, evaluate_weights, parse_weights
from .unified_evolve_seed import WEIGHTS
from vmagent.gpu.replay import input_fingerprints
from vmagent.gpu.scenarios import read_scenario, scene_options


class NumericProposalClient:
    """Ask a small model for one JSON vector. OpenEvolve still selects parents."""

    def __init__(self, model):
        from openai import AsyncOpenAI, DefaultAsyncHttpxClient
        self.model = model
        local = urlsplit(model.api_base).hostname in ("localhost", "127.0.0.1", "::1")
        http_client = DefaultAsyncHttpxClient(trust_env=False, timeout=model.timeout) if local else None
        self.client = AsyncOpenAI(base_url=model.api_base, api_key=model.api_key,
                                  timeout=model.timeout, max_retries=0, http_client=http_client)

    async def generate(self, prompt, **kwargs):
        return await self.generate_with_context("", [{"role": "user", "content": prompt}], **kwargs)

    async def generate_with_context(self, system_message, messages, **kwargs):
        prompt = messages[-1]["content"]
        matches = re.findall(r"^WEIGHTS\s*=\s*(\([^\n]+\))", prompt, re.MULTILINE)
        parent = ast.literal_eval(matches[-1]) if matches else WEIGHTS
        feedback = "\n".join(line[:240] for line in prompt.splitlines()
                             if any(key in line for key in ("combined_score", "service_quality", "scheduling_cost")))
        response = await self.client.chat.completions.create(
            model=self.model.name, temperature=.8, max_tokens=160,
            seed=kwargs.get("seed"),
            messages=[{"role": "system", "content":
                       "Return JSON with a key named weights and a list of seven decimal numbers. "
                       "Adjust some weights slightly, keeping others. Do not produce prose."},
                      {"role": "user", "content":
                       f"Current weights {parent}. In order, these control GPU fragment penalty, "
                       "GPU/CPU alignment reward, remaining capacity penalty, waiting cost, "
                       "preemption bias, migration bias, and delay penalty. Generate a changed "
                       "vector to improve timely GPU launches and avoid high lost GPU time. "
                       "Preserve seven numbers in the interval [-4, 8]. "
                       f"Training feedback {feedback[:500]}"}],
            response_format={"type": "json_schema", "json_schema": {
                "name": "weight_proposal", "strict": True, "schema": {
                    "type": "object", "properties": {"weights": {
                        "type": "array", "items": {"type": "number"}, "minItems": 7, "maxItems": 7}},
                    "required": ["weights"], "additionalProperties": False}}})
        weights = tuple(json.loads(response.choices[0].message.content)["weights"])
        template = Path(__file__).with_name("unified_evolve_seed.py").read_text(encoding="utf-8")
        program = template.replace(f"WEIGHTS = {WEIGHTS!r}", f"WEIGHTS = {weights!r}")
        return f"```python\n{program}\n```"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--api-base", required=True)
    parser.add_argument("--iterations", type=int, default=6)
    parser.add_argument("--numeric-proposals", action="store_true",
                        help="Ask an OpenAI-compatible server for a schema-constrained weight vector")
    parser.add_argument("--window-cost", action="store_true",
                        help="Clip migration and preemption costs to the same measurement window")
    parser.add_argument("--training-scenario-dir", action="append", type=Path,
                        help="Use a generated training scene. Repeat for multiple training scenes.")
    args = parser.parse_args()
    if not 1 <= args.iterations <= 1000:
        parser.error("--iterations must be in [1, 1000]")
    if not os.environ.get("OPENAI_API_KEY"):
        parser.error("Set OPENAI_API_KEY for the configured OpenAI-compatible provider")
    scenario_dirs = [str(folder.resolve()) for folder in (args.training_scenario_dir or ())]
    training = [{"nodes": size, "seed": seed} for size, seed in TRAINING]
    if scenario_dirs:
        try:
            training = []
            if len(set(scenario_dirs)) != len(scenario_dirs):
                raise ValueError("Training scene directories must be unique")
            for folder in scenario_dirs:
                path = Path(folder)/"scenario.json"
                _, entry = read_scenario(path)
                options = scene_options(entry)
                for key in ("nodes", "tasks", "initial_placement"):
                    if not entry[key].is_file():
                        raise ValueError(f"Missing {key} input in {folder}")
                training.append({"manifest": str(path), "seed": options["seed"],
                                 "input_fingerprints": input_fingerprints(entry),
                                 "measurement_window_sec": options["measurement_window"]})
        except (OSError, KeyError, TypeError, ValueError) as exc:
            parser.error(f"Could not load training scenes: {exc}")
    from openevolve import OpenEvolve
    from openevolve.config import (Config, DatabaseConfig, EvaluatorConfig, EvolutionTraceConfig,
                                   LLMConfig, LLMModelConfig, PromptConfig)

    args.output.mkdir(parents=True, exist_ok=True)
    seed_file = Path(__file__).with_name("unified_evolve_seed.py")
    llm = LLMConfig(primary_model=args.model if not args.numeric_proposals else None,
                    models=[LLMModelConfig(name=args.model, init_client=NumericProposalClient)]
                    if args.numeric_proposals else [], api_base=args.api_base,
                    api_key="${OPENAI_API_KEY}", max_tokens=2400, timeout=55, retries=1)
    config = Config(
        max_iterations=args.iterations, checkpoint_interval=2, random_seed=474,
        language="python", enforce_evolve_blocks=True, max_code_length=6000,
        llm=llm, diff_based_evolution=not args.numeric_proposals,
        database=DatabaseConfig(population_size=16, archive_size=8, num_islands=2),
        evaluator=EvaluatorConfig(timeout=120, max_retries=0, cascade_evaluation=False,
                                  evaluator_args={"scenario_dirs": scenario_dirs,
                                                  "window_cost": args.window_cost}),
        evolution_trace=EvolutionTraceConfig(enabled=True, include_prompts=False, include_failures=True),
        prompt=PromptConfig(system_message=(
            "Tune the seven numeric values in WEIGHTS only, keeping the exact assignment syntax. "
            "Propose a SEARCH/REPLACE diff. Lower action scores win. Direct placement uses FGD, "
            "alignment and packing. Waiting and interventions trade off future service against "
            "GPU-time lost. The objective maximizes resource efficiency and timely starts/completion "
            "and penalizes lost GPU-seconds. Use the reported training metrics to generate variations. "
            "No changes to imports, policy code, evaluator, or data access.")))
    evolve = OpenEvolve(initial_program_path=str(seed_file),
                        evaluation_file=str(Path(__file__).with_name("unified_evolve_eval.py")),
                        config=config, output_dir=str(args.output/"openevolve"))
    best = asyncio.run(evolve.run(iterations=args.iterations))
    if best is None:
        raise RuntimeError("OpenEvolve produced no best program")
    # Read the winner returned by this invocation, even if an earlier run
    # left a best_program.py in the same output directory.
    weights = parse_weights(best.code)
    # Reconstruct from the checked-in template. Any model edits other than
    # the seven validated numeric values are discarded.
    template = seed_file.read_text(encoding="utf-8").replace(f"WEIGHTS = {WEIGHTS!r}",
                                                            f"WEIGHTS = {weights!r}")
    report = {"openevolve_version": version("openevolve"), "model": args.model, "iterations": args.iterations,
              "numeric_proposals": args.numeric_proposals,
              "cost_scope": "window" if args.window_cost else "window_preemption_full_migration",
              "training": training, "initial_weights": WEIGHTS, "best_weights": weights,
              "initial_training_metrics": evaluate_weights(WEIGHTS, scenario_dirs, window_cost=args.window_cost),
              "best_training_metrics": evaluate_weights(weights, scenario_dirs, window_cost=args.window_cost)}
    if not scenario_dirs:
        report["window_sec"] = WINDOW_SEC
    (args.output/"evolved_policy.py").write_text(template, encoding="utf-8")
    (args.output/"training.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
