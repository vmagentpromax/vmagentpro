"""Run OpenEvolve and export a validated standalone Python strategy file."""
import argparse
import ast
import asyncio
import json
import os
import re
from importlib.metadata import version
from pathlib import Path

from .unified_evolve_eval import TRAINING, WINDOW_SEC, evaluate_weights, read_weights
from .unified_evolve_seed import WEIGHTS


class NumericProposalClient:
    """Ask a small model for one JSON vector. OpenEvolve still selects parents."""

    def __init__(self, model):
        from openai import AsyncOpenAI
        self.model = model
        self.client = AsyncOpenAI(base_url=model.api_base, api_key=model.api_key,
                                  timeout=model.timeout, max_retries=0)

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
    args = parser.parse_args()
    if not 1 <= args.iterations <= 1000:
        parser.error("--iterations must be in [1, 1000]")
    if not os.environ.get("OPENAI_API_KEY"):
        parser.error("Set OPENAI_API_KEY for the configured OpenAI-compatible provider")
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
        evaluator=EvaluatorConfig(timeout=120, max_retries=0, cascade_evaluation=False),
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
    candidate = args.output/"openevolve"/"best"/"best_program.py"
    if not candidate.is_file():
        candidate.parent.mkdir(parents=True, exist_ok=True)
        candidate.write_text(best.code, encoding="utf-8")
    weights = read_weights(candidate)
    # Reconstruct from the checked-in template. Any model edits other than
    # the seven validated numeric values are discarded.
    template = seed_file.read_text(encoding="utf-8").replace(f"WEIGHTS = {WEIGHTS!r}",
                                                            f"WEIGHTS = {weights!r}")
    (args.output/"evolved_policy.py").write_text(template, encoding="utf-8")
    report = {"openevolve_version": version("openevolve"), "model": args.model, "iterations": args.iterations,
              "numeric_proposals": args.numeric_proposals,
              "training": [{"nodes": size, "seed": seed} for size, seed in TRAINING],
              "window_sec": WINDOW_SEC, "initial_weights": WEIGHTS, "best_weights": weights,
              "initial_training_metrics": evaluate_weights(WEIGHTS), "best_training_metrics": evaluate_weights(weights)}
    (args.output/"training.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
