"""Run Gemini on saved Folio answers. See evals/README.md for commands."""

import asyncio
import hashlib
import json
import math
from argparse import ArgumentParser
from contextlib import AsyncExitStack
from pathlib import Path
from statistics import mean
from tempfile import NamedTemporaryFile

from google import genai
from langchain_core.rate_limiters import InMemoryRateLimiter
from openai import AsyncOpenAI
from ragas.embeddings import OpenAIEmbeddings
from ragas.llms import llm_factory
from ragas.llms.base import InstructorBaseRagasLLM
from ragas.metrics.collections import (
    AnswerCorrectness, AnswerRelevancy, ContextPrecision, ContextRecall, Faithfulness,
)

from app.core.config import settings

EMBEDDING_MODEL = "nvidia/nemotron-3.5-embed-1b"


class RecordingJudge(InstructorBaseRagasLLM):
    """Keep the structured responses RAGAS otherwise reduces to a single number."""

    def __init__(self, judge):
        self.judge = judge
        self.details = []
        self.limiter = InMemoryRateLimiter(requests_per_second=15 / 60)

    def generate(self, prompt, response_model):
        return self.judge.generate(prompt, response_model)

    async def agenerate(self, prompt, response_model):
        for attempt in range(4):
            await self.limiter.aacquire()
            try:
                output = await self.judge.agenerate(prompt, response_model)
                break
            except Exception as error:
                message = str(error).lower()
                limited = "429" in message or "resource_exhausted" in message
                temporary = any(term in message for term in (
                    "503", "unavailable", "504", "timeout", "timed out", "deadline_exceeded",
                    "server disconnected", "remoteprotocolerror",
                ))
                if (attempt == 3 or not (limited or temporary)
                        or "perday" in message or "per day" in message):
                    raise
                delay = 61 if limited else 5 * 2**attempt
                print(f"Temporary Gemini error. Retrying in {delay} seconds.", flush=True)
                await asyncio.sleep(delay)
        self.details.append(output.model_dump(mode="json"))
        return output


def save(path, data):
    with NamedTemporaryFile("w", dir=path.parent, encoding="utf-8", delete=False) as temp:
        json.dump(data, temp, ensure_ascii=False, indent=2, allow_nan=False)
        temp.write("\n")
    Path(temp.name).replace(path)


def make_metrics(judge, embeddings=None):
    metrics = {
        "faithfulness": (Faithfulness(llm=judge), ("user_input", "response", "retrieved_contexts")),
    }
    if embeddings is not None:
        context_fields = ("user_input", "retrieved_contexts", "reference")
        metrics.update({
            "context_recall": (ContextRecall(llm=judge), context_fields),
            "context_precision": (ContextPrecision(llm=judge), context_fields),
            "answer_relevancy": (
                AnswerRelevancy(llm=judge, embeddings=embeddings), ("user_input", "response")
            ),
            "answer_correctness": (
                AnswerCorrectness(llm=judge, embeddings=embeddings),
                ("user_input", "response", "reference"),
            ),
        })
    return metrics


def evaluate(rows, *, output=None, all_metrics=False, fresh=False, selected=None, reuse=None, cached_only=False):
    return asyncio.run(_evaluate(rows, output, all_metrics, fresh, selected, reuse, cached_only))


def reusable_scores(path, report):
    """Only reuse a verdict when the models and the metric's exact input fields match."""
    rows = json.loads(path.read_text(encoding="utf-8"))
    previous = json.loads(path.with_suffix(".metrics.json").read_text(encoding="utf-8"))
    digest = hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()
    if digest != previous["dataset_sha256"] or previous.get("partial") or "summary" not in previous or any(
        previous.get(k) != report.get(k) for k in ("judge", "embeddings")
    ):
        raise SystemExit("Scores to reuse must match the source dataset and judge models.")
    return {case["case"]: (rows[case["case"] - 1], case) for case in previous["cases"]}


async def _evaluate(rows, output, all_metrics, fresh, selected, reuse, cached_only):
    key = settings.GOOGLE_API_KEY or settings.GEMINI_API_KEY
    if not key:
        raise SystemExit("Set GOOGLE_API_KEY or GEMINI_API_KEY in .env for the Gemini judge.")
    fingerprint = hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()
    report = {
        "dataset_sha256": fingerprint, "judge": settings.EVAL_MODEL,
        "embeddings": EMBEDDING_MODEL if all_metrics else None,
    }
    if selected:
        report["selected_cases"] = sorted(set(selected))
    cache = reusable_scores(reuse, report) if reuse else {}
    cases = []
    if output and output.exists() and not fresh:
        previous = json.loads(output.read_text(encoding="utf-8"))
        if (previous.get("selected_cases") != report.get("selected_cases") or
                any(previous.get(k) != v for k, v in report.items())):
            raise SystemExit("Inputs or models changed. Choose another --output or use --fresh.")
        cases = previous["cases"]
    report["cases"] = cases

    async with AsyncExitStack() as stack:
        client = stack.enter_context(genai.Client(
            api_key=key.get_secret_value(), vertexai=False, http_options={"timeout": 45000},
        ))
        judge = RecordingJudge(llm_factory(
            model=settings.EVAL_MODEL, provider="google", client=client,
            adapter="instructor", max_tokens=4096,
        ))
        embeddings = None
        if all_metrics:
            if not settings.OPENROUTER_API_KEY:
                raise SystemExit("Set OPENROUTER_API_KEY for answer embeddings.")
            router = await stack.enter_async_context(AsyncOpenAI(
                base_url="https://openrouter.ai/api/v1",
                api_key=settings.OPENROUTER_API_KEY.get_secret_value(), timeout=45,
            ))
            # The base model identifies cached scores. New calls are free-route only.
            report["new_embedding_route"] = f"{EMBEDDING_MODEL}:free"
            embeddings = OpenAIEmbeddings(client=router, model=report["new_embedding_route"])
        metrics = make_metrics(judge, embeddings)
        numbers = report.get("selected_cases", range(1, len(rows)+1))
        for i, number in enumerate(numbers):
            row = rows[number-1]
            if i == len(cases):
                cases.append({
                    "case": number, "question": row["user_input"], "model": row["model"],
                    "scores": {}, "details": {},
                })
            case = cases[i]
            if row["expected_abstention"]:
                case["skip"] = "No evidence expected. Evaluate refusal and empty citations separately."
                continue
            for name, (metric, fields) in metrics.items():
                if name in case["scores"]:
                    continue
                if number in cache:
                    old_row, old_case = cache[number]
                    if (old_case["scores"].get(name) is not None
                            and all(row[field] == old_row[field] for field in fields)):
                        case["scores"][name] = old_case["scores"][name]
                        case["details"][name] = old_case["details"][name]
                        case.setdefault("reused_for_identical_inputs", {})[name] = reuse.stem
                        continue
                if "retrieved_contexts" in fields and not row["retrieved_contexts"]:
                    case["scores"][name] = None
                    continue
                if cached_only:
                    continue
                judge.details = []
                result = await metric.ascore(**{field: row[field] for field in fields})
                value = float(result.value)
                case["scores"][name] = value if math.isfinite(value) else None
                case["details"][name] = judge.details
                if output:
                    save(output, report)
                print(f"[{number}/{len(rows)}] {name} {value:.3f}", flush=True)

    if any(not c.get("skip") and set(metrics) - c["scores"].keys() for c in cases):
        report["partial"] = True
    report["summary"] = {}
    for name in metrics:
        values = [c["scores"][name] for c in cases if c["scores"].get(name) is not None]
        if values:
            report["summary"][name] = {"mean": mean(values), "count": len(values)}
            print(f"Mean {name}: {mean(values):.2f} ({len(values)} scored)")
    if output:
        save(output, report)
    return report


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path, nargs="?", default=Path(__file__).with_name("results_groq.json"))
    parser.add_argument("--all", action="store_true", help="Include retrieval and answer scores using OpenRouter embeddings.")
    parser.add_argument("--fresh", action="store_true", help="Recompute even if scores have been saved.")
    parser.add_argument("--reuse", type=Path, help="Reuse identical metric inputs from a scored answer file.")
    parser.add_argument("--cached-only", action="store_true", help="Summarize saved scores without calling models.")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--cases", nargs="+", type=int, help="Only score these one-based case numbers.")
    args = parser.parse_args()
    if args.reuse and (not args.all or args.fresh):
        parser.error("--reuse requires --all and cannot be used with --fresh.")
    if args.cached_only and args.fresh:
        parser.error("--cached-only cannot be used with --fresh.")
    if not args.results.is_file():
        parser.error(f"Missing {args.results}. Run python -m evals.run_evaluation first.")
    rows = json.loads(args.results.read_text(encoding="utf-8"))
    if args.cases and (not args.output or min(args.cases) < 1 or max(args.cases) > len(rows)):
        parser.error(f"Use --output and case numbers between 1 and {len(rows)} with --cases.")
    path = args.output or args.results.with_suffix(".metrics.json" if args.all else ".faithfulness.json")
    if path.resolve() == args.results.resolve():
        parser.error("Use a different output path to preserve the input answers.")
    evaluate(rows, output=path, all_metrics=args.all, fresh=args.fresh, selected=args.cases,
             reuse=args.reuse, cached_only=args.cached_only)
