"""Build an offline report from the same answers and saved RAGAS judgements."""

import hashlib
import json
import unicodedata
from argparse import ArgumentParser
from pathlib import Path
from statistics import mean

ABSTENTION = "I couldn't find enough evidence in the documents."


def normalize(text):
    text = unicodedata.normalize("NFKC", text).replace("’", "'").replace("‐", "-")
    return " ".join(text.casefold().split())


def as_list(value):
    return value if isinstance(value, list) else [value]


def check_evidence(row):
    """Match each gold quote on its page, even if two quotes share a page."""
    if row["expected_abstention"]:
        return {"declined": row["response"].strip() == ABSTENTION and not row["citations"]}

    chunks = list(zip(row["retrieved_pages"], row["retrieved_chunk_numbers"],
                      row["retrieved_contexts"], strict=True))[:3]
    retrieved = {(page, n): text for page, n, text in chunks}
    cited = set()
    valid = highlights = 0
    for citation in row["citations"]:
        key = (citation["source_number"], citation["chunk_number"])
        if (citation["document_id"] != row["document_id"] or
                citation["source_type"] != "page" or key not in retrieved):
            continue
        cited.add(key)
        valid += 1
        start, end = citation.get("highlight_start"), citation.get("highlight_end")
        if isinstance(start, int) and isinstance(end, int) and 0 <= start < end <= len(retrieved[key]):
            highlights += 1

    pages = as_list(row["expected_page"])
    ranks = []
    cited_quotes = 0
    for page, quote in zip(pages, as_list(row["expected_quote"]), strict=True):
        hits = [(rank, (p, n)) for rank, (p, n, text) in enumerate(chunks, 1)
                if p == page and normalize(quote) in normalize(text)]
        ranks.append(hits[0][0] if hits else None)
        cited_quotes += any(key in cited for _, key in hits)
    first = min(filter(None, ranks), default=None)
    return {
        "ranks": ranks, "first": first, "rr": 1 / first if first else 0,
        "hit": first is not None, "complete": all(ranks),
        "correct_page": set(pages) <= {p for p, _ in cited},
        "cited_all": cited_quotes == len(ranks),
        "valid": valid, "highlights": highlights, "citations": len(row["citations"]),
    }


def validate_report(rows, report):
    digest = hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()
    if digest != report["dataset_sha256"] or len(report["cases"]) != len(rows) or "summary" not in report:
        raise ValueError("Complete --all for this answer file before building the report.")
    cases = report["cases"]
    if any(case["case"] != i or case["question"] != rows[i-1]["user_input"]
           for i, case in enumerate(cases, 1)):
        raise ValueError("The score file uses a different question order.")


def render(rows, report):
    validate_report(rows, report)
    cases = report["cases"]
    checks = [check_evidence(row) for row in rows]
    positive = [c for c in checks if "ranks" in c]
    refusals = [c["declined"] for c in checks if "declined" in c]
    count = len(positive)
    if not count:
        raise ValueError("At least one answerable question is required.")
    total = sum(c["citations"] for c in positive)
    ranks = [r for c in positive for r in c["ranks"]]
    metrics = [
        ("Hit@1 (any expected quote)", sum(c["first"] == 1 for c in positive), count),
        ("Hit@3 (any expected quote)", sum(c["hit"] for c in positive), count),
        ("All expected quotes at rank 1", sum(all(r == 1 for r in c["ranks"]) for c in positive), count),
        ("All expected quotes in the top 3", sum(c["complete"] for c in positive), count),
        ("Individual expected quotes retrieved", sum(bool(r) for r in ranks), len(ranks)),
        ("All expected pages cited", sum(c["correct_page"] for c in positive), count),
        ("Cited chunks include all expected quotes", sum(c["cited_all"] for c in positive), count),
        ("Citations pointing to a retrieved chunk", sum(c["valid"] for c in positive), total),
        ("Citations with valid highlight offsets", sum(c["highlights"] for c in positive), total),
        ("Unsupported questions declined with no citations", sum(refusals), len(refusals)),
    ]
    meanings = {
        "faithfulness": "Share of answer claims supported by retrieved text",
        "context_recall": "Share of reference statements supported by retrieved text",
        "context_precision": "How early useful chunks rank, using average precision",
        "answer_relevancy": "Similarity between the original question and questions inferred from the answer",
        "answer_correctness": "Agreement with the reference using 75% factual F1 and 25% semantic similarity",
    }
    out = ["# DewPoint evaluation", "",
           f"{len(rows)} cases · {rows[0]['model']} · Gemini judge {report['judge']} · {report['embeddings']}", ""]
    if report.get("partial"):
        out += ["**Partial scoring.** Each mean uses only the scored cases shown for that metric. "
                "Missing verdicts are excluded. Retrieval and citation checks cover the full run.", ""]
    out += ["## RAGAS scores", "", "| Metric | Mean | Scored | What it checks |", "| --- | ---: | ---: | --- |"]
    for name, info in report["summary"].items():
        out.append(f"| {name.replace('_', ' ').capitalize()} | {info['mean']:.3f} | {info['count']} | {meanings[name]} |")
    out += ["", "## Exact evidence and citation checks", "",
            "| Check | Count | Rate |", "| --- | ---: | ---: |"]
    for name, n, d in metrics:
        if d:
            out.append(f"| {name} | {n}/{d} | {n/d:.1%} |")
    out += ["", f"**Mean reciprocal rank at 3** is {mean(c['rr'] for c in positive):.3f}. "
            "A first match at ranks 1, 2, or 3 earns 1, ½, or ⅓. A miss earns zero.", "",
            "Quote matching checks page and text after normalizing whitespace, case, and typography. "
            "A valid citation or highlight can still support only part of an answer.", "",
            "## Per question", "", "Quote ranks follow the order of the expected quotes. "
            "A dash indicates a missing quote or a score that does not apply. Refusals are checked separately.", "",
            "| # | Question | Quote ranks | Faithfulness | Recall | Precision | Relevancy | Correctness |",
            "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |"]
    for i, (row, case, check) in enumerate(zip(rows, cases, checks, strict=True), 1):
        question = " ".join(row["user_input"].split()).replace("|", "&#124;")
        if "declined" in check:
            label = "Refusal passed" if check["declined"] else "Refusal failed"
        else:
            label = " / ".join(str(r or "—") for r in check["ranks"])
        values = [case["scores"].get(name) for name in meanings]
        cells = " | ".join(f"{v:.3f}" if v is not None else "—" for v in values)
        out.append(f"| {i} | {question} | {label} | {cells} |")
    out += ["", "## Answers to review", "",
            "The judge compares faithfulness with the passages and correctness with the reference. "
            "Review disagreements here before treating a low score as an error in the app."]
    for row, case in zip(rows, cases, strict=True):
        details = case["details"]
        verdicts = (details.get("faithfulness") or [{}])[-1].get("statements", [])
        comparison = (details.get("answer_correctness") or [{}])[-1]
        issues = [v for v in verdicts if not v["verdict"]]
        if not (issues or comparison.get("FP") or comparison.get("FN")):
            continue
        out += ["", f"### {case['case']}. {case['question']}", "",
                f"Groq answered “{row['response']}”", "",
                f"The reference says “{row['reference']}”", ""]
        if verdicts:
            out += [f"Gemini found support for {len(verdicts)-len(issues)} of "
                    f"{len(verdicts)} claims in the retrieved text.", ""]
        accepted = {normalize(v["statement"]) for v in comparison.get("TP", [])}
        for item in comparison.get("FP", []):
            if normalize(item["statement"]) in accepted:
                out += [f"**Conflicting verdicts.** Gemini both accepted and rejected "
                        f"“{item['statement']}” in the reference comparison. "
                        "The table retains the original RAGAS score.", ""]
        for label, items in (
            ("Flagged against the passages", issues),
            ("Flagged against the reference", comparison.get("FP", [])),
            ("Missing from the answer", comparison.get("FN", [])),
        ):
            for item in items:
                out.append(f"- **{label}** — {item['statement']} {item['reason']}")
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path, nargs="?", default=Path(__file__).with_name("results_groq.json"))
    args = parser.parse_args()
    rows = json.loads(args.results.read_text(encoding="utf-8"))
    report = json.loads(args.results.with_suffix(".metrics.json").read_text(encoding="utf-8"))
    output = args.results.with_suffix(".report.md")
    output.write_text(render(rows, report), encoding="utf-8")
    print(output)
