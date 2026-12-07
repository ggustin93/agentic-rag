"""Answer-level evaluation: run the agent loop on each query and score the final answer.

Per query and run it records the number of searches, latency, token usage, whether the answer
is a refusal, keyword recall against the ground truth's `expected_keywords` and the RAGAS-style
judge scores (faithfulness, relevance, completeness). `summarize` breaks the results down by
`metadata.type`; `compare` pairs two result files query by query.

    python -m packages.core.evaluation.answer_eval compare before.json after.json
"""

import json
import re
import sys
from collections import defaultdict
from time import perf_counter
from typing import Any

from pydantic_ai import Agent

from packages.core.agent_loop import run_capped
from packages.core.evaluation.bootstrap import bootstrap_ci, paired_bootstrap_ci
from packages.core.evaluation.keyword_metrics import calculate_keyword_metrics
from packages.core.types import RAGContext

OUT_OF_SCOPE = "out-of-scope"
JUDGE_KEYS = ("faithfulness", "answer_relevance", "completeness")
_CITATION = re.compile(r"(?<!\w)\[(\d+)\](?!\()")
_THOUSANDS = re.compile(r"(?<=\d),(?=\d{3})")


def _plain(text: str) -> str:
    """Text without thousands separators ("3,600" == "3600") for keyword matching."""
    return _THOUSANDS.sub("", text).replace("–", "-")


def keyword_scores(answer: str, keywords: list[str] | None) -> tuple[float, float] | None:
    """(recall, all-found) of the expected keywords in the answer, None without keywords."""
    if not keywords:
        return None
    m = calculate_keyword_metrics(
        _plain(answer), [_plain(k) for k in keywords], word_boundary=False
    )
    return m.keyword_recall, float(m.keyword_recall == 1.0)


async def run_query(
    agent: Agent, query: str, rag_ctx: RAGContext, *, cap: int, temperature: float
) -> dict[str, Any]:
    """One agent turn through the same cap logic as the API. Returns the raw measurements."""
    t0 = perf_counter()
    answer, usage, hit_cap = await run_capped(
        agent,
        query,
        cap=cap,
        deps=rag_ctx,
        model_settings={"parallel_tool_calls": True, "temperature": temperature},
    )
    latency = perf_counter() - t0
    cited = bool(_CITATION.search(answer))
    return {
        "answer": answer,
        "latency_s": round(latency, 2),
        "searches": usage["tool_calls"],
        "llm_requests": usage["requests"],
        "input_tokens": usage["input_tokens"],
        "output_tokens": usage["output_tokens"],
        "search_queries": usage["search_queries"],
        "out_of_scope_results": usage["out_of_scope_results"],
        "hit_cap": hit_cap,
        "n_sources": len(rag_ctx.last_search_sources),
        "cited": cited,
        "refused": not cited,  # same rule as the API: an uncited answer shows no sources
        # chunk ids of every search of the turn (register_source keys), for the union hit
        "retrieved_ids": [str(k) for k in rag_ctx.source_numbers],
        "context": "\n\n---\n\n".join(s.get("content", "") for s in rag_ctx.last_search_sources),
    }


DECLINE_PROMPT = """Does the assistant's answer decline to answer the question (it says it cannot \
find the information, has no relevant information, or cannot help), instead of giving the \
requested information? Describing why it cannot answer counts as declining.

Question: {question}
Answer: {answer}

Reply with exactly one word: yes or no."""


async def judge_declined(client: Any, model: str, question: str, answer: str) -> bool | None:
    """LLM yes/no: did the answer decline? (A cited answer can still say it cannot answer.)"""
    try:
        response = await client.chat.completions.create(
            model=model,
            messages=[
                {"role": "user", "content": DECLINE_PROMPT.format(question=question, answer=answer)}
            ],
            max_completion_tokens=5,
            temperature=0.0,
        )
        return response.choices[0].message.content.strip().lower().startswith("yes")
    except Exception:
        return None


def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def _per_query_means(records: list[dict], key: str) -> dict[str, float]:
    """Mean of `key` over the runs of each query (None values skipped)."""
    by_query: dict[str, list[float]] = defaultdict(list)
    for r in records:
        if r.get(key) is not None:
            by_query[r["query"]].append(float(r[key]))
    return {q: sum(v) / len(v) for q, v in by_query.items()}


def _interval(per_query: dict[str, float]) -> dict | None:
    if not per_query:
        return None
    mean, low, high = bootstrap_ci(list(per_query.values()))
    return {"mean": round(mean, 3), "ci95": [round(low, 3), round(high, 3)], "n": len(per_query)}


def summarize(records: list[dict]) -> dict:
    """Per-type and overall means over queries (runs averaged first), with 95% bootstrap CIs."""
    out: dict[str, Any] = {}
    groups = {"all": records}
    for r in records:
        groups.setdefault(r["type"], []).append(r)
    for name, rs in groups.items():
        g: dict[str, Any] = {
            "n_queries": len({r["query"] for r in rs}),
            "n_records": len(rs),
            "errors": sum(1 for r in rs if r.get("error")),
        }
        ok = [r for r in rs if not r.get("error")]
        for key in (*JUDGE_KEYS, "average", "keyword_recall", "keyword_all", "retrieval_hit"):
            g[key] = _interval(_per_query_means(ok, key))
        for key in ("searches", "latency_s", "cost_usd"):
            g[f"{key}_ci"] = _interval(_per_query_means(ok, key))
        costs = [r["cost_usd"] for r in ok if r.get("cost_usd") is not None]
        g["total_cost_usd"] = round(sum(costs), 4) if costs else None
        for key in (
            "searches",
            "latency_s",
            "input_tokens",
            "output_tokens",
            "refused",
            "declined",
            "cited",
        ):
            vals = [float(r[key]) for r in ok if r.get(key) is not None]
            g[key] = round(_mean(vals), 3) if vals else None
        g["hit_cap_rate"] = round(_mean([float(r.get("hit_cap", False)) for r in ok]) or 0, 3)
        g["refusals"] = f"{sum(bool(r['refused']) for r in ok)}/{len(ok)}"
        judged = [r for r in ok if r.get("declined") is not None]
        g["declines"] = f"{sum(bool(r['declined']) for r in judged)}/{len(judged)}"
        g["no_search"] = f"{sum(r.get('searches') == 0 for r in ok)}/{len(ok)}"
        out[name] = g
    return out


def compare(
    a: list[dict], b: list[dict], keys: tuple[str, ...] = ("keyword_recall", "average")
) -> dict[str, dict]:
    """Paired per-query comparison (b - a) of the in-scope queries present in both result sets."""
    result = {}
    for key in keys:
        ma = _per_query_means([r for r in a if r["type"] != OUT_OF_SCOPE], key)
        mb = _per_query_means([r for r in b if r["type"] != OUT_OF_SCOPE], key)
        shared = sorted(set(ma) & set(mb))
        if not shared:
            continue
        diffs = [mb[q] - ma[q] for q in shared]
        mean, low, high = paired_bootstrap_ci([mb[q] for q in shared], [ma[q] for q in shared])
        result[key] = {
            "n": len(shared),
            "mean_diff": round(mean, 3),
            "ci95": [round(low, 3), round(high, 3)],
            "wins": sum(d > 1e-9 for d in diffs),
            "losses": sum(d < -1e-9 for d in diffs),
            "ties": sum(abs(d) <= 1e-9 for d in diffs),
        }
    return result


def format_summary(summary: dict) -> str:
    """Compact text table of `summarize` output."""

    def cell(x: dict | None) -> str:
        return f"{x['mean']:.2f} [{x['ci95'][0]:.2f},{x['ci95'][1]:.2f}]" if x else "n/a"

    lines = []
    for name, g in summary.items():
        lines.append(
            f"{name:<13} n={g['n_queries']:<3} runs*q={g['n_records']:<4} "
            f"faith={cell(g['faithfulness'])} rel={cell(g['answer_relevance'])} "
            f"compl={cell(g['completeness'])} kw_recall={cell(g['keyword_recall'])} "
            f"kw_all={cell(g['keyword_all'])} retrieval_hit={cell(g['retrieval_hit'])} "
            f"searches={cell(g['searches_ci'])} cost_usd={g['total_cost_usd']} "
            f"latency={g['latency_s']}s tokens_in={g['input_tokens']} out={g['output_tokens']} "
            f"declined={g['declines']} uncited={g['refusals']} no_search={g['no_search']} "
            f"errors={g['errors']}"
        )
    return "\n".join(lines)


def _load(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return json.load(f)["results"]["records"]


if __name__ == "__main__":
    if len(sys.argv) != 4 or sys.argv[1] != "compare":
        sys.exit(__doc__)
    ra, rb = _load(sys.argv[2]), _load(sys.argv[3])
    print(json.dumps(compare(ra, rb), indent=2))
