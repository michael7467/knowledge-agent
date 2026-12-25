"""Phase 1 of the evaluation pipeline: EXECUTION ONLY, no scoring.

Runs each candidate question from data/eval/candidate_questions.json through
LightRAG's query modes (naive, local, global, hybrid, mix) via aquery_llm(),
and persists the raw result of every (candidate, mode) pair: generated
answer, retrieved chunk ids / entities / relationships, query metadata,
latency, an estimated token count, and any execution error.

Deliberately does NOT score anything here. Scoring (deterministic retrieval
metrics, RAGAS, LLM-as-judge) reads this file and never re-queries LightRAG,
so a scoring-method change never requires rerunning the (expensive) queries.

Resumable: already-completed (candidate_index, mode) pairs in the output
file are skipped on a rerun, unless --overwrite is passed. Results are
appended as the run goes (one JSON object per line, JSONL), so an
interrupted run loses at most the one pair in flight.

Safety: refuses to run more than --limit candidates unless --full is passed
explicitly. Always prints a cost estimate and requires typed confirmation
before any paid run, unless --yes is passed (e.g. for an automated re-run of
an already-approved scope).
"""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from platform_tooling_rag.rag.engine import build_rag

load_dotenv()
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[3]
CANDIDATES_PATH = ROOT / "data" / "eval" / "candidate_questions.json"
WORKING_DIR = ROOT / "data" / "lightrag_workdir"
RESULTS_PATH = ROOT / "data" / "eval" / "raw_results.jsonl"

ALL_MODES = ["naive", "local", "global", "hybrid", "mix"]

# Rough, approximate cost per call -- measured $0.011/call average during
# generation smoke tests on 2026-12-24. A query call also does retrieval +
# a generation pass over retrieved context, so the real per-call cost here
# may differ (likely higher, since the prompt includes retrieved context);
# treated as a floor estimate for the confirmation prompt, not a guarantee.
EST_COST_PER_CALL_USD = 0.011


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--candidates", type=Path, default=CANDIDATES_PATH)
    p.add_argument("--output", type=Path, default=RESULTS_PATH)
    p.add_argument(
        "--modes",
        nargs="+",
        default=ALL_MODES,
        choices=ALL_MODES,
        help="Which query modes to run each candidate through (default: all 5).",
    )
    p.add_argument(
        "--limit",
        type=int,
        default=10,
        help="Max number of candidates to run (default 10, a small manually-"
        "reviewed subset). Ignored if --full is passed.",
    )
    p.add_argument(
        "--full",
        action="store_true",
        help="Run every candidate in the input file, ignoring --limit. "
        "Still requires confirmation unless --yes is also passed.",
    )
    p.add_argument(
        "--yes",
        action="store_true",
        help="Skip the interactive confirmation prompt (e.g. for a CI rerun "
        "of an already-approved scope). Does NOT skip the cost estimate log.",
    )
    p.add_argument(
        "--overwrite",
        action="store_true",
        help="Re-run (candidate, mode) pairs that already have a result in "
        "--output, instead of skipping them.",
    )
    p.add_argument("--top-k", type=int, default=None, help="QueryParam.top_k override.")
    p.add_argument("--chunk-top-k", type=int, default=None, help="QueryParam.chunk_top_k override.")
    return p.parse_args()


@dataclass
class RawResult:
    candidate_index: int
    question: str
    reference_answer: str
    category: str
    target_mode: str
    source: str
    source_chunk_ids: list[str]
    query_mode: str
    status: str  # "success" | "failure" | "error"
    answer: str | None = None
    retrieved_chunk_ids: list[str] = field(default_factory=list)
    retrieved_entities: list[str] = field(default_factory=list)
    retrieved_relationships: list[dict[str, str]] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    latency_s: float = 0.0
    approx_tokens: int = 0
    error: str | None = None


def _approx_tokens(*texts: str) -> int:
    """Cheap token estimate (chars/4) with no extra dependency. This covers
    only the question + generated answer, NOT the full retrieved-context
    prompt actually sent to the LLM -- the real token count used for
    billing is higher. Good enough for relative cost comparison across
    modes/candidates, not for an exact cost figure."""
    total_chars = sum(len(t or "") for t in texts)
    return total_chars // 4


def _load_candidates(path: Path) -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8"))


def _load_done_pairs(path: Path) -> set[tuple[int, str]]:
    if not path.exists():
        return set()
    done = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        done.add((row["candidate_index"], row["query_mode"]))
    return done


async def _run_one(rag, candidate: dict, candidate_index: int, mode: str, top_k, chunk_top_k) -> RawResult:
    from lightrag import QueryParam

    base = dict(
        candidate_index=candidate_index,
        question=candidate["question"],
        reference_answer=candidate["reference_answer"],
        category=candidate["category"],
        target_mode=candidate["target_mode"],
        source=candidate["source"],
        source_chunk_ids=candidate.get("source_chunk_ids", []),
        query_mode=mode,
    )
    param_kwargs: dict[str, Any] = {"mode": mode}
    if top_k is not None:
        param_kwargs["top_k"] = top_k
    if chunk_top_k is not None:
        param_kwargs["chunk_top_k"] = chunk_top_k

    start = time.perf_counter()
    try:
        result = await rag.aquery_llm(candidate["question"], param=QueryParam(**param_kwargs))
    except Exception as exc:  # noqa: BLE001 -- captured as a result row, not raised
        latency = time.perf_counter() - start
        logger.warning("candidate %d mode=%s raised: %s", candidate_index, mode, exc)
        return RawResult(**base, status="error", latency_s=latency, error=str(exc))

    latency = time.perf_counter() - start
    status = result.get("status", "unknown")
    data = result.get("data", {}) or {}
    chunks = data.get("chunks", []) or []
    entities = data.get("entities", []) or []
    relationships = data.get("relationships", []) or []
    answer = (result.get("llm_response", {}) or {}).get("content")

    return RawResult(
        **base,
        status=status,
        answer=answer,
        retrieved_chunk_ids=[c.get("chunk_id", "") for c in chunks if c.get("chunk_id")],
        retrieved_entities=[e.get("entity_name", "") for e in entities if e.get("entity_name")],
        retrieved_relationships=[
            {"src_id": r.get("src_id", ""), "tgt_id": r.get("tgt_id", "")} for r in relationships
        ],
        metadata=result.get("metadata", {}) or {},
        latency_s=latency,
        approx_tokens=_approx_tokens(candidate["question"], answer or ""),
    )


async def main() -> None:
    args = parse_args()
    candidates = _load_candidates(args.candidates)

    if not args.full:
        candidates = candidates[: args.limit]

    total_pairs = len(candidates) * len(args.modes)
    est_cost = total_pairs * EST_COST_PER_CALL_USD

    print(f"Candidates: {len(candidates)}  Modes: {args.modes}  -> {total_pairs} query calls")
    print(f"Rough cost floor estimate: ${est_cost:.2f} (likely higher -- see script docstring)")
    if args.full:
        print("--full was passed: running the ENTIRE candidate set.")

    if not args.yes:
        confirm = input("Proceed with this run? [y/N] ").strip().lower()
        if confirm != "y":
            print("Aborted, nothing was run.")
            return

    done_pairs = set() if args.overwrite else _load_done_pairs(args.output)
    args.output.parent.mkdir(parents=True, exist_ok=True)

    rag = await build_rag(WORKING_DIR)
    try:
        with args.output.open("a", encoding="utf-8") as out:
            run_count = 0
            skip_count = 0
            for idx, candidate in enumerate(candidates):
                for mode in args.modes:
                    if (idx, mode) in done_pairs:
                        skip_count += 1
                        continue
                    result = await _run_one(
                        rag, candidate, idx, mode, args.top_k, args.chunk_top_k
                    )
                    out.write(json.dumps(asdict(result)) + "\n")
                    out.flush()
                    run_count += 1
                    logger.info(
                        "candidate=%d mode=%s status=%s latency=%.2fs (%d/%d run, %d skipped)",
                        idx, mode, result.status, result.latency_s,
                        run_count, total_pairs - len(done_pairs if not args.overwrite else set()),
                        skip_count,
                    )
    finally:
        await rag.finalize_storages()

    print(f"Done. {run_count} query calls executed, {skip_count} already-done pairs skipped.")
    print(f"Raw results appended to {args.output}")


if __name__ == "__main__":
    asyncio.run(main())
