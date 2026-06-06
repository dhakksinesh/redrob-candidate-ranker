from __future__ import annotations

import argparse
import time
from pathlib import Path

from scoring import rank_candidates, write_submission

CANDIDATES_PATH = "dataset/candidates.jsonl"
SUBMISSION_PATH = "submission.csv"
TOP_K = 100


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Rank Redrob candidates for the Senior AI Engineer JD.")
    parser.add_argument(
        "--candidates",
        default=CANDIDATES_PATH,
        help="Path to candidates.jsonl.",
    )
    parser.add_argument(
        "--out",
        default=SUBMISSION_PATH,
        help="Path for the output CSV.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=TOP_K,
        help="Number of candidates to write. Challenge submission requires 100.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    candidates_path = Path(args.candidates)
    if not candidates_path.exists():
        raise SystemExit(f"Candidate file not found: {candidates_path}")
    if args.top_k <= 0:
        raise SystemExit("--top-k must be positive")

    started = time.perf_counter()
    results = rank_candidates(candidates_path, top_k=args.top_k)
    write_submission(results, args.out)
    elapsed = time.perf_counter() - started

    print(f"Wrote {len(results)} ranked candidates to {args.out}")
    print(f"Elapsed: {elapsed:.2f}s")
    if results:
        print(f"Top candidate: {results[0].candidate_id} score={results[0].score:.6f}")


if __name__ == "__main__":
    main()
