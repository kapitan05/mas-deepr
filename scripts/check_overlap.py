"""Check overlap between GRPO training data and eval benchmarks.

Compares the train split of the GRPO pool (MuSiQue + HotpotQA + DR-Tulu
paper rubrics) against the full FRAMES, ResearchQA and HealthBench sets:

1. Exact duplicates after ``normalize_text`` (lowercase, no punctuation,
   no articles).
2. Near duplicates: candidates sharing at least one word 8-gram, flagged
   when word-set Jaccard overlap is >= the threshold.

Usage:
    uv run python scripts/check_overlap.py
    uv run python scripts/check_overlap.py --jaccard 0.5 --ngram 6 --show 20
"""

import argparse
from collections import defaultdict

from mas_deepr.config import get_settings
from mas_deepr.data import (
    Question,
    build_train_pool,
    load_dr_tulu_paper_rubrics,
    load_frames,
    load_health_bench,
    load_research_qa,
)
from mas_deepr.evals.graders import normalize_text


def ngrams(toks: list[str], n: int) -> set[str]:
    return {" ".join(toks[i : i + n]) for i in range(len(toks) - n + 1)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--ngram", type=int, default=8, help="n-gram length for candidate search"
    )
    parser.add_argument(
        "--jaccard",
        type=float,
        default=0.6,
        help="flag pairs at or above this word overlap",
    )
    parser.add_argument(
        "--show", type=int, default=10, help="max pairs printed per benchmark and kind"
    )
    args = parser.parse_args()

    s = get_settings()
    train = [
        q
        for q in build_train_pool(s) + load_dr_tulu_paper_rubrics(s)
        if q.split == "train"
    ]
    evals = {
        "frames": load_frames(s),
        "research_qa": load_research_qa(s),
        "health_bench": load_health_bench(s),
    }
    print(f"train questions: {len(train)}")

    # Pass 1 lookup: normalized text -> training question
    train_norm: dict[str, Question] = {}
    # Pass 2 lookup: n-gram -> training question indices
    index: dict[str, set[int]] = defaultdict(set)
    train_words: list[set[str]] = []
    for i, q in enumerate(train):
        norm = normalize_text(q.prompt)
        train_norm.setdefault(norm, q)
        toks = norm.split()
        train_words.append(set(toks))
        for g in ngrams(toks, args.ngram):
            index[g].add(i)

    for name, qs in evals.items():
        exact, near, ngram_hits = [], [], 0
        for q in qs:
            norm = normalize_text(q.prompt)
            if norm in train_norm:
                exact.append((q, train_norm[norm]))
                continue
            toks = norm.split()
            words = set(toks)
            cands = set().union(
                *(index.get(g, set()) for g in ngrams(toks, args.ngram))
            )
            if cands:
                ngram_hits += 1
            for i in cands:
                jac = len(words & train_words[i]) / len(words | train_words[i])
                if jac >= args.jaccard:
                    near.append((round(jac, 2), q, train[i]))

        print(
            f"\n{name}: {len(qs)} questions | exact: {len(exact)} | "
            f"near (jaccard>={args.jaccard}): {len(near)} | "
            f"share any {args.ngram}-gram: {ngram_hits}"
        )
        for q, t in exact[: args.show]:
            print(f"  [EXACT] {q.question_id} == {t.question_id}: {q.prompt[:90]!r}")
        for jac, q, t in sorted(near, key=lambda x: -x[0])[: args.show]:
            print(
                f"  [{jac}] {q.question_id}: {q.prompt[:90]!r}\n"
                f"        ~ {t.question_id}: {t.prompt[:90]!r}"
            )


if __name__ == "__main__":
    main()
