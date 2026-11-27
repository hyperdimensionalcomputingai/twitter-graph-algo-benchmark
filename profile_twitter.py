"""Profile one warm pipeline run of GFQL CPU (pandas + igraph) and Lance-CSR + icebug side by side.

Both run Graphistry's Twitter query at the same seed and core cutoffs, read from the latest
benchmark_twitter.py run. Each step is the cumulative cProfile time of the call that does it;
"other" is what's left of the profiled total. cProfile adds overhead to Python-heavy code (GFQL)
more than to native calls (lance-csr, icebug), so the unprofiled warm medians are printed too.

  uv run --group compare python profile_twitter.py [degree percentile, default 95]
"""

import cProfile
import json
import pstats
import statistics
import sys
import time
import warnings

import graphistry
import icebug as ib
import lance
import numpy as np

from benchmark_twitter import LANCE, OUT, SEED_QUERY, open_engine, run_pipeline
from compare_twitter import GFQL_QUERY

warnings.filterwarnings("ignore")  # graphistry's edge-index notices

# (step, GFQL call, icebug call): (file suffix, function name), None when the step has no call.
STEPS = [
    ("traversal (seed + core filters)", ("compute/gfql_unified.py", "_chain_dispatch"),
     ("lance_csr/cypher.py", "execute")),
    ("build algorithm graph", ("plugins/igraph.py", "to_igraph"),
     ("lance_csr/cypher.py", "export_subgraph")),
    ("PageRank", ("igraph/structural.py", "_pagerank"), ("benchmark_twitter.py", "pagerank")),
    ("scores back to frames", ("plugins/igraph.py", "from_igraph"), None),
]
NOTES = {
    "icebug": "icebug: export_subgraph does the seed filter and builds the weighted CSR in one "
    "call (its two indented rows split it: the seed query timed alone, and the rest as the CSR "
    "build); the Cypher call is the core filter; fromCSR and reading scores are in 'other'."
}


def profile(fn):
    pr = cProfile.Profile()
    pr.enable()
    fn()
    pr.disable()
    stats = pstats.Stats(pr).stats
    total = max(v[3] for v in stats.values())

    def cum(call):
        if call is None:
            return None
        suffix, name = call
        return max((v[3] for (f, _, n), v in stats.items() if f.endswith(suffix) and n == name),
                   default=0.0)

    return total, cum


def warm_median(fn, n=5):
    fn()
    runs = []
    for _ in range(n):
        t = time.perf_counter()
        fn()
        runs.append(time.perf_counter() - t)
    return statistics.median(runs)


def main() -> None:
    pct = float(sys.argv[1]) if len(sys.argv) > 1 else 95
    report = json.loads(sorted(OUT.glob("twitter_*.json"))[-1].read_text())
    p = next(x for x in report["pipeline"] if x["degree_pct"] == pct)
    d, pc = p["degree_cutoff"], p["score_cutoff"]

    persons = lance.dataset(LANCE / "Person.lance").to_table().to_pandas()
    follows = lance.dataset(LANCE / "FOLLOWS.lance").to_table().to_pandas()
    g = graphistry.edges(follows, "src", "dst").nodes(persons, "id")
    engine = open_engine()

    def gfql():
        return g.gfql(GFQL_QUERY, params={"degree_cutoff": d, "pagerank_cutoff": pc}, engine="pandas")

    def icebug():
        return run_pipeline(ib, np, engine, d, pc)

    # Self-check: same final node count from both before timing anything.
    nodes = gfql()._nodes
    ice = icebug()
    assert len(nodes) == ice["final_nodes"], (len(nodes), ice["final_nodes"])

    warm = {"gfql": warm_median(gfql), "icebug": warm_median(icebug)}
    (g_total, g_cum), (i_total, i_cum) = profile(gfql), profile(icebug)
    seed_scan = warm_median(lambda: engine.execute(SEED_QUERY, {"degree_cutoff": d}))

    print(f"p{pct:g}: seeds degree >= {d}, core score >= {pc:.3g}; "
          f"final {ice['final_nodes']:,} nodes in both\n")
    head = f"{'step':<34}{'GFQL CPU (pandas + igraph)':>28}{'Lance-CSR + icebug':>24}"
    print(head + "\n" + "-" * len(head))

    def cell(sec, total):
        return "-" if sec is None else f"{sec:6.3f} s {100 * sec / total:4.0f}%"

    g_rest, i_rest = g_total, i_total
    for step, g_call, i_call in STEPS:
        gs, is_ = g_cum(g_call), i_cum(i_call)
        g_rest -= gs or 0
        i_rest -= is_ or 0
        if step == "build algorithm graph":
            # export_subgraph is one Rust call: estimate its scan as the seed query run alone.
            print(f"{'  seed scan (Cypher, run alone)':<34}{'-':>28}{cell(seed_scan, i_total):>24}")
            print(f"{'  CSR build (export - scan)':<34}{'-':>28}"
                  f"{cell(is_ - seed_scan, i_total):>24}")
        print(f"{step:<34}{cell(gs, g_total):>28}{cell(is_, i_total):>24}")
    print(f"{'other':<34}{cell(g_rest, g_total):>28}{cell(i_rest, i_total):>24}")
    print("-" * len(head))
    print(f"{'total (profiled)':<34}{cell(g_total, g_total):>28}{cell(i_total, i_total):>24}")
    print(f"{'total (warm, unprofiled median)':<34}{warm['gfql']:>21.3f} s{warm['icebug']:>17.3f} s")
    print("\n" + NOTES["icebug"])


if __name__ == "__main__":
    main()
