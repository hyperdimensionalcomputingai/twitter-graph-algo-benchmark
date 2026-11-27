"""Undirected PageRank on SNAP Twitter with lance-csr + icebug, matched to Graphistry's graph.

Graphistry's GFQL run loads the 2,420,766 rows as they are (its "2.4M edges"; 1,768,149 distinct
directed pairs) and matches edges undirected, so PageRank sees a multigraph: every row is an
undirected edge, and a reciprocal pair a->b, b->a is two parallel edges. Both lanes here give
icebug that graph as a simple undirected graph whose weight on a-b is the number of rows listing
a->b or b->a, which is the same PageRank. A self-loop is stored once with its row count
(22 self-loop rows in the file).

Setup (untimed): load data/twitter_combined.txt.gz rows as-is into Lance Person(id, degree) /
FOLLOWS(src, dst); degree = edge rows in + out.

Lane "export": fresh process per sample, open engine -> export_graph(directed=False, weight={},
default_weight=1.0), which gives every row weight 1 and sums them per undirected edge ->
fromCSR -> weighted PageRank on the whole graph.

Lane "pipeline": Graphistry's published query shape, warm in one process per cutoff:
  1+2a. export_subgraph of the edges incident to seeds (degree >= cutoff), as the same
        row-count-weighted undirected CSR -> fromCSR
  2b.   weighted PageRank on that subgraph
  3.    Cypher: edges of that subgraph incident to core nodes (score >= cutoff)
Their cutoffs are unpublished, so the seed cutoff is swept over degree percentiles.

  uv run python benchmark_twitter.py
On macOS icebug also needs `brew install libomp`.
"""

import gzip
import json
import platform
import resource
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data" / "twitter_combined.txt.gz"
LANCE = ROOT / "data" / "twitter_lance"
OUT = ROOT / "results"
WARMUPS, SAMPLES = 2, 5
DAMP, TOL, MAX_ITER = 0.85, 1e-6, 100  # cuGraph settings from Graphistry's run manifest
DEGREE_PCTS = [90, 95, 99]  # seed cutoffs, as degree percentiles (theirs are unpublished)
SCORE_PCT = 99.95  # core cutoff, as a percentile of subgraph scores
SEED_QUERY = (
    "MATCH (a:Person)-[:FOLLOWS]->(b:Person) WHERE a.degree >= $degree_cutoff OR b.degree >= $degree_cutoff "
    "RETURN a.id AS s, b.id AS t"
)
# Stage 3 stays inside the stage-1 subgraph: an edge must touch a core node and a seed.
CORE_QUERY = (
    "MATCH (a:Person)-[:FOLLOWS]->(b:Person) WHERE (a.id IN $core OR b.id IN $core) "
    "AND (a.degree >= $degree_cutoff OR b.degree >= $degree_cutoff) RETURN a.id AS s, b.id AS t"
)


def peak_mib() -> float:
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss  # bytes on macOS, KiB on Linux
    return rss / 2**20 if sys.platform == "darwin" else rss / 2**10


def prepare() -> dict:
    import lance
    import numpy as np
    import pyarrow as pa

    with gzip.open(RAW, "rt") as f:
        edges = np.loadtxt(f, dtype=np.int64).reshape(-1, 2)
    ids, degree = np.unique(edges, return_counts=True)
    lance.write_dataset(
        pa.table({"id": ids, "degree": degree}), LANCE / "Person.lance", mode="overwrite"
    )
    lance.write_dataset(
        pa.table({"src": edges[:, 0], "dst": edges[:, 1]}), LANCE / "FOLLOWS.lance", mode="overwrite"
    )
    pairs = edges[:, 0] * (ids.max() + 1) + edges[:, 1]
    return {
        "raw_rows": len(edges),
        "nodes": len(ids),
        "distinct_directed_pairs": len(np.unique(pairs)),
        "self_loops": int((edges[:, 0] == edges[:, 1]).sum()),
    }


def open_engine():
    import lance
    from lance_csr import CypherEngine, GraphConfig

    config = (
        GraphConfig.builder()
        .node_table("Person", "id")
        .rel_table("FOLLOWS", "Person", "Person", "src", "dst")
        .build()
    )
    return CypherEngine(
        config, {n: lance.dataset(LANCE / f"{n}.lance") for n in ("Person", "FOLLOWS")}
    )


def pagerank(ib, graph):
    pr = ib.centrality.PageRank(
        graph, damp=DAMP, tol=TOL, distributeSinks=ib.centrality.SinkHandling.DistributeSinks
    )
    pr.maxIterations = MAX_ITER
    return pr.run()


def export_child() -> dict:
    t = [time.perf_counter()]
    stages = {}

    def mark(name: str) -> None:
        t.append(time.perf_counter())
        stages[name] = {"seconds": t[-1] - t[-2], "peak_mib": peak_mib()}

    import icebug as ib

    mark("imports")
    engine = open_engine()
    mark("open engine")
    g = engine.export_graph(directed=False, weight={}, default_weight=1.0)
    mark("export_graph")
    graph = ib.Graph.fromCSR(
        g.num_nodes, False, g.out_indices, g.out_indptr, out_weights=g.out_weights
    )
    mark("fromCSR")
    pr = pagerank(ib, graph)
    mark("pagerank")
    return {
        "stages": stages,
        "total_seconds": sum(v["seconds"] for k, v in stages.items() if k != "imports"),
        "nodes": graph.numberOfNodes(),
        "edges": graph.numberOfEdges(),
        "iterations": pr.numberOfIterations(),
    }


def run_pipeline(ib, np, engine, degree_cutoff: int, score_cutoff: float) -> dict:
    t = [time.perf_counter()]
    stages = {}

    def mark(name: str) -> None:
        t.append(time.perf_counter())
        stages[name] = t[-1] - t[-2]

    params = {"degree_cutoff": degree_cutoff}
    g = engine.export_subgraph(SEED_QUERY, params, directed=False, default_weight=1.0)
    mark("1+2a export_subgraph")
    graph = ib.Graph.fromCSR(
        g.num_nodes, False, g.out_indices, g.out_indptr, out_weights=g.out_weights
    )
    mark("2a fromCSR")
    pr = pagerank(ib, graph)
    scores = np.asarray(pr.scores())
    mark("2b pagerank")
    core = g.node_keys.to_numpy()[scores >= score_cutoff].tolist()
    final = engine.execute(CORE_QUERY, {**params, "core": core})
    mark("3 core filter (Cypher)")
    return {
        "stages": stages,
        "total_seconds": sum(stages.values()),
        "sub_nodes": g.num_nodes,
        "sub_graph_edges": graph.numberOfEdges(),
        "iterations": pr.numberOfIterations(),
        "scores": scores,
        "keys": g.node_keys.to_numpy(),
        "core_nodes": len(core),
        "final_nodes": len(set(final["s"].to_pylist()) | set(final["t"].to_pylist())),
        "final_edges": final.num_rows,
    }


def pipeline_child(pct: float) -> dict:
    import icebug as ib
    import lance
    import numpy as np

    t0 = time.perf_counter()
    engine = open_engine()
    open_seconds = time.perf_counter() - t0
    # Untimed: pin cutoffs; check the seed rows against the raw rows.
    degree = lance.dataset(LANCE / "Person.lance").to_table(columns=["id", "degree"])
    ids, deg = degree["id"].to_numpy(), degree["degree"].to_numpy()
    degree_cutoff = int(np.percentile(deg, pct))
    raw = lance.dataset(LANCE / "FOLLOWS.lance").to_table()
    seeds = ids[deg >= degree_cutoff]
    seed_rows = np.isin(raw["src"].to_numpy(), seeds) | np.isin(raw["dst"].to_numpy(), seeds)
    rows = engine.execute(SEED_QUERY, {"degree_cutoff": degree_cutoff}).num_rows
    assert rows == int(seed_rows.sum()), "seed edges mismatch"
    first = run_pipeline(ib, np, engine, degree_cutoff, np.inf)
    score_cutoff = float(np.percentile(first["scores"], SCORE_PCT))
    runs = [run_pipeline(ib, np, engine, degree_cutoff, score_cutoff) for _ in range(WARMUPS + SAMPLES)]
    np.savez(OUT / f"icebug_scores_p{pct:g}.npz", id=first["keys"], score=first["scores"])
    for r in runs:
        r.pop("scores"), r.pop("keys")
    runs = runs[WARMUPS:]
    return {
        "degree_pct": pct,
        "degree_cutoff": degree_cutoff,
        "seeds": int((deg >= degree_cutoff).sum()),
        "score_pct": SCORE_PCT,
        "score_cutoff": score_cutoff,
        "open_engine_seconds": open_seconds,
        "peak_mib": peak_mib(),
        "seed_rows": rows,
        "samples": runs,
    }


def child(args: list[str]) -> dict:
    return export_child() if args[0] == "export" else pipeline_child(float(args[1]))


def spawn(*args: str) -> dict:
    out = subprocess.run(
        [sys.executable, __file__, "--child", *args], check=True, capture_output=True, text=True
    ).stdout
    return json.loads(out.strip().splitlines()[-1])


def main() -> None:
    import icebug
    import lance_csr

    OUT.mkdir(exist_ok=True)
    counts = prepare()
    export_runs = [spawn("export") for _ in range(WARMUPS + SAMPLES)][WARMUPS:]
    pipelines = [spawn("pipeline", str(p)) for p in DEGREE_PCTS]

    def spread(xs):
        return {"median": statistics.median(xs), "min": min(xs), "max": max(xs)}

    report = {
        "host": {"machine": platform.machine(), "os": platform.platform(),
                 "python": platform.python_version()},
        "versions": {"icebug": icebug.__version__, "lance_csr": lance_csr.__version__},
        "settings": {"damp": DAMP, "tol": TOL, "max_iter": MAX_ITER, "directed": False,
                 "weights": "rows per undirected edge (multigraph)",
                     "sinks": "DistributeSinks", "warmups": WARMUPS, "samples": SAMPLES},
        "prepare_counts": counts,
        "export": {"samples": export_runs,
                   "total_seconds": spread([r["total_seconds"] for r in export_runs])},
        "pipeline": pipelines,
    }
    (OUT / f"twitter_{int(time.time())}.json").write_text(json.dumps(report, indent=2))

    print(f"input: {counts}")
    r0 = export_runs[0]
    print(f"\nexport lane: {r0['nodes']:,} nodes, {r0['edges']:,} edges, {r0['iterations']} iter")
    for s in ("open engine", "export_graph", "fromCSR", "pagerank"):
        print(f"  {s:<24} {statistics.median(r['stages'][s]['seconds'] for r in export_runs):.3f} s")
    tot = report["export"]["total_seconds"]
    print(f"  {'total':<24} {tot['median']:.3f} s (min {tot['min']:.3f}, max {tot['max']:.3f})")
    for p in pipelines:
        r0, sm = p["samples"][0], p["samples"]
        print(f"\npipeline, seeds = degree >= {p['degree_cutoff']} (p{p['degree_pct']:g}, "
              f"{p['seeds']:,} seeds), core = score >= {p['score_cutoff']:.3g} (p{SCORE_PCT})")
        print(f"  subgraph {r0['sub_nodes']:,} nodes / {p['seed_rows']:,} edge rows "
              f"({r0['sub_graph_edges']:,} weighted undirected edges), "
              f"{r0['iterations']} iter; core {r0['core_nodes']} -> final "
              f"{r0['final_nodes']:,} nodes / {r0['final_edges']:,} edge rows")
        for s in r0["stages"]:
            print(f"  {s:<24} {statistics.median(r['stages'][s] for r in sm):.3f} s")
        tot = spread([r["total_seconds"] for r in sm])
        print(f"  {'total (warm)':<24} {tot['median']:.3f} s (min {tot['min']:.3f}, "
              f"max {tot['max']:.3f}); open engine {p['open_engine_seconds']:.3f} s; "
              f"peak {p['peak_mib']:.0f} MiB")

if __name__ == "__main__":
    if "--child" in sys.argv:
        print(json.dumps(child(sys.argv[sys.argv.index("--child") + 1 :])))
    else:
        main()
