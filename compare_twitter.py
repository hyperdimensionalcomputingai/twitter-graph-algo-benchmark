"""Run Graphistry's published Twitter pipeline on GFQL CPU and Neo4j GDS, on the same rows,
degrees and cutoffs as the latest benchmark_twitter.py run, and compare core sets with icebug's.

GFQL CPU: the page's query, engine="pandas", igraph PageRank, warm from resident frames.
Neo4j GDS: Neo4j 2026.10.2 + GDS 2026.10.2 (community, 4-core limit) in Docker. Per run: Cypher-aggregation
projection of the seed edges (undirected, parallel edges kept), PageRank streamed into the core
expansion, projection dropped. No property writes, unlike Graphistry's Neo4j arm.

  docker run -d --name twitter-neo4j -p 7687:7687 -e NEO4J_AUTH=neo4j/benchmark-local \
    -e 'NEO4J_PLUGINS=["graph-data-science"]' -e NEO4J_server_memory_heap_max__size=4G \
    -v "$PWD/data/neo4j_import:/import" neo4j:2026.10.2-community
  uv run --group compare python compare_twitter.py
"""

import json
import statistics
import time
from pathlib import Path

import graphistry
import igraph
import lance
import neo4j
import numpy as np
import pyarrow.csv as pacsv

from benchmark_twitter import DAMP, LANCE, MAX_ITER, OUT, SAMPLES, TOL, WARMUPS

ROOT = Path(__file__).resolve().parent
IMPORT = ROOT / "data" / "neo4j_import"
GFQL_QUERY = """
GRAPH g1 = GRAPH { MATCH (n)-[e]-(m) WHERE n.degree >= $degree_cutoff }
GRAPH g2 = GRAPH { USE g1 CALL graphistry.igraph.pagerank.write({directed: false}) }
GRAPH { USE g2 MATCH (n)-[e]-(m) WHERE n.pagerank >= $pagerank_cutoff }
"""
PROJECT = """
MATCH (a:Person)-[:FOLLOWS]->(b:Person) WHERE a.degree >= $d OR b.degree >= $d
WITH gds.graph.project('sub', a, b, {}, {undirectedRelationshipTypes: ['*']}) AS g
RETURN g.nodeCount AS nodes, g.relationshipCount AS rels
"""
# GDS scores aren't normalized: they sum to the node count, so the cutoff scales by it.
RANK_AND_EXPAND = """
CALL gds.pageRank.stream('sub', {dampingFactor: $damp, maxIterations: $iters, tolerance: $tol})
YIELD nodeId, score WHERE score >= $pc
WITH gds.util.asNode(nodeId) AS c
MATCH (c)-[:FOLLOWS]-(m) WHERE c.degree >= $d OR m.degree >= $d
RETURN c.id AS c, m.id AS m
"""


def spread(xs):
    return {"median": statistics.median(xs), "min": min(xs), "max": max(xs)}


def timed(fn):
    runs = []
    for _ in range(WARMUPS + SAMPLES):
        t = time.perf_counter()
        out = fn()
        runs.append(time.perf_counter() - t)
    return out, spread(runs[WARMUPS:])


def jaccard(a, b):
    return len(a & b) / len(a | b)


def main() -> None:
    report = json.loads(sorted(OUT.glob("twitter_*.json"))[-1].read_text())
    persons = lance.dataset(LANCE / "Person.lance").to_table().to_pandas()
    follows = lance.dataset(LANCE / "FOLLOWS.lance").to_table().to_pandas()
    g = graphistry.edges(follows, "src", "dst").nodes(persons, "id")

    IMPORT.mkdir(exist_ok=True)
    pacsv.write_csv(lance.dataset(LANCE / "Person.lance").to_table(), IMPORT / "person.csv")
    pacsv.write_csv(lance.dataset(LANCE / "FOLLOWS.lance").to_table(), IMPORT / "follows.csv")
    driver = neo4j.GraphDatabase.driver("bolt://localhost:7687", auth=("neo4j", "benchmark-local"))
    with driver.session() as s:
        count = s.run("MATCH ()-[r:FOLLOWS]->() RETURN count(r) AS n").single()["n"]
        if count != len(follows):  # untimed load
            s.run("MATCH (n) CALL { WITH n DETACH DELETE n } IN TRANSACTIONS").consume()
            s.run("CREATE CONSTRAINT IF NOT EXISTS FOR (p:Person) REQUIRE p.id IS UNIQUE").consume()
            s.run("LOAD CSV WITH HEADERS FROM 'file:///person.csv' AS r CALL { WITH r "
                  "CREATE (:Person {id: toInteger(r.id), degree: toInteger(r.degree)}) } "
                  "IN TRANSACTIONS OF 50000 ROWS").consume()
            s.run("LOAD CSV WITH HEADERS FROM 'file:///follows.csv' AS r CALL { WITH r "
                  "MATCH (a:Person {id: toInteger(r.src)}), (b:Person {id: toInteger(r.dst)}) "
                  "CREATE (a)-[:FOLLOWS]->(b) } IN TRANSACTIONS OF 50000 ROWS").consume()
            count = s.run("MATCH ()-[r:FOLLOWS]->() RETURN count(r) AS n").single()["n"]
        assert count == len(follows), f"Neo4j has {count} FOLLOWS, expected {len(follows)}"
        gds_version = s.run("RETURN gds.version() AS v").single()["v"]
        neo4j_version = s.run("CALL dbms.components() YIELD name, versions WHERE name = 'Neo4j Kernel' RETURN versions[0] AS v").single()["v"]

    results = []
    for p in report["pipeline"]:
        d, pc = p["degree_cutoff"], p["score_cutoff"]
        ice = np.load(OUT / f"icebug_scores_p{p['degree_pct']:g}.npz")
        ice_core = set(ice["id"][ice["score"] >= pc].tolist())
        ice_final = p["samples"][0]["final_nodes"]

        params = {"degree_cutoff": d, "pagerank_cutoff": pc}
        out, gfql_t = timed(lambda: g.gfql(GFQL_QUERY, params=params, engine="pandas"))
        nodes = out._nodes
        gfql_core = set(nodes.loc[nodes["pagerank"] >= pc, "id"].tolist())

        def neo4j_run():
            with driver.session() as s:
                t0 = time.perf_counter()
                proj = s.run(PROJECT, d=d).single()
                t1 = time.perf_counter()
                rows = s.run(RANK_AND_EXPAND, d=d, pc=pc * proj["nodes"], damp=DAMP,
                             iters=MAX_ITER, tol=TOL).data()
                t2 = time.perf_counter()
                s.run("CALL gds.graph.drop('sub') YIELD graphName RETURN graphName").consume()
                return proj, rows, {"project": t1 - t0, "pagerank+expand": t2 - t1,
                                    "drop": time.perf_counter() - t2}

        (proj, rows, neo_stages), neo_t = timed(neo4j_run)
        neo_core = {r["c"] for r in rows}
        neo_final = neo_core | {r["m"] for r in rows}
        results.append({
            "degree_pct": p["degree_pct"], "degree_cutoff": d, "score_cutoff": pc,
            "icebug": {"seconds": spread([r["total_seconds"] for r in p["samples"]]),
                       "core": len(ice_core), "final_nodes": ice_final},
            "gfql_cpu": {"seconds": gfql_t, "core": len(gfql_core), "final_nodes": len(nodes),
                         "final_edges": len(out._edges),
                         "core_jaccard_vs_icebug": jaccard(gfql_core, ice_core)},
            "neo4j_gds": {"seconds": neo_t, "last_stages": neo_stages,
                          "projection": {"nodes": proj["nodes"], "rels": proj["rels"]},
                          "core": len(neo_core), "final_nodes": len(neo_final),
                          "core_jaccard_vs_icebug": jaccard(neo_core, ice_core)},
        })
    driver.close()

    out = {"versions": {"graphistry": graphistry.__version__, "igraph": igraph.__version__,
                        "neo4j": neo4j_version, "gds": gds_version},
           "icebug_report": report.get("versions"), "results": results}
    (OUT / f"compare_{int(time.time())}.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out["versions"]))
    for r in results:
        print(f"\nseeds degree >= {r['degree_cutoff']} (p{r['degree_pct']:g}), "
              f"core score >= {r['score_cutoff']:.3g}")
        for k in ("icebug", "gfql_cpu", "neo4j_gds"):
            v = r[k]
            j = v.get("core_jaccard_vs_icebug")
            print(f"  {k:<10} {v['seconds']['median']:7.3f} s (min {v['seconds']['min']:.3f}, "
                  f"max {v['seconds']['max']:.3f})  core {v['core']}, final {v['final_nodes']:,} nodes"
                  + (f", core Jaccard vs icebug {j:.3f}" if j is not None else ""))


if __name__ == "__main__":
    main()
