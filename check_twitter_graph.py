"""Check that both benchmark lanes give icebug Graphistry's graph, and that the scores are right.

1. A fixture with a duplicate row, a reciprocal pair and a self-loop gets the expected weights
   from export_graph and from export_subgraph (the pipeline lane's export).
2. On the full Twitter rows, export_subgraph of every row equals export_graph.
3. icebug's weighted undirected PageRank on them matches networkx's PageRank on the raw rows as
   an undirected multigraph (every row an edge, parallel edges kept).

  uv run --with networkx --with scipy python check_twitter_graph.py
"""

import gzip

import icebug as ib
import networkx as nx
import numpy as np
import pyarrow as pa
from lance_csr import CypherEngine, GraphConfig

from benchmark_twitter import RAW, open_engine

# 1. Fixture: 1->2 twice, 2->1 (reciprocal), 2->3, 3->3 (self-loop).
config = (
    GraphConfig.builder()
    .node_table("Person", "id")
    .rel_table("FOLLOWS", "Person", "Person", "src", "dst")
    .build()
)
src, dst = [1, 1, 2, 2, 3], [2, 2, 1, 3, 3]
fixture = CypherEngine(
    config, {"Person": pa.table({"id": [1, 2, 3]}), "FOLLOWS": pa.table({"src": src, "dst": dst})}
)
g = fixture.export_graph(directed=False, weight={}, default_weight=1.0)
expected = ([0, 1, 3, 5], [1, 0, 2, 1, 2], [3.0, 3.0, 1.0, 1.0, 1.0])
assert (g.out_indptr.to_pylist(), g.out_indices.to_pylist(), g.out_weights.to_pylist()) == expected
sub = fixture.export_subgraph(
    "MATCH (a:Person)-[:FOLLOWS]->(b:Person) RETURN a.id, b.id", directed=False, default_weight=1.0
)
assert (sub.out_indptr.to_pylist(), sub.out_indices.to_pylist(), sub.out_weights.to_pylist()) == expected
print("fixture: duplicate, reciprocal and self-loop weights as expected")

# 2. Full graph: export_subgraph of every row equals export_graph.
with gzip.open(RAW, "rt") as f:
    rows = np.loadtxt(f, dtype=np.int64).reshape(-1, 2)
engine = open_engine()
g = engine.export_graph(directed=False, weight={}, default_weight=1.0)
sub = engine.export_subgraph(
    "MATCH (a:Person)-[:FOLLOWS]->(b:Person) RETURN a.id, b.id", directed=False, default_weight=1.0
)
for name in ("node_keys", "out_indptr", "out_indices", "out_weights"):
    assert getattr(sub, name).equals(getattr(g, name)), name
keys = g.node_keys.to_numpy()
assert (np.diff(keys) > 0).all(), "node table isn't in sorted id order"
si, di = np.searchsorted(keys, rows[:, 0]), np.searchsorted(keys, rows[:, 1])
print(f"full graph: export_subgraph == export_graph ({len(rows):,} rows -> "
      f"{len(g.out_indices):,} CSR entries, weight total {g.out_weights.to_numpy().sum():,.0f})")

# 3. Scores: icebug weighted PageRank vs networkx on the undirected multigraph, tight tolerances.
graph = ib.Graph.fromCSR(g.num_nodes, False, g.out_indices, g.out_indptr, out_weights=g.out_weights)
pr = ib.centrality.PageRank(
    graph, damp=0.85, tol=1e-12, distributeSinks=ib.centrality.SinkHandling.DistributeSinks
)
pr.maxIterations = 1000
ours = np.asarray(pr.run().scores())
multi = nx.MultiGraph()
multi.add_nodes_from(range(g.num_nodes))
multi.add_edges_from(zip(si.tolist(), di.tolist()))
ref = nx.pagerank(multi, alpha=0.85, tol=1e-12, max_iter=1000)
ref = np.array([ref[i] for i in range(g.num_nodes)])
simple = nx.pagerank(nx.Graph(multi), alpha=0.85, tol=1e-12, max_iter=1000)
simple = np.array([simple[i] for i in range(g.num_nodes)])
top = lambda x: set(np.argsort(-x)[:100].tolist())  # noqa: E731
print(f"PageRank vs networkx multigraph: max |diff| {np.abs(ours - ref).max():.2e} "
      f"(scores up to {ref.max():.2e}); top-100 overlap {len(top(ours) & top(ref))}")
print(f"for scale, networkx simple graph vs multigraph: max |diff| "
      f"{np.abs(simple - ref).max():.2e}; top-100 overlap {len(top(simple) & top(ref))}")
# The two stop on different convergence tests; 1e-8 is about 1e-5 of the top score.
assert np.abs(ours - ref).max() < 1e-8
