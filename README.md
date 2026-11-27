# Twitter Graph Algorithm Benchmark

A graph algorithm benchmark on the SNAP Twitter social graph, showcasing [lance-csr](https://lance-csr.hdclabs.ai/) + [icebug](https://github.com/Ladybug-Memory/icebug).

lance-csr is a Rust Cypher engine over Lance tables. It filters the graph and exports the matching subgraph as weighted CSR arrays in Apache Arrow. icebug's C++ core reads those Arrow buffers in place, with no copy, and runs PageRank on them. The workload is the filter → PageRank → filter pipeline from [Graphistry's GFQL benchmark](https://pygraphistry.readthedocs.io/en/latest/gfql/benchmark_filter_pagerank.html). For reference, the same pipeline also runs on GFQL CPU (pandas + igraph) and on Neo4j + GDS.

## The pipeline

The data is [SNAP's Twitter graph](https://snap.stanford.edu/data/ego-Twitter.html): 81,306 accounts and 2,420,766 raw follow rows. As in Graphistry's run, every row is kept as an undirected edge.

1. **Seed filter:** keep every edge that touches an account with degree at or above a cutoff.
2. **Rank:** run undirected PageRank on that subgraph (damping 0.85, tolerance 1e-6, at most 100 iterations).
3. **Core filter:** keep the subgraph edges that touch an account whose score clears a second cutoff.

The seed cutoff is swept over the 90th, 95th and 99th degree percentiles. The core cutoff is the 99.95th percentile of scores in each subgraph.

## Results

These are median warm timings over five runs, on an Apple M5 laptop (10 cores, 24 GB). Versions: lance-csr 0.15.0, icebug 13.6, PyGraphistry 0.62.2 with igraph 1.0.0, and Neo4j 2026.10.2 with GDS 2026.10.2 (community edition, in Docker).

| Seed cutoff | Subgraph | lance-csr + icebug | GFQL CPU | Neo4j + GDS |
|---|---|---|---|---|
| degree ≥ 122 (p90) | 78,101 nodes, 1,879,975 rows | **0.119 s** | 1.860 s | 3.620 s |
| degree ≥ 216 (p95) | 68,992 nodes, 1,548,606 rows | **0.107 s** | 1.543 s | 3.154 s |
| degree ≥ 658 (p99) | 44,302 nodes, 874,774 rows | **0.071 s** | 0.920 s | 2.315 s |

At every cutoff, all three engines select the same core and final account sets. icebug's PageRank on the full graph matches networkx on the undirected multigraph to within 1.3e-9.

Each engine starts a timed run from different data:

- GFQL starts from pandas frames that are already in memory.
- lance-csr scans the Lance files on every run, with its CSR index off.
- Neo4j builds a new GDS projection on every run, and community GDS is limited to 4 cores.

### Where the time is spent

`profile_twitter.py` profiles one warm run of each pipeline at the p95 cutoff (1.55M edge rows):

| Step | GFQL CPU (pandas + igraph) | lance-csr + icebug |
|---|---|---|
| Traversal filters | 0.370 s | 0.019 s (core filter only) |
| Build the algorithm's graph | 0.561 s | 0.060 s (seed scan 0.015 s + CSR build 0.045 s) |
| PageRank | 0.196 s | 0.021 s |
| Scores back into frames | 0.665 s | – |
| **Total, unprofiled median** | **1.501 s** | **0.110 s** |

On GFQL CPU, PageRank takes only about 11% of the run. About 68% goes to moving data between pandas and igraph:

- `to_igraph` builds the igraph graph through pandas `to_dict`, which turns each edge value into a Python object.
- `from_igraph` rebuilds the whole edge frame after PageRank, although the pipeline only needs one new column of node scores.

lance-csr + icebug never leaves columnar memory:

- lance-csr scans the Lance files and builds the weighted CSR in Rust. Its largest cost (about 45 ms) is real work: mapping account IDs to dense indices, folding duplicate rows into weights, and sorting the adjacency lists.
- `Graph.fromCSR` reads the Arrow buffers without a copy, in about 50 µs.
- icebug's multi-threaded PageRank finishes in 21 ms, compared with igraph's 196 ms on the same subgraph.

The next target is CSR construction, which is now the largest single step. We didn't test GFQL on a GPU, where cuDF and cuGraph keep the data on the device and avoid most of the conversion cost.

## Running it

Install [uv](https://docs.astral.sh/uv/). On macOS, icebug also needs OpenMP:

```bash
brew install libomp
```

Download the data into `data/`:

```bash
mkdir -p data && curl -L -o data/twitter_combined.txt.gz https://snap.stanford.edu/data/twitter_combined.txt.gz
```

Run the lance-csr + icebug benchmark. It writes the Lance tables to `data/twitter_lance` and saves a report to `results/twitter_*.json`:

```bash
uv run python benchmark_twitter.py
```

Check the CSR weights and the PageRank scores against networkx:

```bash
uv run --with networkx --with scipy python check_twitter_graph.py
```

The comparison runs need Neo4j with GDS in Docker:

```bash
docker run -d --name twitter-neo4j -p 7687:7687 -e NEO4J_AUTH=neo4j/benchmark-local \
  -e 'NEO4J_PLUGINS=["graph-data-science"]' -e NEO4J_server_memory_heap_max__size=4G \
  -v "$PWD/data/neo4j_import:/import" neo4j:2026.10.2-community
```

Then run GFQL CPU and Neo4j + GDS at the same cutoffs. The first run loads the graph into Neo4j, which isn't timed:

```bash
uv run --group compare python compare_twitter.py
```

Profile GFQL CPU and lance-csr + icebug side by side. The optional argument is the degree percentile, and the default is 95:

```bash
uv run --group compare python profile_twitter.py
```

## Files

| File | What it does |
|---|---|
| `benchmark_twitter.py` | Loads the raw rows into Lance and times the lance-csr + icebug pipeline, plus a whole-graph `export_graph` lane |
| `check_twitter_graph.py` | Checks the CSR edge weights on a small fixture and on the full graph, and compares icebug's PageRank with networkx |
| `compare_twitter.py` | Runs GFQL CPU and Neo4j + GDS at the same cutoffs, and checks that their core sets agree with icebug's |
| `profile_twitter.py` | Shows a `cProfile` breakdown of one warm run of GFQL CPU next to one of lance-csr + icebug |
| `results/` | Holds the JSON reports and icebug's score files |

## Acknowledgements

The workload, dataset and PageRank settings come from the Graphistry team's [filter and PageRank benchmark](https://pygraphistry.readthedocs.io/en/latest/gfql/benchmark_filter_pagerank.html) in the GFQL docs. Thanks to them for publishing it.
