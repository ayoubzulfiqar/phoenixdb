# PhoenixDB roadmap

## Query-adaptive vector search with TIGER

**Status** — Proposed research and implementation plan.

**Goal:** Improve the latency and throughput of approximate vector search at
matched recall for queries that differ from the distribution of stored vectors.
The first target is text-to-image or text-to-video retrieval using embeddings
from the same multimodal model. Ordinary text retrieval and metadata-filtered
search are regression controls.

TIGER adds graph edges learned from earlier queries and uses the nearest
neighbors of similar queries to seed a new search. It also proposes a distance
cutoff and a progress-based stopping rule. The paper's reported 5.7× HNSW
throughput gain at 0.95 Recall@100 came from WebVid. PhoenixDB needs its own
measurements before adopting the approach.
[TIGER preprint](https://arxiv.org/abs/2612.08964)

Junyao Wang, Xirui Liu, Chen Feng, Panagiotis Karras, and Jieming Shi,
*TIGER: Traversal-Informed Graph Enhancement with Query-Adaptive Search for
OOD Vector Queries*. The [archived PDF](papers/phoenixdb.pdf) is an exact copy
of arXiv:2612.08964v1. The arXiv listing identifies the preprint license as
[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/), and the PDF
retains its original proceedings notice.

### Where it fits

The first integration point is the Rust [HNSW traversal](rust/src/vector/hnsw.rs).
Its layer search already accepts multiple entry points, while the current query
path descends from one graph entry before searching layer zero. Keep ownership of
search policy and graph lifetime in the [vector engine](rust/src/vector/mod.rs).
[Collection search](rust/src/collection/mod.rs) should continue to own metadata
filtering, active embedding references, BM25 candidates, and rank fusion.

The default HNSW path, exact search for up to 512 live vectors, exact scans for
small filtered subsets, and existing exact fallback behavior remain the
baseline. The initial experiment is Rust-only and in memory. Public Dart APIs,
the C ABI, and the database and vector file formats stay stable through the
benchmark and prototype phases.

### Phase 1 — Establish the baseline

- [ ] Extend the existing [vector benchmark](rust/tests/vector_bench.rs) with
  a reproducible cross-modal dataset from the paper, a same-model text retrieval
  dataset, and filtered workloads at several selectivities. Include sizes below
  and well above the exact-scan threshold and at least one representative ARM
  device alongside a desktop run.
- [ ] Split query history, tuning queries, and held-out evaluation queries.
  Remove duplicates across splits. Record dataset revision, embedding model,
  dimensions, distance metric, seed, dataset size, and hardware. Keep any large
  data outside the repository and document how to obtain it.
- [ ] Reuse exact search to compute ground truth. Compare stock HNSW with an
  `ef_search` sweep at Recall@10 and Recall@100. For filtered cases, search the
  allowed subset exhaustively for the oracle. Include application-level hybrid
  queries so the benchmark shows whether candidate gains improve final results.
- [ ] Record recall, p50/p95/p99 latency, throughput, distance evaluations,
  peak memory, index size, build time, and cold/warm behavior. Include auxiliary
  history lookup and seed scoring in the query timings.

**Gate:** Continue if a representative cross-modal workload shows a repeatable
recall or latency gap with tuned HNSW. Record the baseline and select the target
recall before evaluating the prototype.

### Phase 2 — Prototype query-adaptive starting points

- [ ] Add an internal, opt-in Rust search policy. Build a bounded in-memory
  index from an explicitly supplied set of query embeddings and their exact
  nearest live vectors. Use exact history lookup for small samples and measure
  an auxiliary HNSW index when history lookup dominates.
- [ ] Retrieve similar historical queries, collect their neighbor IDs, and
  resolve those IDs against the current vector state. Bound and deduplicate the
  seeds, score them against the current query, and use them with the normal
  graph entry. Cap the initial beam, including the initial result heap, and
  preserve stable ordering for equal distances.
- [ ] Apply the existing deletion and result-acceptance rules to seeds and
  discovered candidates. A traversal node can be useful without being eligible
  for results. At the collection boundary, return only vectors visible through
  the active embedding references and requested metadata filter.
- [ ] Use stock HNSW when there is no usable history, the neighbors have gone
  stale, or a budget is exhausted. Keep the existing filtered exact fallback.
  Test empty history, duplicate seeds, replaced and deleted vectors, narrow
  filters, all supported metrics, and concurrent search and writes.

**Gate:** Measure seeding alone against the tuned baseline on held-out queries.
Advance if it earns a measurable improvement at matched recall after accounting
for the history lookup. Compare it against stock HNSW for every control workload.

### Phase 3 — Evaluate the remaining TIGER techniques

- [ ] Add distance cutoff and progress-based stopping independently behind the
  experimental policy. Use distances in the engine's ordering convention for
  each metric. Keep early termination disabled when the accepted result set is
  underfilled, and measure the rate of fallback to stock search.
- [ ] Prototype graph enhancement offline. Compute exact neighbors for bounded
  historical samples, replay graph traversal with a narrow beam, and propose
  directed layer-zero edges from reached neighbors to missed neighbors. Rank
  proposed edges by observed use during replay and retain them within a bounded
  per-node budget. Start with an in-memory overlay so the standard adjacency
  lists and on-disk snapshot format are unaffected during the experiment.
- [ ] Run ablations for seeds, cutoff, early stopping, and graph augmentation.
  Measure each change independently and in combination. Include query drift,
  sparse filters, cold starts, and workloads with inserts, replacements, and
  deletes. Retain only changes that improve the agreed workload within its
  recall, latency, and memory budgets.

**Proposed pilot gate:** At matched recall within 0.5 percentage points, target
at least 20% lower p95 latency on the chosen cross-modal workload on target
hardware. Aim for no more than 5% p95 regression on control workloads and no
increase in invalid or underfilled results. Set explicit peak-memory, index
size, and offline rebuild budgets from Phase 1 before approving a rollout. Treat
these figures as provisional acceptance targets and report measured results separately.

### Phase 4 — Design persistence and lifecycle

- [ ] Persist training data or a graph overlay only if its measured benefit
  justifies the storage and maintenance cost. Use an optional, versioned sidecar
  keyed to a verified vector-store generation or covered prefix. Bind it to the
  metric, dimensions, and application-provided embedding-model identity. Keep
  the base vector data and HNSW snapshot sufficient to reopen the database.
- [ ] Build outside the write lock using a stable view. Revalidate the source
  before installing or atomically publishing the completed artifact. Readers
  should see either a complete compatible overlay or normal HNSW. Discard or
  rebuild derived state after incompatible replacement, compaction, or restore.
- [ ] Use stable vector references or generation-checked ordinals. Recheck
  liveness and collection visibility at query time. Document how training and
  history are invalidated after inserts, deletes, bulk updates, embedding-model
  changes, and query-distribution drift.
- [ ] Keep raw query capture disabled. Require an explicit source and opt-in
  retention policy before storing query embeddings, which can contain sensitive
  information. Bound history size and provide a way to clear it. Omit history
  from backup exports by default; validate or rebuild the optional search state
  after restore.
- [ ] Test older stores, malformed and truncated sidecars, stale generation
  references, interrupted publication, reopen, compaction, backup/restore, and
  concurrent readers and writers. The fallback must preserve usable vector
  search whenever derived state is missing or invalid.

### Phase 5 — Integrate and release an opt-in feature

- [ ] Define the smallest stable Rust option after the prototype converges.
  Use additive, versioned FFI entry points when needed to preserve existing
  signatures and option layouts. Then add equivalent Dart
  configuration for synchronous and isolate-backed callers and validate single,
  batch, filtered, and collection search behavior.
- [ ] Report seed availability, fallback rate, search latency, distance
  evaluations, and rebuild failure counts through existing diagnostics. Avoid
  reporting query text or embeddings. Document hardware and workloads in any
  published performance claims.
- [ ] Release behind an explicit option. Document eligible workloads, tuning,
  storage and history handling, compatibility, and how to disable the feature.
  Verify that disabling it immediately routes queries through stock HNSW without
  migrating any database data.
- [ ] Publish the feature only after repeatable benchmark results, native and
  Dart tests, and recovery tests pass on the supported paths. Keep it opt-in
  until production workloads demonstrate stable recall and resource use.

## Engine backlog

The ABI 5 audit highlighted the following design work. Reassess each item
against current workloads before scheduling it.

- [ ] Measure lock contention during commits and checkpoints. If it limits a
  target workload, design finer-grained locking with explicit lock ordering and
  tests for snapshot consistency, deadlocks, and recovery.
- [ ] Design encrypted storage before integrating the existing encryption
  helpers. Define coverage for database files, WAL, journals, vectors,
  snapshots, and backups, including key management and recovery behavior.
- [ ] Decide whether to integrate RBAC and audit logging at the native boundary
  or keep them as standalone Rust modules. Specify the enforcement points and
  compatibility requirements before changing behavior.
- [ ] Benchmark the standalone LSM against the B+Tree on write-heavy workloads.
  Use the results to decide whether storage-engine integration is warranted.
- [ ] Measure metadata-filtered pagination and investigate an index-ordered
  walk where materializing the matching IDs dominates page latency.
- [ ] Make collection limits and approximate-search budgets discoverable to
  Dart callers. Document how the graph beam cap, candidate budget, and exact
  fallback interact.
- [ ] Revisit vector quantization when device profiling identifies memory
  capacity or bandwidth as a bottleneck. Compare index size, recall, and the
  cost of keeping full-precision vectors for exact rescoring.
