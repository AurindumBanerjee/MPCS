# Query efficiency of the support tool's memory

From `CogSci_Assistance/esconv_bench/query_efficiency.py` and `esconv_efficiency.json`. Single thread, NumPy and plain Python, one laptop, so timings are indicative. Memories are the 12374 ESConv train examples; queries are held-out test turns; K = 25 retrieved memories, kNN graph degree 10.

The memory tree is our implementation inspired by Dwivedi & Banerjee (HPEC 2024; ContraMST, FGCS 2025). It is not their code and has no tree contraction, GPU or parallelism, so nothing here says how their method performs.

## A. Keeping the memory tree up to date

Start: 8000 memories, 54936 graph edges, built once in 5.92 s. Each row averages 4 insertion batches (the new memories' kNN edges are generated separately, identically for both methods) or 2 deletion batches (forgetting the 400 oldest memories). 'Same tree weight' checks that the incremental tree has exactly the total weight and edge count of a fresh recompute.

| Operation | Batch | Incremental (ms) | Full recompute (ms) | Speed-up (tree update only) | Edge generation (ms, both) | Speed-up including edge generation | Same tree weight |
|---|---|---|---|---|---|---|---|
| insert | 50 | 12.5 | 67.3 | 5.4x | 49.6 | 1.9x | True |
| insert | 200 | 15.1 | 63.8 | 4.2x | 177.6 | 1.3x | True |
| insert | 500 | 22.1 | 76.4 | 3.5x | 474.9 | 1.1x | True |
| delete (forget oldest) | 400 | 19.7 | 59.1 | 3.0x | n/a | 3.0x | True |

## B. Retrieving similar memories at full size

Tree build for 12374 memories: 14.18 s (one-off). 1000 queries.

| Method | Median (ms) | p95 (ms) | Recall of flat top-K | Abs. error, borrowed valence | Abs. error, borrowed arousal | Vote top-1 (%) |
|---|---|---|---|---|---|---|
| Flat scan (exact) | 2.302 | 3.834 | 1.000 | 0.0000 | 0.0000 | 25.8 |
| KG-indexed scan | 0.387 | 2.148 | 0.948 | 0.0035 | 0.0031 | 24.8 |
| Tree borrowing | 0.133 | 0.178 | 0.177 | 0.0400 | 0.0204 | 20.7 |

The vote is a similarity-weighted strategy vote over the retrieved memories only (no KG), scored against the human strategy. Errors compare the mean valence and arousal of the retrieved memories with those of the exact top-K.

## C. Scaling with the number of memories

| Memories | Flat (ms) | KG-indexed (ms) | Tree (ms) | Tree build (s) | Engine, all turns (ms) | Engine, fast path (ms) | Engine, slow path (ms) | Fast-path share | Engine top-1 (%) |
|---|---|---|---|---|---|---|---|---|---|
| 1000 | 0.203 | 0.093 | 0.104 | 0.13 | 0.61 | 0.38 | 0.81 | 39% | 23.0 |
| 2000 | 0.343 | 0.145 | 0.131 | 0.31 | 0.60 | 0.34 | 0.71 | 49% | 23.8 |
| 4000 | 0.603 | 0.183 | 0.162 | 1.70 | 0.89 | 0.36 | 1.05 | 30% | 27.2 |
| 8000 | 1.431 | 0.256 | 0.117 | 5.69 | 1.75 | 0.41 | 2.23 | 28% | 28.0 |
| 12374 | 2.334 | 0.469 | 0.135 | 14.10 | 2.22 | 0.40 | 2.83 | 27% | 28.2 |

Medians over 500 test queries per size. 'Engine' is the full support engine (KG seeds, spreading activation, routing, and the memory scan only on the slow path); its KG is rebuilt from the same subset of memories. Flat, KG-indexed and tree timings exclude building the query vector, which is identical for all three.

## Caveats

- Timings are from one laptop, single thread, Python loops for the tree; absolute numbers will differ elsewhere and say nothing about GPU or parallel implementations.
- Memory sizes stop at the ESConv train set (12,374). Larger sizes would need more real data, so no extrapolation is claimed.
- The KG-indexed and tree methods are approximations of the flat scan; recall and borrowed-affect error say how much they lose.
