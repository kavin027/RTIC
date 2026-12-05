# RTIC

Code accompanying *Selecting and combining examples for frozen-encoder intent classification and service categorization*, by Lei Zhang. RTIC represents an intent by the union of triangles spanned by its registered examples. RTIC-G1 selects up to three examples per intent for each query. RTIC-Exact searches the entire union.

## Classify your own vectors

Install the numerical dependencies with `python -m pip install -r experiment/environment.lock`. Store the registration embeddings as `x` (N × d), their intent IDs as `labels` (N strings or integers), and query embeddings as `q` (M × d) in one NumPy NPZ file. Encode both sets with the same encoder. The entry point normalizes nonzero vectors in double precision, preserves input order within an intent, and uses first appearance to define catalog order in a tie.

```sh
python classify.py bank.npz g1.npy
python classify.py bank.npz exact.npy --method exact
```

The NPY files contain one predicted label per query in input order. Exact search enumerates all triples in each class. For G2 or G3, use `--budget 2` or `--budget 3`. Each additional projection uses another third vertex for the same selected segment.

## Experiment code

- `experiment/geometry_kernels.py` contains the segment and triangle projections, budgeted search and exhaustive search.
- `experiment/encode.py` encodes the ordered Cambridge texts using a local BGE or MPNet model. Encoding additionally requires PyTorch and Transformers.
- `experiment/readout.py`, `exact_geometry.py`, `timing.py` and `statistics_audit.py` implement the Cambridge readouts, exact check, latency measurement and paired summaries. These scripts use the ordered inputs and auxiliary ledgers described with the paper. The aggregate verification path only requires NumPy. Put `verify_aggregate.py` beside `weekly-counts.csv` and `reference.csv` from Online Resource 1 and run `python -B verify_aggregate.py`.
- The code release contains no municipal ticket texts, identifiers, per-ticket predictions, embeddings or model weights. External generative baseline configurations are reported in the manuscript appendix.

## Comparison settings

The seven-catalog comparison uses the full registry and a cap of ten examples per intent, with identical registries and queries for methods within each budget. English and Chinese use frozen BGE-base-en-v1.5 and BGE-base-zh-v1.5, respectively. Cambridge BGE uses the first token, a 512-token limit and no query prefix. Cambridge MPNet uses masked mean pooling and a 384-token limit. The Cambridge scoring scripts use previously normalized FP64 vectors directly.

RTIC-G1 admits all registrations, caps support at three and projects onto at most one final face per intent. The segment projection retains its first endpoint at squared lengths at most 1e-15. A triangle with Gram determinant at most 1e-14 falls back to its edges. Matched edge and filled-face ablations share the selected vertices.

For the retrieval comparator, weighted k-NN sums exp((cosine − maximum cosine)/T) by class. The selection grid crossed k in {3,5,11,21} with T in {0.03,0.10}. The multi-prototype alternative used 1, 2, 4, 8 or 16 spherical centers per class, farthest-first initialization and at most 12 Lloyd updates. Equal-weight mean BANKING77/HWU64 accuracy selected the configuration, breaking ties by mean macro recall. The selected weighted 11-NN uses T=0.03.

Seven-catalog paired accuracy intervals use 10,000 draws stratified by reference intent with fixed test counts. Dialogue and municipal comparisons resample whole conversations and calendar weeks, respectively. For seven-catalog latency, sample 128 evenly spaced requests and warm each method. Take the median of three passes per request before computing P95. The geometric ablation rotates the search methods on one CPU thread using cached embeddings. The end-to-end benchmark starts from raw text, batch size one, and includes the GPU generator when applicable. The interleaved BANKING77/HWU64 comparison measures G1, 4-NN and SCA in the same session. Other cells use separate sessions and can reflect concurrent load.
