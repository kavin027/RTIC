# RTIC

Reproduction materials for *Example selection and coefficient fitting in frozen-encoder classification: a matched empirical study*, by Lei Zhang. The fixed version is [kais-submission-v3](https://github.com/kavin027/RTIC/tree/kais-submission-v3). The journal supplement uses the [same numerical archive](reproduction/ESM_1.zip) and [SHA-256](reproduction/ESM_1.sha256).

## Reproduce Table 4 and its paired intervals

Download the tagged repository (GitHub's **Code → Download ZIP** on the tag also works):

    git clone --branch kais-submission-v3 --depth 1 https://github.com/kavin027/RTIC.git RTIC-submission
    cd RTIC-submission

Use Python 3.13 (tested with 3.13.14) and create a fresh environment:

    python -m venv .venv

On Windows PowerShell:

    .\.venv\Scripts\python.exe -m pip install -r reproduction/requirements.txt
    .\.venv\Scripts\python.exe -B reproduce.py --all --output results

On Linux or macOS:

    .venv/bin/python -m pip install -r reproduction/requirements.txt
    .venv/bin/python -B reproduce.py --all --output results

After installing dependencies the analysis runs locally on CPU without network access, training or model downloads. Omit `--all` to run only the main table. Give each run a new or empty results directory.

* `results/table4.tex` is regenerated from the public inputs and compared to the printed table body.
* `results/table4.csv` contains the unrounded accuracy cells, contrasts, net counts and intervals.
* `results/paired_intervals.csv` contains the four adjusted direct comparisons in percentage points. The intervals have nominal simultaneous 95% coverage for the family of four (central 98.75% per comparison). Other contrast intervals in Table 4 are pointwise 95%.

| Registry (19,334 requests each) | Correct A / B / C / D | C − B, pp [adjusted interval] | D − A, pp [adjusted interval] |
|---|---|---|---|
| Full | 12,793 / 12,776 / 13,334 / 13,327 | 2.886 [2.391, 3.366] | 2.762 [2.240, 3.272] |
| Up to ten per class | 10,638 / 10,635 / 10,964 / 10,953 | 1.702 [1.286, 2.144] | 1.629 [1.212, 2.071] |

Table 4 names the four readouts A (Near3-Seq), B (Near3), C (Seq3) and D (RTIC-R1). A and B select by individual proximity. C and D select conditionally on the current mixture. A and C use sequential weights; B and D refit on the selected indices. Point estimates use paired correctness data or permitted aggregate counts. For the primary intervals, the code resamples the nonmunicipal inputs and combines them with saved municipal cluster-bootstrap draws using the original catalog weights. Both budgets reuse the same requests. Regenerating city draws from linked records requires access beyond this public archive.

## Audit individual tables

Inside `reproduction/ESM_1.zip`, `ANALYSIS-GUIDE.md` and `table_map.csv` map displays to inputs, code and verification levels. Running `python -B verify_release.py` in the extracted archive runs the same full numerical audit. `clean-pdf.sha256` identifies the corresponding manuscript PDF. The analysis reuses the clean6 predictions and resampling results. Historical external comparisons are distributed as 100 numerical rows in `base-inputs.zip` under `historical/external-readouts.csv`.

## Earlier classifier implementation

The original classifier below operates on user-supplied vectors. The matched four-head experiment uses the reproduction commands above.

## New analyses in v3

The same --all command checks the 48 new entries of Table 5, replays the matched-pool contrasts of Table 18, and verifies the third-choice comparison in Table 19. It also runs small numerical fixtures and verifies archived geometry, historical release and service aggregates. The primary comparisons on six natural intent catalogs of Residual against Nearest and Spread are retrospective. They did not clear the adjusted criterion. Use the exact release archive and consult each module's README for its verification level.

To use the new readouts on your own authorized embeddings, extract reproduction/ESM_1.zip and run the following inside the extracted directory.

    python -B third-choice/check_selector.py
    python -B third-choice/check_selector.py samples.npz

Input x and q are normalized matrices. The integer array cuts starts at zero and records the cumulative number of registrations after each class. Output lists predicted class positions for the three fixed-pair controls and five additional readouts. Optional Numba acceleration uses the environment in experiment/environment.lock. The script and example tests are included in the archive and in the third_choice directory of this repository. No ticket-level data are needed for the public checks.

## Earlier G1 and exhaustive readouts

Install the numerical dependencies with `python -m pip install -r experiment/environment.lock`. Store the registration embeddings as `x` (N × d), their intent IDs as `labels` (N strings or integers), and query embeddings as `q` (M × d) in one NumPy NPZ file. Encode both sets with the same encoder. The entry point normalizes nonzero vectors in double precision, preserves input order within an intent, and uses first appearance to define catalog order in a tie.

```sh
python classify.py bank.npz g1.npy
python classify.py bank.npz exact.npy --method exact
```

The NPY files contain one predicted label per query in input order. Exact search enumerates all triples in each class. For G2 or G3, use `--budget 2` or `--budget 3`. Each additional projection uses another third vertex for the same selected segment.

The original geometry, encoding, timing and Cambridge scripts are in [experiment](experiment/). The [historical README](https://github.com/kavin027/RTIC/tree/60e4f31) documents the earlier protocol.

## Matched candidate pools (Table 18)

The same --all command verifies all 13 rows, the catalog-level win counts, and paired intervals for the two search comparisons. The companion includes aggregate joint-correctness counts, saved bootstrap contrasts, accuracy, macro recall and cached-vector timings. No topic titles or individual city records are included.
