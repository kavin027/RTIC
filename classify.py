"""Run RTIC on registered and query vectors from any frozen sentence encoder."""
import argparse
from pathlib import Path

import numpy as np
from numba.typed import List

from experiment.geometry_kernels import coeff, exhaustive, greedy


def unit_rows(array):
    vectors = np.asarray(array, dtype=np.float64)
    if vectors.ndim != 2 or not np.isfinite(vectors).all():
        raise ValueError("Expected a finite two-dimensional vector matrix.")
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    if np.any(norms == 0):
        raise ValueError("Cannot normalize a zero vector.")
    return vectors / norms


def predict(registrations, labels, queries, method="greedy", budget=1):
    x, q = unit_rows(registrations), unit_rows(queries)
    labels = np.asarray(labels)
    if labels.shape != (len(x),) or not len(x) or x.shape[1] != q.shape[1]:
        raise ValueError("Check the label count and the two embedding dimensions.")
    if method not in {"greedy", "exact"} or budget < 1:
        raise ValueError("Use greedy or exact search and a positive budget.")
    classes = np.asarray(list(dict.fromkeys(labels.tolist())))
    groups = [x[labels == label] for label in classes]
    if method == "exact":
        distances = []
        for group in groups:
            gram = group @ group.T
            distances.append(exhaustive(gram, q @ group.T, *coeff(gram)))
        return classes[np.argmin(distances, axis=0)]

    offsets = np.r_[0, np.cumsum([len(group) for group in groups])].astype(np.int64)
    edges = List()
    for group in groups:
        squared = np.maximum(0., 2. - 2. * (group @ group.T))
        np.fill_diagonal(squared, 0.)
        edges.append(squared)
    bank = np.vstack(groups)
    decisions = [np.argmin(greedy(2. - 2. * (bank @ query), offsets, edges, budget))
                 for query in q]
    return classes[np.asarray(decisions, dtype=int)]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bank", type=Path, help="NPZ with x, labels and q")
    parser.add_argument("output", type=Path, help="Destination NPY label file")
    parser.add_argument("--method", choices=["greedy", "exact"], default="greedy")
    parser.add_argument("--budget", type=int, default=1, help="Face budget for greedy search")
    args = parser.parse_args()
    with np.load(args.bank, allow_pickle=False) as data:
        predictions = predict(data["x"], data["labels"], data["q"], args.method, args.budget)
    np.save(args.output, predictions, allow_pickle=False)
