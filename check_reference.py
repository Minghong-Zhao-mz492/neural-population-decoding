"""Optional cross-check using scikit-learn's full SVD, LDA and raw features."""

import numpy as np
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

import decoding as d


def check_seed(seed):
    train, test, signal = d.simulate(seed)
    sweep, ranks = d.run_seed(seed)
    shuffled = np.random.default_rng(10_000 + seed).permutation(train.labels)
    checks = 0
    for gain, summary in zip(d.GAINS, sweep):
        x, z = train.responses(gain), test.responses(gain)
        pca = PCA(svd_solver="full").fit(x)
        a, b = pca.transform(x), pca.transform(z)
        energy = pca.explained_variance_ratio_.cumsum()
        k = np.searchsorted(energy, .95) + 1
        np.testing.assert_equal(k, summary["rank"])
        np.testing.assert_allclose(energy[k - 1], summary["variance"], rtol=0, atol=1e-12)

        def score(n, labels=train.labels):
            # Use the original responses as an independent full-rank baseline.
            inputs, held_out = (x, z) if n == d.UNITS else (a[:, :n], b[:, :n])
            model = LinearDiscriminantAnalysis(solver="svd").fit(inputs, labels)
            return model.score(held_out, test.labels)

        for n, key in [(k, "pca95"), (6, "six"), (d.UNITS, "full")]:
            np.testing.assert_equal(score(n), summary[key])
            checks += 1

        if gain == d.GAINS[-1]:
            for n, row in zip(d.RANKS, ranks):
                np.testing.assert_equal(score(n), row["accuracy"])
                np.testing.assert_equal(score(n, shuffled), row["shuffled"])
                checks += 2
                axes = pca.components_[:n]
                projected = axes.T @ axes @ signal
                overlap = np.linalg.norm(projected) ** 2 / 2
                np.testing.assert_allclose(overlap, row["signal"], rtol=0, atol=1e-12)
    return checks


if __name__ == "__main__":
    total = sum(check_seed(seed) for seed in range(d.REPEATS))
    print(f"Matched {total} held-out accuracies over {d.REPEATS} seeds.")
