"""Can high-variance neural population modes hide a stimulus direction?"""

from dataclasses import dataclass
import json

import numpy as np

UNITS = 32
CLASSES = 8
NOISE = 0.25
GAINS = (0, 1, 2, 2.5, 3, 3.25, 3.5, 3.75, 4, 4.5, 5)
REPEATS = 40
RANKS = (1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 16, 24, 32)


@dataclass(frozen=True)
class Trials:
    base: np.ndarray
    nuisance: np.ndarray
    labels: np.ndarray

    def responses(self, gain):
        return self.base + gain * self.nuisance


def simulate(seed):
    """Create independent train and test draws with the same six loading vectors."""
    rng = np.random.default_rng(seed)
    basis, _ = np.linalg.qr(rng.normal(size=(UNITS, 6)))
    angle = np.arange(CLASSES) * (2 * np.pi / CLASSES)
    directions = np.column_stack((np.cos(angle), np.sin(angle)))

    def draw(per_class):
        y = rng.permutation(np.repeat(np.arange(CLASSES), per_class))
        noise = rng.normal(scale=NOISE, size=(len(y), UNITS))
        base = directions[y] @ basis[:, :2].T + noise
        nuisance = rng.normal(size=(len(y), 4)) @ basis[:, 2:].T
        return Trials(base, nuisance, y)

    train, test = draw(80), draw(50)
    return train, test, basis[:, :2]


@dataclass(frozen=True)
class PCA:
    centre: np.ndarray
    axes: np.ndarray
    cumulative: np.ndarray

    @classmethod
    def fit(cls, x):
        centre = x.mean(axis=0)
        centred = x - centre
        values, vectors = np.linalg.eigh(centred.T @ centred)
        energy = np.maximum(values[::-1], 0).cumsum()
        if energy[-1] <= 0:
            raise ValueError("PCA needs non-constant training data")
        return cls(centre, vectors[:, ::-1], energy / energy[-1])

    def rank_for(self, fraction):
        if not 0 < fraction <= 1:
            raise ValueError("Expected a fraction in (0, 1]")
        return int(np.searchsorted(self.cumulative, fraction)) + 1

    def project(self, x, rank):
        if not 1 <= rank <= self.axes.shape[1]:
            raise ValueError("Invalid component count")
        return (x - self.centre) @ self.axes[:, :rank]


def predict(train, labels, test):
    """Linear discriminant analysis with equal priors and one pooled covariance."""
    classes, index = np.unique(labels, return_inverse=True)
    means = np.stack([train[labels == label].mean(axis=0) for label in classes])
    residual = train - means[index]
    covariance = residual.T @ residual / (len(train) - len(classes))
    weights = np.linalg.solve(covariance, means.T)
    scores = test @ weights - 0.5 * (means * weights.T).sum(axis=1)
    return classes[scores.argmax(axis=1)]


def run_seed(seed):
    train, test, signal = simulate(seed)
    shuffled = np.random.default_rng(10_000 + seed).permutation(train.labels)
    sweep, ranks = [], []
    for gain in GAINS:
        x, z = train.responses(gain), test.responses(gain)
        pca = PCA.fit(x)
        k = pca.rank_for(0.95)
        a, b = pca.project(x, UNITS), pca.project(z, UNITS)

        def accuracy(rank, labels=train.labels):
            predicted = predict(a[:, :rank], labels, b[:, :rank])
            return float(np.mean(predicted == test.labels))

        sweep.append({
            "rank": k,
            "variance": pca.cumulative[k - 1],
            "pca95": accuracy(k),
            "six": accuracy(6),
            "full": accuracy(UNITS),
        })
        if gain == GAINS[-1]:
            for r in RANKS:
                # Only a diagnostic. The decoder never sees the true signal axes.
                overlap = np.sum((pca.axes[:, :r].T @ signal) ** 2) / 2
                ranks.append({
                    "variance": pca.cumulative[r - 1],
                    "signal": overlap,
                    "accuracy": accuracy(r),
                    "shuffled": accuracy(r, shuffled),
                })
    return sweep, ranks


def summarise(grid, runs, key):
    """Report seed means and between-seed sample standard deviations."""
    summaries = []
    for point, rows in zip(grid, zip(*runs)):
        row = {key: point}
        for field in rows[0]:
            values = np.array([record[field] for record in rows])
            row[field] = {
                "mean": round(float(values.mean()), 8),
                "sd": round(float(values.std(ddof=1)), 8),
            }
        summaries.append(row)
    return summaries


def experiment(repeats=REPEATS):
    if repeats < 2:
        raise ValueError("At least two seeds are needed for sample standard deviations")
    sweep, ranks = zip(*(run_seed(seed) for seed in range(repeats)))
    return {
        "seeds": list(range(repeats)),
        "chance": 1 / CLASSES,
        "gain_sweep": summarise(GAINS, sweep, "gain"),
        "rank_sweep_gain": GAINS[-1],
        "rank_sweep": summarise(RANKS, ranks, "rank"),
    }


if __name__ == "__main__":
    print(json.dumps(experiment(), indent=2, allow_nan=False))
