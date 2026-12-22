"""Decision tree, bagging and AdaBoost written from scratch with NumPy.

Purpose: show the mechanics that scikit-learn hides, and check they behave the same
on this data. The website serves scikit-learn models, not these.

Run:  python scratch.py
"""
import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from features import load, SEED


def gini(pos, total):
    """Impurity 2p(1-p): 0 when a node is pure, 0.5 when it is half and half."""
    p = pos / np.maximum(total, 1e-12)
    return 2 * p * (1 - p)


class Tree:
    """CART for binary classification. Sample weights make it usable inside AdaBoost."""

    def __init__(self, max_depth=5, min_leaf=10):
        self.max_depth, self.min_leaf = max_depth, min_leaf

    def fit(self, X, y, w=None):
        X, y = np.asarray(X, float), np.asarray(y, float)
        w = np.full(len(y), 1 / len(y)) if w is None else w
        self.root = self._grow(X, y, w, 0)
        return self

    def _best_split(self, X, y, w):
        total, pos = w.sum(), (w * y).sum()
        best_gain, best = 1e-12, None
        for j in range(X.shape[1]):
            order = np.argsort(X[:, j], kind="stable")
            x = X[order, j]
            left_w = np.cumsum(w[order])[:-1]
            left_pos = np.cumsum((w * y)[order])[:-1]
            # A threshold is only possible between two different values.
            n_left = np.arange(1, len(x))
            ok = (x[:-1] < x[1:]) & (n_left >= self.min_leaf) & (len(x) - n_left >= self.min_leaf)
            if not ok.any():
                continue
            child = (left_w * gini(left_pos, left_w)
                     + (total - left_w) * gini(pos - left_pos, total - left_w)) / total
            gain = np.where(ok, gini(pos, total) - child, -np.inf)
            i = int(np.argmax(gain))
            if gain[i] > best_gain:
                best_gain, best = gain[i], (j, (x[i] + x[i + 1]) / 2)
        return best

    def _grow(self, X, y, w, depth):
        prob = (w * y).sum() / w.sum()
        if depth >= self.max_depth or prob in (0.0, 1.0):
            return prob
        split = self._best_split(X, y, w)
        if split is None:
            return prob
        j, t = split
        m = X[:, j] <= t
        return (j, t, self._grow(X[m], y[m], w[m], depth + 1),
                self._grow(X[~m], y[~m], w[~m], depth + 1))

    def predict_proba(self, X):
        X = np.asarray(X, float)
        out = np.empty(len(X))
        for i, row in enumerate(X):
            node = self.root
            while isinstance(node, tuple):
                node = node[2] if row[node[0]] <= node[1] else node[3]
            out[i] = node
        return out


class Bagging:
    """Many deep trees, each on a bootstrap sample; average the answers (cuts variance)."""

    def __init__(self, n=50, max_depth=10, min_leaf=5):
        self.n, self.max_depth, self.min_leaf = n, max_depth, min_leaf

    def fit(self, X, y):
        X, y = np.asarray(X, float), np.asarray(y, float)
        rng = np.random.default_rng(SEED)
        self.trees = []
        for _ in range(self.n):
            idx = rng.integers(0, len(y), len(y))  # sample WITH replacement
            self.trees.append(Tree(self.max_depth, self.min_leaf).fit(X[idx], y[idx]))
        return self

    def predict_proba(self, X):
        return np.mean([t.predict_proba(X) for t in self.trees], axis=0)


class AdaBoost:
    """Shallow trees in sequence; each one pays more attention to earlier mistakes (cuts bias)."""

    def __init__(self, n=50, max_depth=1):
        self.n, self.max_depth = n, max_depth

    def fit(self, X, y):
        X, y = np.asarray(X, float), np.asarray(y, float)
        w = np.full(len(y), 1 / len(y))
        self.trees, self.alphas = [], []
        for _ in range(self.n):
            tree = Tree(self.max_depth, min_leaf=1).fit(X, y, w)
            pred = (tree.predict_proba(X) >= 0.5).astype(float)
            err = w[pred != y].sum()
            if err >= 0.5:  # no better than chance: stop
                break
            err = max(err, 1e-10)
            alpha = np.log((1 - err) / err)  # this tree's vote strength
            w = w * np.exp(alpha * (pred != y))  # up-weight the mistakes
            w /= w.sum()
            self.trees.append(tree)
            self.alphas.append(alpha)
        return self

    def predict_proba(self, X):
        vote = sum(a * np.where(t.predict_proba(X) >= 0.5, 1, -1)
                   for t, a in zip(self.trees, self.alphas)) / sum(self.alphas)
        return (vote + 1) / 2  # a score in [0, 1], not a calibrated probability


if __name__ == "__main__":
    X, y, _ = load()
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
    mine = Tree(max_depth=5, min_leaf=10).fit(Xtr, ytr)
    skl = DecisionTreeClassifier(max_depth=5, min_samples_leaf=10, random_state=SEED).fit(Xtr, ytr)
    for name, p in [("tree (from scratch)", mine.predict_proba(Xte)),
                    ("tree (scikit-learn)", skl.predict_proba(Xte)[:, 1]),
                    ("bagging (from scratch)", Bagging().fit(Xtr, ytr).predict_proba(Xte)),
                    ("adaboost (from scratch)", AdaBoost().fit(Xtr, ytr).predict_proba(Xte))]:
        print(f"{name:26s} test ROC-AUC {roc_auc_score(yte, p):.4f}")
