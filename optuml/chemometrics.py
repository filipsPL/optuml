"""Dense and sparse dot-product Tanimoto kernels and PLS discriminant analysis."""

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin
from sklearn.cross_decomposition import PLSRegression
from sklearn.kernel_ridge import KernelRidge
from sklearn.svm import SVC, SVR
from sklearn.utils.extmath import row_norms, safe_sparse_dot
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.validation import check_array, check_is_fitted, check_X_y


def tanimoto_kernel(X, Y):
    """Pairwise dot-product Tanimoto. Two empty fingerprints have similarity one."""
    X = check_array(X, dtype=float, accept_sparse="csr")
    Y = check_array(Y, dtype=float, accept_sparse="csr")
    dot = safe_sparse_dot(X, Y.T, dense_output=True)
    denominator = row_norms(X, squared=True)[:, None] + row_norms(Y, squared=True) - dot
    return np.divide(dot, denominator, out=np.ones_like(dot), where=denominator != 0)


class TanimotoSVC(SVC):
    """SVC with a fixed dot-product Tanimoto kernel."""

    def __init__(self, C=1.0, probability=False, random_state=None):
        super().__init__(kernel=tanimoto_kernel, C=C, probability=probability,
                         random_state=random_state)


class TanimotoSVR(SVR):
    """SVR with a fixed dot-product Tanimoto kernel."""

    def __init__(self, C=1.0, epsilon=0.1):
        super().__init__(kernel=tanimoto_kernel, C=C, epsilon=epsilon)


class TanimotoKernelRidge(RegressorMixin, BaseEstimator):
    """Compute each fold's Gram matrix using only its training fingerprints."""

    def __init__(self, alpha=1.0):
        self.alpha = alpha

    def fit(self, X, y):
        X, y = check_X_y(X, y, dtype=float, accept_sparse="csr")
        self.X_fit_ = X.copy()
        self.n_features_in_ = X.shape[1]
        self.model_ = KernelRidge(alpha=self.alpha, kernel="precomputed").fit(
            tanimoto_kernel(X, X), y)
        return self

    def predict(self, X):
        check_is_fitted(self, "model_")
        return self.model_.predict(tanimoto_kernel(X, self.X_fit_))


class PLSDA(ClassifierMixin, BaseEstimator):
    """PLS regression on class indicators with maximum-score classification."""

    def __init__(self, n_components=2):
        self.n_components = n_components

    def fit(self, X, y):
        X, y = check_X_y(X, y)
        check_classification_targets(y)
        self.classes_, labels = np.unique(y, return_inverse=True)
        if len(self.classes_) < 2:
            raise ValueError("PLSDA requires at least two classes")
        self.n_features_in_ = X.shape[1]
        targets = np.eye(len(self.classes_))[labels]
        self.model_ = PLSRegression(n_components=self.n_components, max_iter=1000).fit(X, targets)
        return self

    def decision_function(self, X):
        check_is_fitted(self, "model_")
        scores = self.model_.predict(X)
        return scores[:, 1] - scores[:, 0] if len(self.classes_) == 2 else scores

    def predict(self, X):
        scores = self.decision_function(X)
        return self.classes_[(scores > 0).astype(int) if scores.ndim == 1 else scores.argmax(axis=1)]
