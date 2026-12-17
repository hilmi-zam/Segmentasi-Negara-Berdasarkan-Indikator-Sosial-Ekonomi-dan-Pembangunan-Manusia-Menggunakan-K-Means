"""Implementasi native Python + NumPy untuk preprocessing, K-Means, PCA, dan metrik evaluasi.

Modul ini menggantikan scikit-learn sepenuhnya sehingga seluruh metode berjalan
secara native menggunakan NumPy.
"""

from __future__ import annotations

import numpy as np


class NativeStandardScaler:
    """Standardisasi Z-score native: (x - mean) / std (ddof=0)."""

    def __init__(self) -> None:
        self.mean_: np.ndarray | None = None
        self.scale_: np.ndarray | None = None

    def fit(self, X: np.ndarray) -> NativeStandardScaler:
        arr = np.asarray(X, dtype=float)
        self.mean_ = np.mean(arr, axis=0)
        std = np.std(arr, axis=0, ddof=0)
        self.scale_ = np.where(std == 0.0, 1.0, std)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if self.mean_ is None or self.scale_ is None:
            raise RuntimeError("Scaler belum di-fit.")
        arr = np.asarray(X, dtype=float)
        return (arr - self.mean_) / self.scale_

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)


class NativeKMeans:
    """Implementasi native K-Means dengan inisialisasi K-Means++ dan algoritma Lloyd."""

    def __init__(
        self,
        n_clusters: int = 4,
        max_iter: int = 300,
        tol: float = 1e-4,
        n_init: int = 20,
        random_state: int = 42,
    ) -> None:
        self.n_clusters = int(n_clusters)
        self.max_iter = int(max_iter)
        self.tol = float(tol)
        self.n_init = int(n_init)
        self.random_state = int(random_state)
        self.cluster_centers_: np.ndarray | None = None
        self.labels_: np.ndarray | None = None
        self.inertia_: float = float("inf")

    def _init_kmeans_pp(self, X: np.ndarray, rng: np.random.RandomState) -> np.ndarray:
        n_samples = X.shape[0]
        centers = np.empty((self.n_clusters, X.shape[1]), dtype=float)
        first_idx = int(rng.randint(0, n_samples))
        centers[0] = X[first_idx]
        closest_dist_sq = np.sum((X - centers[0]) ** 2, axis=1)

        for c in range(1, self.n_clusters):
            total = float(closest_dist_sq.sum())
            if total <= 0.0:
                idx = int(rng.randint(0, n_samples))
            else:
                probs = closest_dist_sq / total
                idx = int(rng.choice(n_samples, p=probs))
            centers[c] = X[idx]
            dist_sq = np.sum((X - centers[c]) ** 2, axis=1)
            closest_dist_sq = np.minimum(closest_dist_sq, dist_sq)
        return centers

    def _run_single(self, X: np.ndarray, rng: np.random.RandomState) -> tuple[np.ndarray, np.ndarray, float]:
        centers = self._init_kmeans_pp(X, rng)
        labels = np.zeros(X.shape[0], dtype=int)

        for _ in range(self.max_iter):
            dists_sq = np.sum((X[:, None, :] - centers[None, :, :]) ** 2, axis=2)
            new_labels = np.argmin(dists_sq, axis=1)

            new_centers = np.empty_like(centers)
            for k in range(self.n_clusters):
                mask = new_labels == k
                if np.any(mask):
                    new_centers[k] = X[mask].mean(axis=0)
                else:
                    # Tangani cluster kosong dengan memilih titik terjauh dari centroidnya.
                    min_dists = np.min(dists_sq, axis=1)
                    new_centers[k] = X[int(np.argmax(min_dists))]

            shift = float(np.linalg.norm(new_centers - centers))
            centers = new_centers
            labels = new_labels
            if shift <= self.tol:
                break

        final_dists_sq = np.sum((X - centers[labels]) ** 2, axis=1)
        inertia = float(np.sum(final_dists_sq))
        return centers, labels, inertia

    def fit(self, X: np.ndarray) -> NativeKMeans:
        arr = np.asarray(X, dtype=float)
        rng = np.random.RandomState(self.random_state)
        best_inertia = float("inf")
        best_centers = None
        best_labels = None

        for _ in range(self.n_init):
            centers, labels, inertia = self._run_single(arr, rng)
            if inertia < best_inertia:
                best_inertia = inertia
                best_centers = centers
                best_labels = labels

        self.cluster_centers_ = best_centers
        self.labels_ = best_labels
        self.inertia_ = best_inertia
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.cluster_centers_ is None:
            raise RuntimeError("Model K-Means belum di-fit.")
        arr = np.asarray(X, dtype=float)
        dists_sq = np.sum((arr[:, None, :] - self.cluster_centers_[None, :, :]) ** 2, axis=2)
        return np.argmin(dists_sq, axis=1)

    def fit_predict(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).labels_

    def transform(self, X: np.ndarray) -> np.ndarray:
        if self.cluster_centers_ is None:
            raise RuntimeError("Model K-Means belum di-fit.")
        arr = np.asarray(X, dtype=float)
        return np.sqrt(np.sum((arr[:, None, :] - self.cluster_centers_[None, :, :]) ** 2, axis=2))


class NativePCA:
    """Implementasi native Principal Component Analysis (PCA) berbasis SVD."""

    def __init__(self, n_components: int = 2, random_state: int = 42) -> None:
        self.n_components = int(n_components)
        self.random_state = int(random_state)
        self.mean_: np.ndarray | None = None
        self.components_: np.ndarray | None = None
        self.explained_variance_ratio_: np.ndarray | None = None

    def fit(self, X: np.ndarray) -> NativePCA:
        arr = np.asarray(X, dtype=float)
        self.mean_ = np.mean(arr, axis=0)
        centered = arr - self.mean_
        _, s, vt = np.linalg.svd(centered, full_matrices=False)
        # Samakan orientasi tanda deterministik (elemen absolut terbesar positif).
        for i in range(self.n_components):
            max_idx = int(np.argmax(np.abs(vt[i])))
            if vt[i, max_idx] < 0:
                vt[i] *= -1.0
        self.components_ = vt[: self.n_components]
        explained_var = (s**2) / max(len(arr) - 1, 1)
        total_var = float(np.sum(explained_var))
        self.explained_variance_ratio_ = (
            explained_var[: self.n_components] / total_var if total_var > 0 else np.zeros(self.n_components)
        )
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if self.mean_ is None or self.components_ is None:
            raise RuntimeError("PCA belum di-fit.")
        arr = np.asarray(X, dtype=float)
        return (arr - self.mean_) @ self.components_.T

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)


def native_silhouette_samples(X: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Hitung Silhouette Score per sampel secara native."""
    arr = np.asarray(X, dtype=float)
    lbl = np.asarray(labels)
    n = len(arr)
    unique_labels = np.unique(lbl)
    if len(unique_labels) < 2 or len(unique_labels) >= n:
        return np.zeros(n, dtype=float)

    dist_matrix = np.sqrt(np.sum((arr[:, None, :] - arr[None, :, :]) ** 2, axis=2))
    scores = np.zeros(n, dtype=float)

    for i in range(n):
        own_label = lbl[i]
        own_mask = lbl == own_label
        own_count = int(np.sum(own_mask))
        if own_count <= 1:
            scores[i] = 0.0
            continue
        a_i = float(np.sum(dist_matrix[i, own_mask]) / (own_count - 1))

        b_i = float("inf")
        for other_label in unique_labels:
            if other_label == own_label:
                continue
            other_mask = lbl == other_label
            mean_other = float(np.mean(dist_matrix[i, other_mask]))
            if mean_other < b_i:
                b_i = mean_other

        denom = max(a_i, b_i)
        scores[i] = (b_i - a_i) / denom if denom > 0.0 else 0.0
    return scores


def native_silhouette_score(X: np.ndarray, labels: np.ndarray) -> float:
    return float(np.mean(native_silhouette_samples(X, labels)))


def native_davies_bouldin_score(X: np.ndarray, labels: np.ndarray) -> float:
    """Hitung Davies-Bouldin Index (DBI) secara native."""
    arr = np.asarray(X, dtype=float)
    lbl = np.asarray(labels)
    unique_labels = np.unique(lbl)
    k = len(unique_labels)
    centroids = np.array([arr[lbl == c].mean(axis=0) for c in unique_labels])
    dispersions = np.array(
        [float(np.mean(np.linalg.norm(arr[lbl == c] - centroids[idx], axis=1))) for idx, c in enumerate(unique_labels)]
    )

    ratios = []
    for i in range(k):
        max_r = 0.0
        for j in range(k):
            if i == j:
                continue
            dist_ij = float(np.linalg.norm(centroids[i] - centroids[j]))
            r_ij = (dispersions[i] + dispersions[j]) / dist_ij if dist_ij > 0.0 else 0.0
            if r_ij > max_r:
                max_r = r_ij
        ratios.append(max_r)
    return float(np.mean(ratios))


def native_calinski_harabasz_score(X: np.ndarray, labels: np.ndarray) -> float:
    """Hitung Calinski-Harabasz Index secara native."""
    arr = np.asarray(X, dtype=float)
    lbl = np.asarray(labels)
    unique_labels = np.unique(lbl)
    n_samples = len(arr)
    n_clusters = len(unique_labels)
    overall_mean = np.mean(arr, axis=0)

    extra_disp = 0.0
    intra_disp = 0.0
    for c in unique_labels:
        cluster_pts = arr[lbl == c]
        centroid = np.mean(cluster_pts, axis=0)
        extra_disp += len(cluster_pts) * float(np.sum((centroid - overall_mean) ** 2))
        intra_disp += float(np.sum((cluster_pts - centroid) ** 2))

    if intra_disp == 0.0:
        return 1.0
    return float((extra_disp / (n_clusters - 1)) / (intra_disp / (n_samples - n_clusters)))


def _comb2(n: np.ndarray | int) -> np.ndarray | int:
    return n * (n - 1) / 2.0


def native_adjusted_rand_score(labels_true, labels_pred) -> float:
    """Hitung Adjusted Rand Index (ARI) secara native dari tabel kontingensi."""
    u = np.asarray(labels_true)
    v = np.asarray(labels_pred)
    _, u_idx = np.unique(u, return_inverse=True)
    _, v_idx = np.unique(v, return_inverse=True)
    n = len(u)

    contingency = np.zeros((u_idx.max() + 1, v_idx.max() + 1), dtype=float)
    np.add.at(contingency, (u_idx, v_idx), 1.0)

    sum_comb_c = float(np.sum(_comb2(contingency)))
    a = contingency.sum(axis=1)
    b = contingency.sum(axis=0)
    sum_comb_a = float(np.sum(_comb2(a)))
    sum_comb_b = float(np.sum(_comb2(b)))
    comb_n = float(_comb2(n))

    expected = (sum_comb_a * sum_comb_b) / comb_n if comb_n > 0 else 0.0
    max_idx = 0.5 * (sum_comb_a + sum_comb_b)
    denom = max_idx - expected
    if denom == 0.0:
        return 1.0
    return float((sum_comb_c - expected) / denom)


def native_normalized_mutual_info_score(labels_true, labels_pred) -> float:
    """Hitung Normalized Mutual Information (NMI, rata-rata aritmetika) secara native."""
    u = np.asarray(labels_true)
    v = np.asarray(labels_pred)
    _, u_idx = np.unique(u, return_inverse=True)
    _, v_idx = np.unique(v, return_inverse=True)
    n = float(len(u))

    contingency = np.zeros((u_idx.max() + 1, v_idx.max() + 1), dtype=float)
    np.add.at(contingency, (u_idx, v_idx), 1.0)

    a = contingency.sum(axis=1)
    b = contingency.sum(axis=0)

    pi = a / n
    pj = b / n
    h_u = float(-np.sum(pi[pi > 0] * np.log(pi[pi > 0])))
    h_v = float(-np.sum(pj[pj > 0] * np.log(pj[pj > 0])))

    nz_i, nz_j = np.nonzero(contingency)
    p_ij = contingency[nz_i, nz_j] / n
    expected_ij = (a[nz_i] * b[nz_j]) / (n * n)
    mi = float(np.sum(p_ij * np.log(p_ij / expected_ij)))

    denom = 0.5 * (h_u + h_v)
    return float(mi / denom) if denom > 0.0 else 1.0
