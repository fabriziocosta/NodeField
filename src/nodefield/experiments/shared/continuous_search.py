"""Small, domain-independent PCA coordinate chart and rank-based optimizers."""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class PCAChart:
    """Displacements along training PCA directions in standard-deviation units.

    Anchoring at the complete initial descriptor (rather than its PCA
    reconstruction) preserves all components orthogonal to the search space.
    """
    components: np.ndarray
    scale: np.ndarray
    variance_ratio: np.ndarray
    training_count: int
    lower: np.ndarray
    upper: np.ndarray

    @classmethod
    def fit(cls, training, dimensions=64, seed=914):
        from sklearn.decomposition import PCA
        x = np.asarray(training, dtype=np.float32)
        if x.ndim != 2 or not np.isfinite(x).all() or not 1 <= dimensions < min(x.shape):
            raise ValueError("PCA requires finite training rows and dimensions below both axes")
        pca = PCA(n_components=dimensions, svd_solver="randomized", random_state=seed).fit(x)
        if np.any(pca.explained_variance_ <= np.finfo(x.dtype).eps*pca.explained_variance_[0]):
            raise ValueError("PCA search directions must have nonzero variance")
        return cls(pca.components_.astype(float), np.sqrt(pca.explained_variance_).astype(float),
                   pca.explained_variance_ratio_.astype(float), len(x), x.min(0), x.max(0))

    def displacement(self, coordinates):
        z = np.asarray(coordinates, dtype=float)
        if not 1 <= z.shape[-1] <= len(self.scale):
            raise ValueError("Coordinate dimension exceeds fitted PCA directions")
        d = z.shape[-1]
        return (z*self.scale[:d]) @ self.components[:d]

    def decode(self, anchor, coordinates):
        return np.asarray(anchor, dtype=float) + self.displacement(coordinates)

    def encode(self, anchor, descriptors, dimensions):
        """Least-squares coordinates of a descriptor relative to the anchor."""
        if not 1 <= dimensions <= len(self.scale):
            raise ValueError("Invalid chart dimension")
        return ((np.asarray(descriptors)-anchor) @ self.components[:dimensions].T)/self.scale[:dimensions]


class CMAES:
    """Positive-weight, rank-mu CMA-ES with cumulative step-size adaptation.

    The objective is minimized. Missing/nonfinite observations are failures,
    not synthetic fitness values. An update with fewer than two finite
    observations is skipped, preserving the previous distribution.
    """
    def __init__(self, dimensions, population, sigma=.25, seed=914, *, covariance=None):
        if dimensions < 1 or population < 4 or not np.isfinite(sigma) or sigma <= 0:
            raise ValueError("CMA-ES requires positive dimensions, scale and population >= 4")
        self.dimension = dimensions
        self.population = population
        self.mean = np.zeros(dimensions)
        self.covariance = np.eye(dimensions) if covariance is None else np.asarray(covariance,dtype=float).copy()
        if (self.covariance.shape!=(dimensions,dimensions) or not np.isfinite(self.covariance).all()
                or not np.allclose(self.covariance,self.covariance.T)
                or np.linalg.eigvalsh(self.covariance).min()<=0):
            raise ValueError("Initial covariance must be finite, symmetric and positive definite")
        self.path_c = np.zeros(dimensions)
        self.path_sigma = np.zeros(dimensions)
        self.initial_sigma = self.sigma = float(sigma)
        self.rng = np.random.default_rng(seed)
        self.updates = 0
        self._sample = None

    def ask(self):
        if self._sample is not None:
            raise RuntimeError("Call tell before asking for another population")
        eigenvalues, basis = np.linalg.eigh(self.covariance)
        eigenvalues = np.maximum(eigenvalues, 1e-12)
        self._invsqrt = (basis/np.sqrt(eigenvalues)) @ basis.T
        self._sample = self.mean + self.sigma * (
            self.rng.standard_normal((self.population, self.dimension)) *
            np.sqrt(eigenvalues)) @ basis.T
        return self._sample.copy()

    def tell(self, scores):
        if self._sample is None:
            raise RuntimeError("Call ask before tell")
        f = np.asarray(scores, dtype=float)
        if f.shape != (self.population,):
            raise ValueError("One score per population member required")
        order = np.flatnonzero(np.isfinite(f))
        order = order[np.argsort(f[order], kind="stable")]
        mu = min(self.population//2, len(order))
        x, self._sample = self._sample, None
        if mu < 2:
            return False
        n = self.dimension
        w = np.log(mu+.5)-np.log(np.arange(1,mu+1))
        w /= w.sum()
        meff = 1/np.sum(w*w)
        cc = (4+meff/n)/(n+4+2*meff/n)
        cs = (meff+2)/(n+meff+5)
        c1 = 2/((n+1.3)**2+meff)
        cmu = min(1-c1, 2*(meff-2+1/meff)/((n+2)**2+meff))
        damps = 1+2*max(0,np.sqrt((meff-1)/(n+1))-1)+cs
        chi = np.sqrt(n)*(1-1/(4*n)+1/(21*n*n))
        y = (x[order[:mu]]-self.mean)/self.sigma
        step = w @ y
        self.mean += self.sigma*step
        self.path_sigma = (1-cs)*self.path_sigma + np.sqrt(cs*(2-cs)*meff)*(self._invsqrt @ step)
        self.updates += 1
        norm = np.linalg.norm(self.path_sigma)
        h = float(norm/np.sqrt(1-(1-cs)**(2*self.updates))/chi < 1.4+2/(n+1))
        self.path_c = (1-cc)*self.path_c+h*np.sqrt(cc*(2-cc)*meff)*step
        rank_mu = (y.T*w) @ y
        self.covariance = ((1-c1-cmu+c1*(1-h)*cc*(2-cc))*self.covariance
                           + c1*np.outer(self.path_c,self.path_c)+cmu*rank_mu)
        self.covariance = (self.covariance+self.covariance.T)*.5
        # Bounded scale protects a learned generator from extreme excursions.
        self.sigma = float(np.clip(self.sigma*np.exp(cs/damps*(norm/chi-1)),
                                   self.initial_sigma/20, self.initial_sigma*5))
        return True


class GaussianSearch:
    """Matched fixed, greedy incumbent or rank-mean Gaussian exploration."""
    def __init__(self, dimensions, population, sigma=.25, seed=914, *, greedy=False, rank_mean=False):
        if dimensions < 1 or population < 1 or sigma <= 0:
            raise ValueError("Invalid Gaussian search shape or scale")
        self.mean = np.zeros(dimensions)
        self.covariance = np.eye(dimensions)
        self.population = population
        self.sigma = float(sigma)
        self.rng = np.random.default_rng(seed)
        self.greedy = greedy
        self.rank_mean = rank_mean
        if greedy and rank_mean:
            raise ValueError("Choose greedy or rank-mean updates")
        self.best = np.inf
        self.updates = 0
        self._sample = None

    def ask(self):
        if self._sample is not None:
            raise RuntimeError("Call tell before ask")
        self._sample = self.mean+self.sigma*self.rng.standard_normal((self.population,len(self.mean)))
        return self._sample.copy()

    def tell(self, scores):
        if self._sample is None:
            raise RuntimeError("Call ask before tell")
        f = np.asarray(scores, dtype=float)
        if f.shape != (self.population,):
            raise ValueError("One score per population member required")
        x, self._sample = self._sample, None
        f = np.where(np.isfinite(f),f,np.inf)
        i = int(np.argmin(f))
        if self.rank_mean:
            order = np.flatnonzero(np.isfinite(f))
            order = order[np.argsort(f[order], kind="stable")][:self.population//2]
            if len(order) >= 2:
                weights = np.log(len(order)+.5)-np.log(np.arange(1,len(order)+1))
                self.mean = (weights/weights.sum()) @ x[order]
                self.updates += 1
                return True
        if self.greedy and f[i] < self.best:
            self.best, self.mean = float(f[i]), x[i].copy()
            self.updates += 1
            return True
        return False
