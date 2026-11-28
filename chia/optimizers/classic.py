"""Conventional baselines: random search, Bayesian optimization, genetic algorithm.

Every optimizer implements `propose(history, n) -> list[dict]`, where history is
the list of evaluated Results so far (in order).
"""
from __future__ import annotations

import math
import warnings

from sklearn.exceptions import ConvergenceWarning

warnings.filterwarnings("ignore", category=ConvergenceWarning)
import random

import numpy as np
from scipy.stats import norm
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel


class Optimizer:
    name = "base"

    def __init__(self, space, seed: int = 0):
        self.space = space
        self.rng = random.Random(seed)
        self.np_rng = np.random.default_rng(seed)

    def propose(self, history, n):
        raise NotImplementedError


class RandomSearch(Optimizer):
    name = "random"

    def propose(self, history, n):
        return [self.space.sample(self.rng) for _ in range(n)]


class BayesOpt(Optimizer):
    """GP (Matern 5/2) on ordinal-encoded configs, expected improvement over a
    candidate pool of random samples plus mutations of the current best."""
    name = "bayesopt"

    def __init__(self, space, seed=0, n_init=8, pool=3000):
        super().__init__(space, seed)
        self.n_init, self.pool = n_init, pool

    def propose(self, history, n):
        if len(history) < self.n_init:
            return [self.space.sample(self.rng) for _ in range(n)]
        X = np.array([self.space.encode(r.config) for r in history])
        y = np.log(np.array([max(r.score, 1e-9) for r in history]))
        mu_y, sd_y = y.mean(), y.std() + 1e-9
        yn = (y - mu_y) / sd_y
        kernel = ConstantKernel(1.0) * Matern(length_scale=np.ones(X.shape[1]) * 0.5, nu=2.5) \
            + WhiteKernel(1e-3)
        gp = GaussianProcessRegressor(kernel, normalize_y=False, n_restarts_optimizer=2,
                                      random_state=self.rng.randrange(1 << 30))
        gp.fit(X, yn)

        seen = {self.space.key(r.config) for r in history}
        top = sorted(history, key=lambda r: -r.score)[:5]
        cands = [self.space.sample(self.rng) for _ in range(self.pool)]
        for r in top:
            cands += [self.space.mutate(r.config, self.rng, 0.15) for _ in range(self.pool // 10)]
        cands = [c for c in cands if self.space.key(c) not in seen]
        Xc = np.array([self.space.encode(c) for c in cands])
        mu, sd = gp.predict(Xc, return_std=True)
        best = yn.max()
        z = (mu - best) / np.maximum(sd, 1e-9)
        ei = (mu - best) * norm.cdf(z) + sd * norm.pdf(z)

        out, keys = [], set()
        for i in np.argsort(-ei):
            k = self.space.key(cands[i])
            if k not in keys:
                out.append(cands[i])
                keys.add(k)
            if len(out) == n:
                break
        return out


class Genetic(Optimizer):
    """Steady generational GA: tournament selection, uniform crossover,
    ordinal mutation, elitism. One generation = `pop` proposals."""
    name = "genetic"

    def __init__(self, space, seed=0, pop=12, elite=2, mut=0.2):
        super().__init__(space, seed)
        self.pop, self.elite, self.mut = pop, elite, mut

    def _tournament(self, pool, k=3):
        return max(self.rng.sample(pool, min(k, len(pool))), key=lambda r: r.score)

    def _child(self, pool):
        a, b = self._tournament(pool).config, self._tournament(pool).config
        child = {k: (a[k] if self.rng.random() < 0.5 else b[k]) for k in self.space.names}
        return self.space.mutate(child, self.rng, self.mut)

    def seed_population(self, n):
        return [self.space.sample(self.rng) for _ in range(n)]

    def propose(self, history, n):
        if len(history) < self.pop:
            return self.seed_population(n)
        # Parent pool: best `pop` designs seen so far (mu + lambda style).
        pool = sorted(history, key=lambda r: -r.score)[: self.pop]
        return [self._child(pool) for _ in range(n)]
