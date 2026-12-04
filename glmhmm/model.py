"""Switching linear-Gaussian regression (input-driven HMM), fit by EM.

Memory note. An earlier version padded the design matrix to (S, Tmax, P),
which is fine for a handful of short sessions and fatal at scale: 200
sessions x 30,000 frames x 119 predictors x 8 bytes is ~570 GB. Here the
design and signals stay FLAT (T_total x P); only the per-state emission
log-densities and posteriors are padded, and those are padded in
length-bucketed batches so the padding waste stays bounded. Peak extra
memory is O(T_total * K) plus one batch of O(S_b * Tmax_b * K).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from .config import FitConfig

if TYPE_CHECKING:
    import pandas as pd


def _lse(a: np.ndarray, axis: int) -> np.ndarray:
    """Log-sum-exp with the max trick.

    Inlined rather than scipy's, whose per-call overhead dominates a T-step
    recursion.
    """
    m = np.max(a, axis=axis, keepdims=True)
    m = np.where(np.isfinite(m), m, 0.0)
    return (m + np.log(np.sum(np.exp(a - m), axis=axis, keepdims=True))).squeeze(axis)


class SwitchingGLM:
    """Input-driven HMM with linear-Gaussian emissions.

        z_t | z_{t-1} ~ Categorical(A[z_{t-1}, :])
        y_t | z_t = k  ~ N(W_k x_t + b_k, S_k)

    Univariate (D=1) or multivariate (one latent state shared across regions,
    which is the interesting case: it asks whether the recorded set switches
    regime together).

    Fit by EM. The M-step for W is ridge-penalized weighted least squares;
    the bias is unpenalized. Sessions are independent sequences.

    K=1 reduces exactly to ridge regression. It is the baseline the switching
    model must beat on held-out log-likelihood to be worth reporting.
    """

    #: cap on S_b * Tmax_b per forward-backward batch (elements, not bytes)
    MAX_BATCH_ELEMS = 2_000_000

    def __init__(self, cfg: FitConfig | None = None):
        self.cfg = FitConfig() if cfg is None else cfg
        self.K = self.cfg.n_states
        self.A = self.pi = self.W = self.b = self.S = None
        self.ll_trace_: list[float] = []
        self.ll_: float = np.nan
        self.converged_: bool = False
        self.W_animal: dict = {}  # animal -> [W_k]; empty = complete pooling
        self.b_animal: dict = {}

    # ------------------------------------------------------------ batching --
    @classmethod
    def _batches(cls, ss, max_elems: int | None = None) -> list[dict]:
        """Group sessions into length-bucketed batches of frame INDICES.

        Sorting by length before grouping keeps padding waste small: a batch
        of similar-length sessions pads to near their common length rather
        than to the global maximum.
        """
        max_elems = cls.MAX_BATCH_ELEMS if max_elems is None else max_elems
        seqs = sorted((idx for idx, _, _ in ss.sequences()), key=len, reverse=True)
        out, cur = [], []
        for idx in seqs:
            trial = [*cur, idx]
            if cur and len(trial) * len(trial[0]) > max_elems:
                out.append(cur)
                cur = [idx]
            else:
                cur = trial
        if cur:
            out.append(cur)

        packed = []
        for group in out:
            lens = np.array([len(i) for i in group])
            S, Tm = len(group), int(lens.max())
            idxm = np.full((S, Tm), -1, int)
            for s, i in enumerate(group):
                idxm[s, : len(i)] = i
            packed.append(
                dict(idx=idxm, lens=lens, S=S, Tm=Tm, valid=np.arange(Tm)[None, :] < lens[:, None])
            )
        return packed

    # ---------------------------------------------------------- emissions --
    def _state_mean(self, ss, k: int) -> np.ndarray:
        """Return the (T, D) mean for state k.

        Uses per-animal weights where the animal was seen during fitting and
        the group weights otherwise.
        """
        if not getattr(self, "W_animal", None):
            return ss.X @ self.W[k].T + self.b[k]
        out = ss.X @ self.W[k].T + self.b[k]
        for a, Ws in self.W_animal.items():
            m = ss.animal == a
            if m.any() and Ws[k] is not None:
                out[m] = ss.X[m] @ Ws[k].T + self.b_animal[a][k]
        return out

    def _log_emission_flat(self, ss) -> np.ndarray:
        """Return (T_total, K) log N(y_t | W_k x_t + b_k, S_k) on the flat design.

        No padding -- this is the large array and it stays flat.
        """
        Y = ss.Y
        D = Y.shape[1]
        out = np.empty((len(ss.X), self.K))
        for k in range(self.K):
            R = Y - self._state_mean(ss, k)
            # S already carries var_floor (added once, in _init and the
            # M-step), so the reported S is the covariance scored here. The
            # guards below only matter for an S loaded from elsewhere.
            Sk = self.S[k]
            if D == 1:
                v = max(float(Sk[0, 0]), self.cfg.var_floor)
                out[:, k] = -0.5 * (np.log(2 * np.pi * v) + R[:, 0] ** 2 / v)
            else:
                try:
                    L = np.linalg.cholesky(Sk)
                except np.linalg.LinAlgError:
                    w, V = np.linalg.eigh(Sk)
                    L = np.linalg.cholesky(V @ np.diag(np.maximum(w, self.cfg.var_floor)) @ V.T)
                sol = np.linalg.solve(L, R.T).T
                out[:, k] = -0.5 * (
                    D * np.log(2 * np.pi) + 2.0 * np.log(np.diag(L)).sum() + (sol**2).sum(1)
                )
        return out

    @staticmethod
    def _gather(flat: np.ndarray, bt: dict) -> np.ndarray:
        """Scatter flat per-frame values into this batch's padded layout."""
        g = np.zeros((bt["S"], bt["Tm"], flat.shape[1]))
        m = bt["valid"]
        g[m] = flat[bt["idx"][m]]
        return g

    # ------------------------------------------ forward-backward (batched) --
    def _fb_batch(self, logB: np.ndarray, bt: dict):
        S, Tm, K = bt["S"], bt["Tm"], self.K
        lens, valid = bt["lens"], bt["valid"]
        logA = np.log(self.A + 1e-300)

        la = np.full((S, Tm, K), -np.inf)
        la[:, 0, :] = np.log(self.pi + 1e-300) + logB[:, 0, :]
        for t in range(1, Tm):
            m = lens > t
            if not m.any():
                break
            la[m, t, :] = _lse(la[m, t - 1, :][:, :, None] + logA[None], 1) + logB[m, t, :]

        lb = np.zeros((S, Tm, K))
        for t in range(Tm - 2, -1, -1):
            m = lens > t + 1
            if not m.any():
                continue
            lb[m, t, :] = _lse(logA[None] + (logB[m, t + 1, :] + lb[m, t + 1, :])[:, None, :], 2)

        ll_seq = _lse(la[np.arange(S), lens - 1, :], axis=1)

        lg = la + lb - ll_seq[:, None, None]
        lg[~valid] = -np.inf
        g = np.exp(lg - _lse(lg, axis=2)[..., None])
        g[~valid] = 0.0

        xi = np.zeros((K, K))
        chunk = max(1, int(4e6 / max(S * K * K, 1)))
        for t0 in range(0, max(Tm - 1, 0), chunk):
            t1 = min(t0 + chunk, Tm - 1)
            if t1 <= t0:
                break
            e = np.exp(
                la[:, t0:t1, :, None]
                + logA[None, None]
                + (logB[:, t0 + 1 : t1 + 1, :] + lb[:, t0 + 1 : t1 + 1, :])[:, :, None, :]
                - ll_seq[:, None, None, None]
            )
            e[~valid[:, t0 + 1 : t1 + 1]] = 0.0
            xi += e.sum((0, 1))
        return g, xi, float(ll_seq.sum())

    def _e_step(self, ss, batches, logB_flat):
        """Run forward-backward over all batches.

        Returns flat posteriors (T_total, K), summed xi, total LL, and the
        summed first-frame posteriors for pi.
        """
        gamma = np.zeros((len(ss.X), self.K))
        xi = np.zeros((self.K, self.K))
        p0 = np.zeros(self.K)
        ll = 0.0
        for bt in batches:
            g, x, ll_b = self._fb_batch(self._gather(logB_flat, bt), bt)
            m = bt["valid"]
            gamma[bt["idx"][m]] = g[m]
            xi += x
            p0 += g[:, 0, :].sum(0)
            ll += ll_b
        return gamma, xi, p0, ll

    # --------------------------------------------------------- M-step bits --
    @staticmethod
    def _enet_coord_descent(G, c, g_diag, alpha1, alpha2, w0, max_iter=500, tol=1e-6):
        """Elastic net by cyclic coordinate descent on the Gram matrix.

        Minimises 0.5*||y - Xb||^2_w + alpha1*||b||_1 + 0.5*alpha2*||b||^2
        using only G = X' diag(w) X and c = X' diag(w) y, so the cost is
        O(P^2) per sweep and independent of the number of frames. At P ~ 124
        this is negligible, which is what makes L1 affordable inside EM.

        Operates on CENTRED X and y, so the intercept is unpenalised and
        recovered afterwards from the weighted means.
        """
        b = w0.copy()
        Gb = G @ b
        for _ in range(max_iter):
            delta = 0.0
            for j in range(b.size):
                if g_diag[j] <= 0:
                    continue
                r = c[j] - Gb[j] + g_diag[j] * b[j]
                nb = np.sign(r) * max(abs(r) - alpha1, 0.0) / (g_diag[j] + alpha2)
                d = nb - b[j]
                if d != 0.0:
                    Gb += G[:, j] * d
                    b[j] = nb
                    delta = max(delta, abs(d))
            if delta < tol:
                break
        return b

    def _rank_reduce(self, W, b, X, Y, w, r):
        """Project a fitted W onto its leading r output dimensions.

        Reduced-rank ridge (Mukherjee & Zhu 2011): the rank-r minimiser of
        the weighted squared error is U_r U_r' W_full, where U_r are the top
        r eigenvectors of the fitted-response covariance W G W' with
        G = X' diag(w) X. Exact, one eigendecomposition of a D x D matrix.

        The intercept is refitted afterwards from the weighted means, so it
        is not forced through the rank constraint.
        """
        D = Y.shape[1]
        r = int(min(max(r, 1), D))
        if r >= D:
            return W, b
        sw = w.sum()
        xm = (X * w[:, None]).sum(0) / max(sw, 1e-12)
        ym = (Y * w[:, None]).sum(0) / max(sw, 1e-12)
        Xc = X - xm
        G = (Xc * w[:, None]).T @ Xc
        M = W @ G @ W.T  # (D, D) fitted covariance
        M = 0.5 * (M + M.T)
        vals, vecs = np.linalg.eigh(M)
        U = vecs[:, np.argsort(-vals)[:r]]  # (D, r)
        Wr = U @ (U.T @ W)
        return Wr, ym - Wr @ xm

    def _enet_solve(self, X, Y, w, alpha, cfg):
        """Weighted elastic-net fit of all D outputs. Returns (W, b).

        Columns are centred by their weighted means; the intercept is then
        the weighted mean of y minus the fitted mean of X, so it is never
        penalised.
        """
        D = Y.shape[1]
        sw = w.sum()
        xm = (X * w[:, None]).sum(0) / max(sw, 1e-12)
        ym = (Y * w[:, None]).sum(0) / max(sw, 1e-12)
        Xc = X - xm
        Xw = Xc * w[:, None]
        G = Xw.T @ Xc
        C = Xw.T @ (Y - ym)
        gd = np.diag(G).copy()
        a1 = alpha * cfg.l1_ratio * sw
        a2 = alpha * (1.0 - cfg.l1_ratio) * sw
        W = np.zeros((D, X.shape[1]))
        for d in range(D):
            W[d] = self._enet_coord_descent(
                G, C[:, d], gd, a1, a2, W[d], max_iter=cfg.max_cd_iter, tol=cfg.cd_tol
            )
        return W, ym - W @ xm

    def _ridge_solve(self, G, C, P, lam):
        Reg = lam * np.eye(P + 1)
        Reg[-1, -1] = 0.0  # bias unpenalized
        return (lambda beta: (beta[:P].T, beta[P]))(np.linalg.solve(G + Reg, C))

    def _solve_weights_hier(self, ss, gamma, k, animals, idx_by_animal):
        """Partial-pooling weight update for one state.

        Fits W_a = W_group + delta_a with ridge `ridge` on W_group and
        `hier_tau` on each delta_a. Solved as one joint system in
        [beta_group; delta_1 .. delta_A] whose blocks are per-animal Gram
        matrices, so nothing of size (T x A*P) is ever materialised:

            row g : (sum_a G_a + lam I) beta + sum_a G_a delta_a = sum_a C_a
            row a : G_a beta + (G_a + tau I) delta_a             = C_a

        Returns (W_group, b_group, {animal: (W_a, b_a)}).
        """
        P, D = ss.X.shape[1], ss.Y.shape[1]
        A, Q = len(animals), P + 1
        lam, tau = self.cfg.ridge, float(self.cfg.hier_tau)

        Gs, Cs = [], []
        for a in animals:
            i = idx_by_animal[a]
            Xa = np.column_stack([ss.X[i], np.ones(i.size)])
            w = gamma[i, k]
            Xw = Xa * w[:, None]
            Gs.append(Xw.T @ Xa)
            Cs.append(Xw.T @ ss.Y[i])

        M = np.zeros(((A + 1) * Q, (A + 1) * Q))
        R = np.zeros(((A + 1) * Q, D))
        Gsum = np.zeros((Q, Q))
        for a in range(A):
            Gsum += Gs[a]
            R[:Q] += Cs[a]
            M[:Q, (a + 1) * Q : (a + 2) * Q] = Gs[a]
            M[(a + 1) * Q : (a + 2) * Q, :Q] = Gs[a]
            blk = Gs[a] + tau * np.eye(Q)
            blk[-1, -1] -= tau  # intercepts unpenalised
            M[(a + 1) * Q : (a + 2) * Q, (a + 1) * Q : (a + 2) * Q] = blk
            R[(a + 1) * Q : (a + 2) * Q] = Cs[a]
        Reg = lam * np.eye(Q)
        Reg[-1, -1] = 0.0
        M[:Q, :Q] = Gsum + Reg

        beta = np.linalg.solve(M + 1e-8 * np.eye(M.shape[0]), R)
        Wg, bg = beta[:P].T, beta[P]
        per = {}
        for a_i, a in enumerate(animals):
            d = beta[(a_i + 1) * Q : (a_i + 2) * Q]
            per[a] = (Wg + d[:P].T, bg + d[P])
        return Wg, bg, per

    def _init(self, ss, rng):
        X, Y = ss.X, ss.Y
        P, D = X.shape[1], Y.shape[1]
        Xb = np.column_stack([X, np.ones(len(X))])
        W0, b0 = self._ridge_solve(Xb.T @ Xb, Xb.T @ Y, P, self.cfg.ridge)
        R = Y - (X @ W0.T + b0)
        self.W = np.stack(
            [W0 * (1.0 + 0.15 * rng.standard_normal(W0.shape)) for _ in range(self.K)]
        )
        self.b = np.stack([b0 + 0.15 * rng.standard_normal(D) * R.std(0) for _ in range(self.K)])
        s = np.atleast_2d(np.cov(R.T)) if D > 1 else np.array([[R.var()]])
        floor = self.cfg.var_floor * np.eye(D)
        self.S = np.stack([s * (0.5 + rng.random()) + floor for _ in range(self.K)])
        A = np.full((self.K, self.K), 1.0 / max(self.K, 1))
        np.fill_diagonal(A, 0.9)
        self.A = A / A.sum(1, keepdims=True)
        self.pi = np.full(self.K, 1.0 / self.K)

    # ----------------------------------------------------------------- fit --
    def fit(self, ss, verbose: bool | None = None) -> SwitchingGLM:  # noqa: C901
        """Fit by EM with cfg.n_restarts random restarts; keep the best LL.

        States are reordered by occupancy afterwards (unless observed_state),
        which fixes EM label switching. Returns self.
        """
        cfg = self.cfg
        verbose = cfg.verbose if verbose is None else verbose
        if cfg.observed_state:
            if getattr(ss, "state_obs", None) is None:
                raise ValueError(
                    "observed_state=True needs a SessionSet carrying "
                    "state_obs; rebuild it with the current build_sessionset."
                )
            n_obs = int(np.asarray(ss.state_obs).max()) + 1
            if self.K != n_obs:
                raise ValueError(
                    f"observed_state has {n_obs} distinct states but "
                    f"n_states={self.K}; set n_states={n_obs}."
                )
        batches = self._batches(ss)
        P, D = ss.X.shape[1], ss.Y.shape[1]
        Xb = np.column_stack([ss.X, np.ones(len(ss.X))])
        Y = ss.Y
        animals = sorted(np.unique(ss.animal).tolist())
        idx_by_animal = {a: np.flatnonzero(ss.animal == a) for a in animals}
        self.W_animal, self.b_animal = {}, {}

        self._alpha = cfg.ridge
        if cfg.penalty == "elasticnet":
            self._alpha = self._select_alpha(ss, animals, idx_by_animal, verbose)

        best_ll, best = -np.inf, None
        for r in range(cfg.n_restarts):
            rng = np.random.default_rng(cfg.seed + 1000 * r)
            self.W_animal, self.b_animal = {}, {}
            self._init(ss, rng)
            prev, trace, converged, it, ll = -np.inf, [], False, 0, -np.inf

            for it in range(cfg.max_iter):  # noqa: B007 - read after the loop
                gamma, xi, p0, ll = self._e_step(ss, batches, self._log_emission_flat(ss))

                if cfg.share_weights:
                    # One W pooled across states; bias stays state-specific.
                    # Solve the joint problem with a shared slope block and K
                    # free intercepts, so b_k is not absorbed into W.
                    G = np.zeros((P + self.K, P + self.K))
                    C = np.zeros((P + self.K, D))
                    XtX = ss.X.T @ ss.X
                    G[:P, :P] = XtX
                    C[:P] = ss.X.T @ Y
                    for k in range(self.K):
                        w = gamma[:, k]
                        xw = ss.X.T @ w
                        G[:P, P + k] = xw
                        G[P + k, :P] = xw
                        G[P + k, P + k] = w.sum()
                        C[P + k] = w @ Y
                    # gamma rows sum to 1, so the shared slope block is the
                    # unweighted normal equation; only the intercepts are
                    # responsibility-weighted.
                    Reg = cfg.ridge * np.eye(P + self.K)
                    Reg[P:, P:] = 0.0  # intercepts free
                    beta = np.linalg.solve(G + Reg, C)
                    Wshared = beta[:P].T
                    for k in range(self.K):
                        self.W[k] = Wshared
                        self.b[k] = beta[P + k]
                elif cfg.hier_tau is not None:
                    # Partial pooling: W_a = W_group + delta_a, each delta
                    # penalised by hier_tau. Held-out animals fall back to
                    # W_group, which this estimates more cleanly than complete
                    # pooling does when filters are animal-specific.
                    for k in range(self.K):
                        Wg, bg, per = self._solve_weights_hier(
                            ss, gamma, k, animals, idx_by_animal
                        )
                        self.W[k], self.b[k] = Wg, bg
                        for a, (Wa, ba) in per.items():
                            self.W_animal.setdefault(a, [None] * self.K)
                            self.b_animal.setdefault(a, [None] * self.K)
                            self.W_animal[a][k] = Wa
                            self.b_animal[a][k] = ba
                elif cfg.penalty == "elasticnet":
                    for k in range(self.K):
                        self.W[k], self.b[k] = self._enet_solve(
                            ss.X, Y, gamma[:, k], self._alpha, cfg
                        )
                else:
                    for k in range(self.K):  # weights
                        Xw = Xb * gamma[:, k][:, None]
                        Wk, bk = self._ridge_solve(Xw.T @ Xb, Xw.T @ Y, P, cfg.ridge)
                        if cfg.rank is not None:
                            Wk, bk = self._rank_reduce(Wk, bk, ss.X, Y, gamma[:, k], cfg.rank)
                        self.W[k], self.b[k] = Wk, bk

                for k in range(self.K):  # covariances
                    Rk = Y - self._state_mean(ss, k)
                    w = gamma[:, k]
                    self.S[k] = (Rk * w[:, None]).T @ Rk / max(
                        w.sum(), 1.0
                    ) + cfg.var_floor * np.eye(D)

                A = np.maximum(xi + cfg.sticky * np.eye(self.K), 1e-12)
                self.A = A / A.sum(1, keepdims=True)
                self.pi = p0 / max(p0.sum(), 1e-12)

                if cfg.observed_state:
                    # Fit the emissions once, then score under the fitted
                    # model so ll is comparable with the inferred-state case.
                    self.pi = gamma[0] / max(gamma[0].sum(), 1e-12)
                    ll = self.log_likelihood(ss)
                    trace.append(ll)
                    converged = True
                    break
                trace.append(ll)
                if abs(ll - prev) < cfg.tol * max(abs(prev), 1.0):
                    converged = True
                    break
                prev = ll

            if verbose:
                print(  # noqa: T201
                    f"   restart {r}: ll={ll:.1f} ({it + 1} iters, converged={converged})",
                    flush=True,
                )
            if ll > best_ll:
                best_ll = ll
                best = (
                    self.A.copy(),
                    self.pi.copy(),
                    self.W.copy(),
                    self.b.copy(),
                    self.S.copy(),
                    list(trace),
                    converged,
                    {a: list(v) for a, v in self.W_animal.items()},
                    {a: list(v) for a, v in self.b_animal.items()},
                )

        (
            self.A,
            self.pi,
            self.W,
            self.b,
            self.S,
            self.ll_trace_,
            self.converged_,
            self.W_animal,
            self.b_animal,
        ) = best
        self.ll_ = float(best_ll)
        if not cfg.observed_state:
            # Canonical ordering by occupancy resolves EM label switching.
            # With an OBSERVED state it would scramble the correspondence
            # between the state label and its weight matrix, so state k must
            # keep meaning observed state k.
            self._order_states(ss)
        return self

    def _select_alpha(self, ss, animals, idx_by_animal, verbose):
        """Pick the elastic-net alpha on a held-out VALIDATION animal.

        The validation animal is drawn from the training set only, so the
        outer held-out animal never informs selection. With a single
        candidate (or none) this is a no-op.
        """
        cands = list(self.cfg.l1_alphas) or [self.cfg.ridge]
        if len(cands) == 1 or len(animals) < 3:
            return float(cands[0])
        val = animals[len(animals) // 2]  # deterministic choice
        tr = np.concatenate([idx_by_animal[a] for a in animals if a != val])
        te = idx_by_animal[val]
        Xtr, Ytr, Xte, Yte = ss.X[tr], ss.Y[tr], ss.X[te], ss.Y[te]
        w = np.ones(tr.size)
        best, best_err = cands[0], np.inf
        for a in cands:
            W, b = self._enet_solve(Xtr, Ytr, w, a, self.cfg)
            err = float(np.mean((Yte - (Xte @ W.T + b)) ** 2))
            nz = int((np.abs(W) > 0).sum())
            if verbose:
                print(f"   alpha={a:.4g}: val MSE={err:.5f}, nonzero={nz}", flush=True)  # noqa: T201
            if err < best_err:
                best, best_err = a, err
        if verbose:
            print(f"   selected alpha={best:.4g} (validation animal {val})", flush=True)  # noqa: T201
        return float(best)

    def rank_components(self, ss, state: int = 0):
        """Decompose the fitted W into shared filters and region loadings.

        Returns (loadings, filters, variance_explained):
          loadings  (D, r) DataFrame, region x component -- how strongly each
                    region reads out each shared filter, and with what sign
          filters   (r, P) DataFrame, component x predictor -- the shared
                    filter bank, in basis coefficients. Reconstruct a
                    component's temporal kernel for one feature by combining
                    its n_basis coefficients with the raised-cosine basis.
          variance_explained  per component, from the singular values

        Meaningful only when cfg.rank is set; a full-rank W decomposes but
        the components carry no constraint and should not be interpreted.
        """
        import pandas as pd

        W = self.W[state]
        U, S, Vt = np.linalg.svd(W, full_matrices=False)
        r = int(self.cfg.rank or W.shape[0])
        r = min(r, len(S))
        ve = (S**2 / max((S**2).sum(), 1e-12))[:r]
        load = pd.DataFrame(
            U[:, :r] * S[:r], index=ss.regions, columns=[f"c{i}" for i in range(r)]
        )
        filt = pd.DataFrame(Vt[:r], index=[f"c{i}" for i in range(r)], columns=ss.feature_names)
        return load, filt, ve

    def sparsity(self, ss) -> pd.DataFrame:
        """Nonzero weights per feature group per state.

        Only meaningful under penalty='elasticnet'; ridge never produces
        exact zeros, so every count would equal the group size.
        """
        import pandas as pd

        rows = []
        for k in range(self.K):
            for i, r in enumerate(ss.regions):
                d = dict(state=k, region=r)
                for grp in np.unique(ss.feature_groups):
                    m = ss.feature_groups == grp
                    w = self.W[k, i, m]
                    d[grp] = f"{int((np.abs(w) > 0).sum())}/{int(m.sum())}"
                rows.append(d)
        return pd.DataFrame(rows)

    def _order_states(self, ss) -> None:
        """Canonical state order by occupancy, descending.

        Label switching is inherent to EM; without a canonical order, weight
        tables are not comparable across restarts, folds, or regions.
        """
        self._permute(np.argsort(-self.posterior_occupancy(ss)))

    def _permute(self, o: np.ndarray) -> None:
        """Relabel states: new state j is old state o[j], in every state-indexed parameter."""
        self.W, self.b, self.S = self.W[o], self.b[o], self.S[o]
        self.A = self.A[np.ix_(o, o)]
        self.pi = self.pi[o]
        for a in self.W_animal:
            self.W_animal[a] = [self.W_animal[a][i] for i in o]
            self.b_animal[a] = [self.b_animal[a][i] for i in o]

    # ------------------------------------------------------------ inference
    def posteriors(self, ss) -> np.ndarray:
        """Smoothed state posteriors gamma[t, k], in original frame order.

        Uses future observations -- a fit statistic, not a prediction.
        """
        return self._e_step(ss, self._batches(ss), self._log_emission_flat(ss))[0]

    def posterior_occupancy(self, ss) -> np.ndarray:
        """Mean posterior probability of each state over all frames."""
        return self.posteriors(ss).mean(0)

    def log_likelihood(self, ss) -> float:
        """Total marginal log-likelihood (nats), summed over sessions."""
        return self._e_step(ss, self._batches(ss), self._log_emission_flat(ss))[3]

    def filtered_predict(self, ss) -> np.ndarray:
        """One-step-ahead prediction under FILTERED (causal) state beliefs.

        Smoothed posteriors see the future, so a state-conditioned R^2 built
        from them is circular. Held-out performance must use this.
        """
        logB_flat = self._log_emission_flat(ss)
        logA = np.log(self.A + 1e-300)
        D = ss.Y.shape[1]
        mu_flat = np.stack([self._state_mean(ss, k) for k in range(self.K)], axis=1)  # (T, K, D)
        out = np.zeros_like(ss.Y)
        for bt in self._batches(ss):
            logB = self._gather(logB_flat, bt)
            S, Tm = bt["S"], bt["Tm"]
            mu = np.zeros((S, Tm, self.K, D))
            m = bt["valid"]
            mu[m] = mu_flat[bt["idx"][m]]
            Yp = np.zeros((S, Tm, D))
            la = np.tile(np.log(self.pi + 1e-300), (S, 1))
            for t in range(Tm):
                pred = la if t == 0 else _lse(la[:, :, None] + logA[None], 1)
                p = np.exp(pred - _lse(pred, axis=1)[:, None])
                Yp[:, t, :] = np.einsum("sk,skd->sd", p, mu[:, t])
                la = pred + logB[:, t, :]
                la = la - _lse(la, axis=1)[:, None]
            out[bt["idx"][m]] = Yp[m]
        return out

    def stationary(self) -> np.ndarray:
        """Stationary state distribution: leading left eigenvector of A."""
        w, V = np.linalg.eig(self.A.T)
        v = np.real(V[:, int(np.argmin(np.abs(w - 1.0)))])
        v = np.abs(v)
        return v / v.sum()

    def input_predict(self, ss) -> np.ndarray:
        """Prediction under the STATIONARY state distribution.

        y_hat_t = sum_k pi_stat[k] (W_k x_t + b_k)

        Conditions on nothing from y, so the resulting R^2 measures only what
        the regressors predict and is directly comparable across K.

        `filtered_predict` instead mixes by p(z_t | y_1..y_{t-1}), which is a
        proper one-step-ahead forecast but is a function of the signal's own
        past: with a state-specific bias and a signal autocorrelated over
        seconds, that posterior acts as an adaptive estimate of the local
        level of y. That channel is why predictive R^2 climbs with K whether
        or not any behavioural code exists. Report both.

        IMPORTANT LIMIT. Because this averages W_k over the stationary
        distribution, two genuinely different state weight sets collapse to
        their average -- which is close to the K=1 solution. So this metric
        is FLAT ACROSS K whether or not state-dependent coding is real, and
        verified so in both directions on synthetic data. It is the
        across-K-comparable encoding estimate, and it correctly refuses to
        inflate; it is NOT a test for state-dependent coding. For that, use
        evaluate.weight_sharing_test (held-out likelihood, unconstrained vs
        pooled W at matched K) and the per-state weight table.
        """
        if self.cfg.observed_state and getattr(ss, "state_obs", None) is not None:
            # The state is given, including on held-out data, so predict from
            # the state that actually obtained rather than averaging over
            # states. Averaging would wash out exactly the state-specific
            # weights this model exists to fit.
            z = np.clip(np.asarray(ss.state_obs, int), 0, self.K - 1)
            out = np.zeros_like(ss.Y)
            for k in range(self.K):
                m = z == k
                if m.any():
                    out[m] = self._state_mean(ss, k)[m]
            return out
        pi = self.stationary()
        out = np.zeros_like(ss.Y)
        for k in range(self.K):
            out += pi[k] * self._state_mean(ss, k)
        return out

    def viterbi(self, ss) -> np.ndarray:
        """MAP state path per frame, in original frame order."""
        logB_flat = self._log_emission_flat(ss)
        logA = np.log(self.A + 1e-300)
        out = np.zeros(len(ss.X), int)
        for bt in self._batches(ss):
            logB = self._gather(logB_flat, bt)
            S, Tm, lens = bt["S"], bt["Tm"], bt["lens"]
            d = np.full((S, Tm, self.K), -np.inf)
            psi = np.zeros((S, Tm, self.K), int)
            d[:, 0, :] = np.log(self.pi + 1e-300) + logB[:, 0, :]
            for t in range(1, Tm):
                m = lens > t
                if not m.any():
                    break
                z = d[m, t - 1, :][:, :, None] + logA[None]
                psi[m, t, :] = z.argmax(1)
                d[m, t, :] = z.max(1) + logB[m, t, :]
            path = np.zeros((S, Tm), int)
            for s in range(S):
                n = int(lens[s])
                path[s, n - 1] = int(d[s, n - 1].argmax())
                for t in range(n - 2, -1, -1):
                    path[s, t] = psi[s, t + 1, path[s, t + 1]]
            m = bt["valid"]
            out[bt["idx"][m]] = path[m]
        return out

    # ----------------------------------------------------------- properties
    @property
    def n_params(self) -> int:
        """Free parameters: per-state W, b and S, plus transitions and initial."""
        K = self.K
        D, P = self.W.shape[1], self.W.shape[2]
        return K * (P * D + D + D * (D + 1) // 2) + K * (K - 1) + (K - 1)

    def expected_dwell_s(self, fs: float = 40.0) -> np.ndarray:
        """Geometric mean dwell implied by the self-transitions.

        Dwell under ~1 s is not credible given GCaMP6f kinetics; raise
        FitConfig.sticky if states flicker at the frame scale.
        """
        return 1.0 / ((1.0 - np.diag(self.A) + 1e-12) * fs)

    def to_dict(self) -> dict:
        """Serializable parameter bundle (no SessionSet reference)."""
        return dict(
            K=self.K,
            A=self.A,
            pi=self.pi,
            W=self.W,
            b=self.b,
            S=self.S,
            ll=self.ll_,
            ll_trace=np.asarray(self.ll_trace_),
            converged=self.converged_,
            W_animal={a: np.stack(v) for a, v in self.W_animal.items()},
            b_animal={a: np.stack(v) for a, v in self.b_animal.items()},
            cfg=vars(self.cfg).copy() if hasattr(self.cfg, "__dict__") else dict(),
        )

    @classmethod
    def from_dict(cls, d: dict, cfg: FitConfig | None = None) -> SwitchingGLM:
        """Rebuild a fitted model from to_dict() output."""
        m = cls(cfg or FitConfig(n_states=int(d["K"])))
        m.K = int(d["K"])
        m.A, m.pi, m.W, m.b, m.S = d["A"], d["pi"], d["W"], d["b"], d["S"]
        m.ll_ = float(d["ll"])
        m.ll_trace_ = list(np.asarray(d["ll_trace"]))
        m.converged_ = bool(d["converged"])
        m.W_animal = {a: list(v) for a, v in d.get("W_animal", {}).items()}
        m.b_animal = {a: list(v) for a, v in d.get("b_animal", {}).items()}
        return m
