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

from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import numpy as np

from . import factor_noise as fa
from .config import FitConfig

if TYPE_CHECKING:
    import pandas as pd

    from .data import SessionSet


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
        # Set by fit() / from_dict(); typed as arrays so callers need no None checks.
        self.A: np.ndarray = None  # type: ignore[assignment]
        self.pi: np.ndarray = None  # type: ignore[assignment]
        self.W: np.ndarray = None  # type: ignore[assignment]
        self.b: np.ndarray = None  # type: ignore[assignment]
        self.S: np.ndarray = None  # type: ignore[assignment]
        self.ll_trace_: list[float] = []
        self.ll_: float = np.nan
        self.converged_: bool = False
        self.W_animal: dict = {}  # animal -> [W_k]; empty = complete pooling
        self.b_animal: dict = {}
        # Per-condition parameters (FitConfig.condition_transitions /
        # condition_weights); empty = shared across conditions.
        self.A_cond: dict = {}
        self.pi_cond: dict = {}
        self.W_cond: dict = {}  # condition -> (K, D, P)
        self.b_cond: dict = {}
        self.S_group: dict = {}  # noise group -> (K, D, D) diagonal
        # FitConfig.noise_rank > 0: noise group -> (K, D, r) loadings (S_group
        # then holds the unique variances), and the pooled full covariance.
        self.L_group: dict = {}
        self.S_pool: np.ndarray | None = None

    # ------------------------------------------------------------ batching --
    @classmethod
    def _batches(
        cls, ss, max_elems: int | None = None, by: np.ndarray | None = None
    ) -> list[dict]:
        """Group sessions into length-bucketed batches of frame INDICES.

        Sorting by length before grouping keeps padding waste small: a batch
        of similar-length sessions pads to near their common length rather
        than to the global maximum. With ``by`` (a per-frame label, constant
        within a sequence), sequences are batched per label and each batch
        carries it as ``"cond"``.
        """
        max_elems = cls.MAX_BATCH_ELEMS if max_elems is None else max_elems
        seqs = [idx for idx, _, _ in ss.sequences()]
        if by is None:
            return cls._pack(seqs, max_elems)
        out = []
        for c in sorted({by[i[0]] for i in seqs}, key=str):
            for bt in cls._pack([i for i in seqs if by[i[0]] == c], max_elems):
                bt["cond"] = c
                out.append(bt)
        return out

    @staticmethod
    def _pack(seqs: list, max_elems: int) -> list[dict]:
        """Length-bucket sequences (index arrays) into padded batches."""
        seqs = sorted(seqs, key=len, reverse=True)
        out: list[list[np.ndarray]] = []
        cur: list[np.ndarray] = []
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

    # ---------------------------------------------------- missing / groups --
    def _mask(self, ss: SessionSet) -> np.ndarray | None:
        """Presence mask of Y (True = observed), or None when all entries are finite."""
        fin = np.isfinite(ss.Y)
        if fin.all():
            return None
        if self.cfg.covariance != "diag":
            raise ValueError(
                "Y has missing (non-finite) entries; set covariance='diag' to marginalise them."
            )
        return fin

    @staticmethod
    def _conditions(ss: SessionSet) -> np.ndarray:
        c = getattr(ss, "condition", None)
        if c is None:
            raise ValueError("this configuration needs SessionSet.condition (per-frame labels)")
        return np.asarray(c)

    def _make_batches(self, ss: SessionSet) -> list[dict]:
        by = self._conditions(ss) if (self.cfg.condition_transitions or self.A_cond) else None
        return self._batches(ss, by=by)

    def _trans(self, bt: dict) -> tuple[np.ndarray, np.ndarray]:
        """Transition matrix and initial distribution for one batch."""
        if self.A_cond:
            c = bt.get("cond")
            if c not in self.A_cond:
                raise ValueError(f"condition {c!r} was not seen in training")
            return self.A_cond[c], self.pi_cond[c]
        return self.A, self.pi

    @staticmethod
    def _row_groups(M: np.ndarray, idx: np.ndarray) -> tuple[np.ndarray, list[np.ndarray]]:
        """Distinct presence patterns among rows ``idx`` of ``M`` and their row indices."""
        pats, inv = np.unique(M[idx], axis=0, return_inverse=True)
        inv = np.asarray(inv).ravel()
        return pats, [idx[inv == i] for i in range(len(pats))]

    @staticmethod
    def _solve_by_pattern(
        gram: Callable[[np.ndarray], np.ndarray],
        C: np.ndarray,
        Reg: np.ndarray,
        pats: np.ndarray,
        groups: list[np.ndarray],
    ) -> np.ndarray:
        """Per-output normal equations when outputs are missing on some rows.

        Output d solves (sum of ``gram(rows)`` over row groups where d is
        present + Reg) beta_d = C_d; ``C`` must already exclude absent entries
        (zero-filled Y). Outputs with the same presence profile share a solve;
        an output never present keeps zero weights.
        """
        Gp = [gram(r) for r in groups]
        beta = np.zeros_like(C, dtype=float)
        prof, inv = np.unique(np.asarray(pats).T, axis=0, return_inverse=True)
        inv = np.asarray(inv).ravel()
        for j, pr in enumerate(prof):
            if not pr.any():
                continue
            dims = np.flatnonzero(inv == j)
            G = sum(Gp[i] for i in np.flatnonzero(pr))
            beta[:, dims] = np.linalg.solve(G + Reg, C[:, dims])
        return beta

    def _wls(
        self, ss: SessionSet, M: np.ndarray | None, idx: np.ndarray, w: np.ndarray, lam: float
    ) -> tuple[np.ndarray, np.ndarray]:
        """Weighted ridge (bias unpenalised) on rows ``idx``; NaN outputs per ``M`` skipped."""
        P = ss.X.shape[1]
        Xb = np.column_stack([ss.X[idx], np.ones(idx.size)])
        Xw = Xb * w[:, None]
        Reg = lam * np.eye(P + 1)
        Reg[-1, -1] = 0.0
        if M is None:
            beta = np.linalg.solve(Xw.T @ Xb + Reg, Xw.T @ ss.Y[idx])
        else:
            Mi = M[idx]
            C = Xw.T @ np.where(Mi, ss.Y[idx], 0.0)
            pats, groups = self._row_groups(Mi, np.arange(idx.size))
            beta = self._solve_by_pattern(lambda r: Xw[r].T @ Xb[r], C, Reg, pats, groups)
        return beta[:P].T, beta[P]

    # ---------------------------------------------------------- emissions --
    def _state_mean(self, ss, k: int) -> np.ndarray:
        """Return the (T, D) mean for state k.

        Uses per-animal weights where the animal was seen during fitting and
        the group weights otherwise.
        """
        if getattr(self, "W_cond", None):
            cond = self._conditions(ss)
            out = np.empty((len(ss.X), self.W.shape[1]))
            for c in np.unique(cond):
                if c not in self.W_cond:
                    raise ValueError(f"condition {c!r} was not seen in training")
                m = cond == c
                out[m] = ss.X[m] @ self.W_cond[c][k].T + self.b_cond[c][k]
            return out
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
        M = self._mask(ss)
        out = np.empty((len(ss.X), self.K))
        for k in range(self.K):
            R = Y - self._state_mean(ss, k)
            # S already carries var_floor (added once, in _init and the
            # M-step), so the reported S is the covariance scored here. The
            # guards below only matter for an S loaded from elsewhere.
            Sk = self.S[k]
            if self.S_group and getattr(ss, "noise_group", None) is not None:
                out[:, k] = self._log_emission_groups(ss, R, M, k)
            elif self.cfg.covariance == "diag" and (D > 1 or M is not None):
                vd = np.maximum(np.diag(Sk), self.cfg.var_floor)
                if M is None:
                    out[:, k] = -0.5 * (
                        D * np.log(2 * np.pi) + np.log(vd).sum() + (R**2) @ (1.0 / vd)
                    )
                else:  # absent outputs marginalised out
                    R0 = np.where(M, R, 0.0)
                    out[:, k] = -0.5 * (
                        M @ (np.log(2 * np.pi) + np.log(vd)) + (R0**2) @ (1.0 / vd)
                    )
            elif D == 1:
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

    def _log_emission_groups(
        self, ss: SessionSet, R: np.ndarray, M: np.ndarray | None, k: int
    ) -> np.ndarray:
        """Diagonal log-density with each noise group's variance (pooled if unseen)."""
        grp = np.asarray(ss.noise_group)
        out = np.empty(len(R))
        for g in np.unique(grp):
            m = grp == g
            if self.L_group:
                Mg = None if M is None else M[m]
                if g in self.L_group:
                    psi = np.maximum(np.diag(self.S_group[g][k]), self.cfg.var_floor)
                    out[m] = fa.loglik(R[m], Mg, self.L_group[g][k], psi)
                else:
                    assert self.S_pool is not None
                    out[m] = fa.loglik_full(R[m], Mg, self.S_pool[k])
                continue
            Sg = self.S_group[g][k] if g in self.S_group else self.S[k]
            vd = np.maximum(np.diag(Sg), self.cfg.var_floor)
            Mg = np.ones((int(m.sum()), R.shape[1]), bool) if M is None else M[m]
            R0 = np.where(Mg, R[m], 0.0)
            out[m] = -0.5 * (Mg @ (np.log(2 * np.pi) + np.log(vd)) + (R0**2) @ (1.0 / vd))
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
        A, pi = self._trans(bt)
        logA = np.log(A + 1e-300)

        la = np.full((S, Tm, K), -np.inf)
        la[:, 0, :] = np.log(pi + 1e-300) + logB[:, 0, :]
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

        Returns flat posteriors (T_total, K), summed xi, total LL, the
        summed first-frame posteriors for pi, and {condition: (xi, p0)}
        (key None when batches carry no condition).
        """
        gamma = np.zeros((len(ss.X), self.K))
        xi = np.zeros((self.K, self.K))
        p0 = np.zeros(self.K)
        ll = 0.0
        by_cond: dict = {}
        for bt in batches:
            g, x, ll_b = self._fb_batch(self._gather(logB_flat, bt), bt)
            m = bt["valid"]
            gamma[bt["idx"][m]] = g[m]
            xi += x
            g0 = g[:, 0, :].sum(0)
            p0 += g0
            ll += ll_b
            c = bt.get("cond")
            xc, pc = by_cond.get(c, (np.zeros((self.K, self.K)), np.zeros(self.K)))
            by_cond[c] = (xc + x, pc + g0)
        return gamma, xi, p0, ll, by_cond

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

    def _init(self, ss: SessionSet, rng: np.random.Generator, M: np.ndarray | None = None) -> None:
        X, Y = ss.X, ss.Y
        P, D = X.shape[1], Y.shape[1]
        if M is None:
            Xb = np.column_stack([X, np.ones(len(X))])
            W0, b0 = self._ridge_solve(Xb.T @ Xb, Xb.T @ Y, P, self.cfg.ridge)
        else:
            W0, b0 = self._wls(ss, M, np.arange(len(X)), np.ones(len(X)), self.cfg.ridge)
        R = Y - (X @ W0.T + b0)
        sd = R.std(0) if M is None else np.nanstd(R, 0)
        self.W = np.stack(
            [W0 * (1.0 + 0.15 * rng.standard_normal(W0.shape)) for _ in range(self.K)]
        )
        self.b = np.stack([b0 + 0.15 * rng.standard_normal(D) * sd for _ in range(self.K)])
        if self.cfg.covariance == "diag" and D > 1:
            s = np.diag(np.nanvar(R, axis=0, ddof=1))
        elif D > 1:
            s = np.atleast_2d(np.cov(R.T))
        else:
            s = np.array([[R.var() if M is None else np.nanvar(R)]])
        floor = self.cfg.var_floor * np.eye(D)
        scales = [0.5 + rng.random() for _ in range(self.K)]
        self.S = np.stack([s * c + floor for c in scales])
        A = np.full((self.K, self.K), 1.0 / max(self.K, 1))
        np.fill_diagonal(A, 0.9)
        self.A = A / A.sum(1, keepdims=True)
        self.pi = np.full(self.K, 1.0 / self.K)
        self.A_cond, self.pi_cond, self.W_cond, self.b_cond = {}, {}, {}, {}
        self.S_group = {}
        self.L_group, self.S_pool = {}, None
        if self.cfg.group_noise:
            self.S_group = {g: self.S.copy() for g in np.unique(np.asarray(ss.noise_group))}
        if self.cfg.noise_rank > 0:
            self._init_factor_noise(ss, M, R, scales)
        if self.cfg.condition_transitions or self.cfg.condition_weights:
            conds = np.unique(self._conditions(ss))
            if self.cfg.condition_transitions:
                self.A_cond = {c: self.A.copy() for c in conds}
                self.pi_cond = {c: self.pi.copy() for c in conds}
            if self.cfg.condition_weights:
                self.W_cond = {c: self.W.copy() for c in conds}
                self.b_cond = {c: self.b.copy() for c in conds}

    def _warm_start(
        self, ss: SessionSet, M: np.ndarray | None, init: dict, resid: np.ndarray | None
    ) -> None:
        """Start EM from a fitted parameter bundle instead of a random draw.

        Transitions, weights, intercepts and noise are copied. Conditions
        and noise groups of ``ss`` missing from the bundle take its pooled
        transitions / noise. With noise_rank > 0, factor noise is initialised
        (PPCA per group) from ``resid`` or, if None, from the residuals about
        the bundle's MAP state path.
        """
        src = SwitchingGLM.from_dict(init, self.cfg)
        if src.K != self.K:
            raise ValueError(f"init has K={src.K}, model has K={self.K}")
        self.A, self.pi = src.A.copy(), src.pi.copy()
        self.W, self.b, self.S = src.W.copy(), src.b.copy(), src.S.copy()
        self.W_animal = {a: [w.copy() for w in v] for a, v in src.W_animal.items()}
        self.b_animal = {a: [w.copy() for w in v] for a, v in src.b_animal.items()}
        self.W_cond, self.b_cond = {}, {}
        self.A_cond, self.pi_cond = {}, {}
        if self.cfg.condition_transitions:
            for c in np.unique(self._conditions(ss)):
                self.A_cond[c] = np.array(src.A_cond.get(c, src.A), copy=True)
                self.pi_cond[c] = np.array(src.pi_cond.get(c, src.pi), copy=True)
        self.L_group, self.S_pool, self.S_group = {}, None, {}
        if self.cfg.group_noise:
            for g in np.unique(np.asarray(ss.noise_group)):
                self.S_group[g] = np.array(src.S_group.get(g, src.S), copy=True)
        if self.cfg.noise_rank > 0:
            if resid is None:
                src.A_cond, src.pi_cond = self.A_cond, self.pi_cond
                src.S_group = self.S_group
                z = src.posteriors(ss).argmax(1)
                means = np.stack([src._state_mean(ss, k) for k in range(self.K)])
                resid = ss.Y - means[z, np.arange(len(ss.Y))]
            self._init_factor_noise(ss, M, resid, [1.0] * self.K)

    # ----------------------------------------------------------------- fit --
    def fit(  # noqa: C901
        self,
        ss,
        verbose: bool | None = None,
        init: dict | None = None,
        init_resid: np.ndarray | None = None,
    ) -> SwitchingGLM:
        """Fit by EM with cfg.n_restarts random restarts; keep the best LL.

        States are reordered by occupancy afterwards (unless observed_state),
        which fixes EM label switching. Returns self.

        ``init`` (a ``to_dict()`` bundle with the same K) replaces the random
        start of restart 0 (``_warm_start``); ``init_resid`` optionally gives
        the residuals the factor noise is initialised from.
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
        self._check_options(ss)
        M = self._mask(ss)
        batches = self._make_batches(ss)
        P, D = ss.X.shape[1], ss.Y.shape[1]
        Xb = np.column_stack([ss.X, np.ones(len(ss.X))])
        Y = ss.Y
        all_idx = np.arange(len(Y))
        animals = sorted(np.unique(ss.animal).tolist())
        idx_by_animal = {a: np.flatnonzero(ss.animal == a) for a in animals}
        self.W_animal, self.b_animal = {}, {}
        cells = (
            self._hier_cells(ss, M)
            if cfg.hier_tau is not None and cfg.covariance == "diag"
            else []
        )

        self._alpha = cfg.ridge
        if cfg.penalty == "elasticnet":
            self._alpha = self._select_alpha(ss, animals, idx_by_animal, verbose)

        best_ll, best = -np.inf, None
        for r in range(cfg.n_restarts):
            rng = np.random.default_rng(cfg.seed + 1000 * r)
            self.W_animal, self.b_animal = {}, {}
            if init is not None and r == 0:
                self._warm_start(ss, M, init, init_resid)
            else:
                self._init(ss, rng, M)
            prev, trace, converged, it, ll = -np.inf, [], False, 0, -np.inf

            for it in range(cfg.max_iter):  # noqa: B007 - read after the loop
                gamma, xi, p0, ll, by_cond = self._e_step(ss, batches, self._log_emission_flat(ss))

                posts = self._factor_posteriors(ss, M) if cfg.noise_rank > 0 else None
                if cfg.hier_tau is not None and cfg.covariance == "diag":
                    self._m_step_hier(ss, M, gamma, cells, posts)
                elif cfg.condition_weights:
                    self._m_step_condition_weights(ss, M, gamma)
                elif cfg.share_weights and M is not None:
                    self._m_step_shared_masked(ss, M, gamma)
                elif cfg.share_weights:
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
                elif M is not None:
                    for k in range(self.K):  # weights, absent outputs skipped
                        self.W[k], self.b[k] = self._wls(ss, M, all_idx, gamma[:, k], cfg.ridge)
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
                    if posts is not None:
                        self._update_factor_noise(ss, M, Rk, w, k)
                    elif cfg.covariance == "diag":
                        if M is None:
                            v = w @ Rk**2 / max(w.sum(), 1.0)
                        else:
                            v = (w @ np.where(M, Rk, 0.0) ** 2) / np.maximum(w @ M, 1.0)
                        self.S[k] = np.diag(v) + cfg.var_floor * np.eye(D)
                        if cfg.group_noise:
                            self._update_group_noise(ss, M, Rk, w, k)
                    else:
                        self.S[k] = (Rk * w[:, None]).T @ Rk / max(
                            w.sum(), 1.0
                        ) + cfg.var_floor * np.eye(D)

                A = np.maximum(xi + cfg.sticky * np.eye(self.K), 1e-12)
                self.A = A / A.sum(1, keepdims=True)
                self.pi = p0 / max(p0.sum(), 1e-12)
                if cfg.condition_transitions:
                    for c, (xc, pc) in by_cond.items():
                        Ac = np.maximum(xc + cfg.sticky * np.eye(self.K), 1e-12)
                        self.A_cond[c] = Ac / Ac.sum(1, keepdims=True)
                        self.pi_cond[c] = pc / max(pc.sum(), 1e-12)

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
                    {c: v.copy() for c, v in self.A_cond.items()},
                    {c: v.copy() for c, v in self.pi_cond.items()},
                    {c: v.copy() for c, v in self.W_cond.items()},
                    {c: v.copy() for c, v in self.b_cond.items()},
                    {g: v.copy() for g, v in self.S_group.items()},
                    {g: v.copy() for g, v in self.L_group.items()},
                    None if self.S_pool is None else self.S_pool.copy(),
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
            self.A_cond,
            self.pi_cond,
            self.W_cond,
            self.b_cond,
            self.S_group,
            self.L_group,
            self.S_pool,
        ) = best
        self.ll_ = float(best_ll)
        if not cfg.observed_state:
            # Canonical ordering by occupancy resolves EM label switching.
            # With an OBSERVED state it would scramble the correspondence
            # between the state label and its weight matrix, so state k must
            # keep meaning observed state k.
            self._order_states(ss)
        return self

    def _check_options(self, ss: SessionSet) -> None:
        """Reject option combinations the M-step does not implement."""
        cfg = self.cfg
        self._check_noise_rank(ss)
        if cfg.covariance not in ("full", "diag"):
            raise ValueError(f"covariance must be 'full' or 'diag', got {cfg.covariance!r}")
        other = (
            cfg.hier_tau is not None
            or cfg.rank is not None
            or cfg.penalty == "elasticnet"
            or cfg.observed_state
        )
        if cfg.condition_weights and (cfg.share_weights or other):
            raise ValueError(
                "condition_weights cannot be combined with share_weights, hier_tau, "
                "rank, elasticnet or observed_state"
            )
        hier_diag = cfg.hier_tau is not None and cfg.covariance == "diag"
        if hier_diag and cfg.hier_tau is not None and cfg.hier_tau <= 0:
            raise ValueError("hier_tau must be > 0")
        if cfg.group_noise:
            if not hier_diag:
                raise ValueError("group_noise needs covariance='diag' and hier_tau")
            g = getattr(ss, "noise_group", None)
            if g is None or len(g) != len(ss.X):
                raise ValueError("group_noise needs SessionSet.noise_group (one label per frame)")
        if (
            not np.isfinite(ss.Y).all()
            and other
            and not (
                hier_diag
                and cfg.rank is None
                and cfg.penalty != "elasticnet"
                and not cfg.observed_state
            )
        ):
            raise ValueError(
                "missing outputs are supported with plain ridge, share_weights and "
                "hier_tau (covariance='diag') only"
            )
        if cfg.condition_transitions or cfg.condition_weights:
            cond = self._conditions(ss)
            if len(cond) != len(ss.X):
                raise ValueError("SessionSet.condition must have one label per frame")
            for idx, _, _ in ss.sequences():
                if np.unique(cond[idx]).size != 1:
                    raise ValueError("SessionSet.condition must be constant within a sequence")

    def _check_noise_rank(self, ss: SessionSet) -> None:
        r = self.cfg.noise_rank
        if r < 0 or r >= max(ss.Y.shape[1], 1):
            raise ValueError("noise_rank must be in [0, D - 1]")
        if r > 0 and not self.cfg.group_noise:
            raise ValueError(
                "noise_rank > 0 needs group_noise (and so covariance='diag', hier_tau)"
            )

    @staticmethod
    def _hier_cells(ss: SessionSet, M: np.ndarray | None) -> list[tuple]:
        """Row sets with one animal, one noise group and one presence pattern each."""
        T, D = ss.Y.shape
        an = np.asarray(ss.animal)
        grp = np.asarray(ss.noise_group) if getattr(ss, "noise_group", None) is not None else an
        Mf = np.ones((T, D), bool) if M is None else M
        pats, pid = np.unique(Mf, axis=0, return_inverse=True)
        pid = np.asarray(pid).ravel()
        _, ai = np.unique(an, return_inverse=True)
        _, gi = np.unique(grp, return_inverse=True)
        key = (np.asarray(ai).ravel() * (gi.max() + 1) + np.asarray(gi).ravel()) * len(pats) + pid
        _, inv = np.unique(key, return_inverse=True)
        inv = np.asarray(inv).ravel()
        cells = []
        for c in range(inv.max() + 1):
            rows = np.flatnonzero(inv == c)
            cells.append((an[rows[0]], grp[rows[0]], pats[pid[rows[0]]], rows))
        return cells

    def _m_step_hier(
        self,
        ss: SessionSet,
        M: np.ndarray | None,
        gamma: np.ndarray,
        cells: list[tuple],
        posts: list | None = None,
    ) -> None:
        """Partial pooling W_a = W_group + delta_a, per output, by Schur complement.

        Per output d and state k (or summed over states under share_weights):
        each animal's frames give a centred Gram G_a and cross-product c_a
        (intercept profiled out per animal and state), weighted by each noise
        group's precision relative to the pooled variance. With ridge alpha on
        W_group and hier_tau on delta_a:

            (sum_a [G_a - G_a (G_a + tau I)^-1 G_a] + alpha I) w
                = sum_a [c_a - G_a (G_a + tau I)^-1 c_a]
            delta_a = (G_a + tau I)^-1 (c_a - G_a w)

        One Cholesky factor per animal and output; absent outputs only use
        the cells where they are present. With factor noise (``posts``, per
        state the posterior factor means), the target is y - L_g E[f].
        """
        cfg = self.cfg
        P, D, K = ss.X.shape[1], ss.Y.shape[1], self.K
        Y0 = ss.Y if M is None else np.where(M, ss.Y, 0.0)
        raw = self._hier_raw(ss, Y0, gamma, cells, posts)
        animals = sorted({c[0] for c in cells}, key=str)
        an = np.asarray(ss.animal)
        n_ak = {a: gamma[an == a].sum(0) for a in animals}  # (K,) frames per animal, state
        Wg, bg = np.zeros((K, D, P)), np.zeros((K, D))
        Wa = {a: np.zeros((K, D, P)) for a in animals}
        ba = {a: np.zeros((K, D)) for a in animals}
        states = [list(range(K))] if cfg.share_weights else [[k] for k in range(K)]
        for ks in states:
            for d in range(D):
                parts = {}
                for a in animals:
                    cs = [self._hier_centred(raw[k], a, d) for k in ks]
                    if any(c is not None for c in cs):
                        parts[a] = cs
                w, wa = self._hier_solve(parts, float(cfg.ridge), float(cfg.hier_tau or 0.0), P)
                for k in ks:
                    Wg[k, d] = w
                    for a in animals:
                        Wa[a][k, d] = wa.get(a, w)
                self._hier_intercepts(ks, d, parts, wa, n_ak, ba, bg)
        self.W, self.b = Wg, bg
        self.W_animal = {a: [Wa[a][k] for k in range(K)] for a in animals}
        self.b_animal = {a: [ba[a][k] for k in range(K)] for a in animals}

    @staticmethod
    def _hier_intercepts(
        ks: list[int], d: int, parts: dict, wa: dict, n_ak: dict, ba: dict, bg: np.ndarray
    ) -> None:
        """Fill animal and group intercepts of output d for states ``ks`` (in place).

        Animal intercepts are profiled (y mean - x mean . w_a). The group
        intercept, used for held-out animals, is their frame-weighted mean; an
        animal without this output gets the group intercept.
        """
        for a, cs in parts.items():
            for k, c in zip(ks, cs, strict=True):
                if c is not None:
                    ba[a][k, d] = c[3] - c[2] @ wa[a]
        for k in ks:
            wts = np.array([n_ak[a][k] for a in parts])
            if wts.sum() > 0:
                bg[k, d] = wts @ np.array([ba[a][k, d] for a in parts]) / wts.sum()
            for a in ba:
                if a not in parts:
                    ba[a][k, d] = bg[k, d]

    def _hier_raw(
        self,
        ss: SessionSet,
        Y0: np.ndarray,
        gamma: np.ndarray,
        cells: list[tuple],
        posts: list | None = None,
    ) -> list[list[tuple]]:
        """Responsibility-weighted sums per state and cell, with group precision weights.

        With ``posts`` (factor noise), the target of state k is y - L_g E[f | k];
        the correction is applied to the sums, so no corrected copy of Y is
        materialised. Absent outputs of a cell are never read downstream.
        """
        out = []
        for k in range(self.K):
            per = []
            for a, g, pat, rows in cells:
                w = gamma[rows, k]
                Xr = ss.X[rows]
                Xw = Xr * w[:, None]
                om = (
                    np.diag(self.S[k]) / np.diag(self.S_group[g][k])
                    if self.S_group
                    else np.ones(ss.Y.shape[1])
                )
                sy, xy = w @ Y0[rows], Xw.T @ Y0[rows]
                if posts is not None:
                    mk, Lg = posts[k][0][rows], self.L_group[g][k]
                    sy = sy - (w @ mk) @ Lg.T
                    xy = xy - (Xw.T @ mk) @ Lg.T
                per.append((a, pat, om, w.sum(), Xw.sum(0), Xw.T @ Xr, sy, xy))
            out.append(per)
        return out

    @staticmethod
    def _hier_centred(
        raw_k: list[tuple], a: Any, d: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, float] | None:
        """Centred (G, c, x_mean, y_mean) for animal a and output d, or None if absent."""
        n = sy = 0.0
        sx: np.ndarray | None = None
        xx: np.ndarray | None = None
        xy: np.ndarray | None = None
        for a2, pat, om, n_, sx_, xx_, sy_, xy_ in raw_k:
            if a2 != a or not pat[d]:
                continue
            o = om[d]
            n, sy = n + o * n_, sy + o * sy_[d]
            sx = o * sx_ if sx is None else sx + o * sx_
            xx = o * xx_ if xx is None else xx + o * xx_
            xy = o * xy_[:, d] if xy is None else xy + o * xy_[:, d]
        if sx is None or xx is None or xy is None or n <= 0:
            return None
        return xx - np.outer(sx, sx) / n, xy - sx * sy / n, sx / n, sy / n

    @staticmethod
    def _hier_solve(parts: dict, alpha: float, tau: float, P: int) -> tuple[np.ndarray, dict]:
        """Group slope and per-animal slopes from centred (G, c) summed over the parts' states."""
        from scipy.linalg import (  # type: ignore[import-untyped]
            cho_solve,
            cholesky,
            solve_triangular,
        )

        eye = np.eye(P)
        H, r, fac, Gc = alpha * eye, np.zeros(P), {}, {}
        for a, cs in parts.items():
            G = sum(c[0] for c in cs if c is not None)
            cv = sum(c[1] for c in cs if c is not None)
            L = cholesky(G + tau * eye, lower=True)
            Z = solve_triangular(L, G, lower=True)
            H = H + G - Z.T @ Z
            r = r + cv - Z.T @ solve_triangular(L, cv, lower=True)
            fac[a], Gc[a] = L, (G, cv)
        w = np.linalg.solve(H, r)
        wa = {a: w + cho_solve((fac[a], True), cv - G @ w) for a, (G, cv) in Gc.items()}
        return w, wa

    def _update_group_noise(
        self, ss: SessionSet, M: np.ndarray | None, Rk: np.ndarray, w: np.ndarray, k: int
    ) -> None:
        """Diagonal noise per noise group for state k (pooled S[k] is set by the caller)."""
        grp = np.asarray(ss.noise_group)
        D = Rk.shape[1]
        for g in self.S_group:
            m = grp == g
            R0 = Rk[m] if M is None else np.where(M[m], Rk[m], 0.0)
            pres = np.ones((int(m.sum()), D)) if M is None else M[m]
            den = w[m] @ pres
            # An output with less than one frame of weight in this group (absent
            # there, or the state barely visited) takes the pooled variance, not
            # the floor: a floor variance makes any later frame of it explode.
            pooled = np.diag(self.S[k]) - self.cfg.var_floor
            v = np.where(den >= 1.0, (w[m] @ R0**2) / np.maximum(den, 1.0), pooled)
            self.S_group[g][k] = np.diag(v) + self.cfg.var_floor * np.eye(D)

    # ------------------------------------------------------- factor noise --
    def _group_rows(self, ss: SessionSet) -> dict:
        grp = np.asarray(ss.noise_group)
        return {g: np.flatnonzero(grp == g) for g in self.L_group}

    def _init_factor_noise(
        self, ss: SessionSet, M: np.ndarray | None, R: np.ndarray, scales: list[float]
    ) -> None:
        """Per-group PPCA start from the initial ridge residuals, scaled per state like S."""
        r, D = self.cfg.noise_rank, R.shape[1]
        vf = self.cfg.var_floor
        fb = (np.diag(self.S[0]) - vf) / scales[0]  # pooled residual variance
        grp = np.asarray(ss.noise_group)
        for g in self.S_group:
            rows = np.flatnonzero(grp == g)
            L, psi = fa.init(R[rows], None if M is None else M[rows], r, vf, fb)
            self.L_group[g] = np.stack([L * np.sqrt(c) for c in scales])
            self.S_group[g] = np.stack([np.diag(psi * c) + vf * np.eye(D) for c in scales])
        self._pool_factor_noise(ss, M)

    def _factor_posteriors(self, ss: SessionSet, M: np.ndarray | None) -> list:
        """Per state: (E[f] (T, r), {group: Posterior}) under the current parameters."""
        out = []
        rows_of = self._group_rows(ss)
        for k in range(self.K):
            Rk = ss.Y - self._state_mean(ss, k)
            mk = np.zeros((len(Rk), self.cfg.noise_rank))
            pk = {}
            for g, rows in rows_of.items():
                psi = np.diag(self.S_group[g][k])
                p = fa.posterior(Rk[rows], None if M is None else M[rows], self.L_group[g][k], psi)
                mk[rows] = p.mean
                pk[g] = p
            out.append((mk, pk))
        return out

    def _update_factor_noise(
        self, ss: SessionSet, M: np.ndarray | None, Rk: np.ndarray, w: np.ndarray, k: int
    ) -> None:
        """Update loadings and unique variances per group for state k, then the pooled noise.

        Residuals use the weights just updated; up to ``noise_inner_iters``
        factor EM steps run on each group's weighted residual moments
        (``factor_noise.em_moments``), from the current (L, psi). With the
        weights and responsibilities fixed, each step cannot lower the
        expected log-likelihood, so the outer EM stays monotone.
        """
        vf, D = self.cfg.var_floor, Rk.shape[1]
        Mf = np.isfinite(ss.Y) if M is None else M
        R0 = np.where(Mf, Rk, 0.0)
        den = w @ Mf
        # Fallback for outputs a group barely has: the pooled residual
        # variance of this state (as for diagonal group noise).
        fb = np.where(den >= 1.0, (w @ R0**2) / np.maximum(den, 1.0), 1.0)
        for g, rows in self._group_rows(ss).items():
            mo = fa.moments(Rk[rows], Mf[rows], w[rows])
            psi0 = np.diag(self.S_group[g][k]) - vf
            psi0 = np.where(psi0 > 0, psi0, fb)
            L, psi, _ = fa.em_moments(
                mo, self.L_group[g][k], psi0, vf, fb, self.cfg.noise_inner_iters, 1e-10
            )
            self.L_group[g][k] = L
            self.S_group[g][k] = np.diag(psi) + vf * np.eye(D)
        self._pool_factor_noise(ss, M, k, w)

    def _pool_factor_noise(
        self, ss: SessionSet, M: np.ndarray | None, k: int | None = None, w=None
    ) -> None:
        """Pooled psi (S) and full covariance (S_pool), weighted by frames present per group."""
        D, vf = ss.Y.shape[1], self.cfg.var_floor
        Mf = np.isfinite(ss.Y) if M is None else M
        if self.S_pool is None:
            self.S_pool = np.zeros((self.K, D, D))
        ks = range(self.K) if k is None else [k]
        rows_of = self._group_rows(ss)
        for kk in ks:
            wk = np.ones(len(Mf)) if w is None else w
            num_psi, num_c, den = np.zeros(D), np.zeros((D, D)), np.zeros(D)
            for g, rows in rows_of.items():
                n = wk[rows] @ Mf[rows]  # (D,) weight present per output
                psi = np.diag(self.S_group[g][kk]) - vf
                Lg = self.L_group[g][kk]
                num_psi += n * psi
                num_c += np.sqrt(np.outer(n, n)) * (Lg @ Lg.T + np.diag(psi))
                den += n
            dd = np.maximum(den, 1e-12)
            self.S[kk] = np.diag(num_psi / dd) + vf * np.eye(D)
            self.S_pool[kk] = num_c / np.sqrt(np.outer(dd, dd)) + vf * np.eye(D)

    def _m_step_condition_weights(
        self, ss: SessionSet, M: np.ndarray | None, gamma: np.ndarray
    ) -> None:
        """Separate ridge per condition and state; W, b become frame-weighted averages."""
        cond = self._conditions(ss)
        n = {}
        for c in self.W_cond:
            idx = np.flatnonzero(cond == c)
            n[c] = idx.size
            for k in range(self.K):
                Wk, bk = self._wls(ss, M, idx, gamma[idx, k], self.cfg.ridge)
                self.W_cond[c][k], self.b_cond[c][k] = Wk, bk
        tot = max(sum(n.values()), 1)
        self.W = sum(n[c] * self.W_cond[c] for c in self.W_cond) / tot
        self.b = sum(n[c] * self.b_cond[c] for c in self.b_cond) / tot

    def _m_step_shared_masked(self, ss: SessionSet, M: np.ndarray, gamma: np.ndarray) -> None:
        """share_weights M-step when some outputs are absent on some rows."""
        P, K = ss.X.shape[1], self.K
        C = np.column_stack([ss.X, gamma]).T @ np.where(M, ss.Y, 0.0)

        def gram(r: np.ndarray) -> np.ndarray:
            Xr, gr = ss.X[r], gamma[r]
            G = np.zeros((P + K, P + K))
            G[:P, :P] = Xr.T @ Xr
            xw = Xr.T @ gr
            G[:P, P:] = xw
            G[P:, :P] = xw.T
            G[P:, P:] = np.diag(gr.sum(0))
            return G

        Reg = self.cfg.ridge * np.eye(P + K)
        Reg[P:, P:] = 0.0
        pats, groups = self._row_groups(M, np.arange(len(ss.Y)))
        beta = self._solve_by_pattern(gram, C, Reg, pats, groups)
        for k in range(K):
            self.W[k] = beta[:P].T
            self.b[k] = beta[P + k]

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
        for c in self.A_cond:
            self.A_cond[c] = self.A_cond[c][np.ix_(o, o)]
            self.pi_cond[c] = self.pi_cond[c][o]
        for c in self.W_cond:
            self.W_cond[c], self.b_cond[c] = self.W_cond[c][o], self.b_cond[c][o]
        for g in self.S_group:
            self.S_group[g] = self.S_group[g][o]
        for g in self.L_group:
            self.L_group[g] = self.L_group[g][o]
        if self.S_pool is not None:
            self.S_pool = self.S_pool[o]

    # ------------------------------------------------------------ inference
    def posteriors(self, ss) -> np.ndarray:
        """Smoothed state posteriors gamma[t, k], in original frame order.

        Uses future observations -- a fit statistic, not a prediction.
        """
        return self._e_step(ss, self._make_batches(ss), self._log_emission_flat(ss))[0]

    def posterior_occupancy(self, ss) -> np.ndarray:
        """Mean posterior probability of each state over all frames."""
        return self.posteriors(ss).mean(0)

    def log_likelihood(self, ss) -> float:
        """Total marginal log-likelihood (nats), summed over sessions."""
        return self._e_step(ss, self._make_batches(ss), self._log_emission_flat(ss))[3]

    def filtered_predict(self, ss) -> np.ndarray:
        """One-step-ahead prediction under FILTERED (causal) state beliefs.

        Smoothed posteriors see the future, so a state-conditioned R^2 built
        from them is circular. Held-out performance must use this.
        """
        logB_flat = self._log_emission_flat(ss)
        D = ss.Y.shape[1]
        mu_flat = np.stack([self._state_mean(ss, k) for k in range(self.K)], axis=1)  # (T, K, D)
        out = np.zeros(ss.Y.shape)
        for bt in self._make_batches(ss):
            A, pi = self._trans(bt)
            logA = np.log(A + 1e-300)
            logB = self._gather(logB_flat, bt)
            S, Tm = bt["S"], bt["Tm"]
            mu = np.zeros((S, Tm, self.K, D))
            m = bt["valid"]
            mu[m] = mu_flat[bt["idx"][m]]
            Yp = np.zeros((S, Tm, D))
            la = np.tile(np.log(pi + 1e-300), (S, 1))
            for t in range(Tm):
                pred = la if t == 0 else _lse(la[:, :, None] + logA[None], 1)
                p = np.exp(pred - _lse(pred, axis=1)[:, None])
                Yp[:, t, :] = np.einsum("sk,skd->sd", p, mu[:, t])
                la = pred + logB[:, t, :]
                la = la - _lse(la, axis=1)[:, None]
            out[bt["idx"][m]] = Yp[m]
        return out

    def stationary(self, cond: Any = None) -> np.ndarray:
        """Stationary state distribution: leading left eigenvector of A (of ``cond``'s A)."""
        A = self.A if cond is None else self.A_cond[cond]
        w, V = np.linalg.eig(A.T)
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
        if self.A_cond:  # each condition mixes by its own stationary distribution
            cond = self._conditions(ss)
            out = np.zeros(ss.Y.shape)
            for k in range(self.K):
                mu = self._state_mean(ss, k)
                for c in np.unique(cond):
                    m = cond == c
                    out[m] += self.stationary(c)[k] * mu[m]
            return out
        pi = self.stationary()
        out = np.zeros_like(ss.Y)
        for k in range(self.K):
            out += pi[k] * self._state_mean(ss, k)
        return out

    def viterbi(self, ss) -> np.ndarray:
        """MAP state path per frame, in original frame order."""
        logB_flat = self._log_emission_flat(ss)
        out = np.zeros(len(ss.X), int)
        for bt in self._make_batches(ss):
            A, pi = self._trans(bt)
            logA = np.log(A + 1e-300)
            logB = self._gather(logB_flat, bt)
            S, Tm, lens = bt["S"], bt["Tm"], bt["lens"]
            d = np.full((S, Tm, self.K), -np.inf)
            psi = np.zeros((S, Tm, self.K), int)
            d[:, 0, :] = np.log(pi + 1e-300) + logB[:, 0, :]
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
        n_cov = D if self.cfg.covariance == "diag" else D * (D + 1) // 2
        n_w = max(len(self.W_cond), 1)
        n_t = max(len(self.A_cond), 1)
        return K * (n_w * (P * D + D) + n_cov) + n_t * (K * (K - 1) + (K - 1))

    def expected_dwell_s(self, fs: float = 40.0, cond: Any = None) -> np.ndarray:
        """Geometric mean dwell implied by the self-transitions.

        Dwell under ~1 s is not credible given GCaMP6f kinetics; raise
        FitConfig.sticky if states flicker at the frame scale.
        """
        A = self.A if cond is None else self.A_cond[cond]
        return 1.0 / ((1.0 - np.diag(A) + 1e-12) * fs)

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
            A_cond=dict(self.A_cond),
            pi_cond=dict(self.pi_cond),
            W_cond=dict(self.W_cond),
            b_cond=dict(self.b_cond),
            S_group=dict(self.S_group),
            L_group=dict(self.L_group),
            S_pool=self.S_pool,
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
        m.A_cond = dict(d.get("A_cond", {}))
        m.pi_cond = dict(d.get("pi_cond", {}))
        m.W_cond = dict(d.get("W_cond", {}))
        m.b_cond = dict(d.get("b_cond", {}))
        m.S_group = dict(d.get("S_group", {}))
        m.L_group = dict(d.get("L_group", {}))
        m.S_pool = d.get("S_pool")
        return m
