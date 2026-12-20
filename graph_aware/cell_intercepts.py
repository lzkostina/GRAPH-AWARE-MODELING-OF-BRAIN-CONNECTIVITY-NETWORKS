"""Graph-aware models with subject x cell random intercepts (as in KKL).

For observation n of subject m = m(n) and edge e in cell c:

    y_{n,e} = x_n' alpha_c + eta_e + z_n' gamma + u_{m,c} + eps_{n,e}
    u_{m,c} ~ N(0, d_c)  independent across subjects and cells
    eps_{n,.} ~ N(0, V),  V diagonal or block-diagonal by cell

compared with one shared b_m ~ N(0, d) in graph_aware.models. A subject's
deviation can now differ by cell, and its size d_c is estimated per cell.

EM. Given the other parameters the E-step splits into independent per-cell
problems: with w_c = 1' V_c^{-1} 1 and T_m the subject's number of observations,

    s2_{mc} = 1 / (1/d_c + T_m w_c)
    u_{mc}  = s2_{mc} * sum_{n in m} 1' V_c^{-1} r_{nc}       (posterior mean)
    d_c     = mean_m (u_{mc}^2 + s2_{mc})                     (M-step)

and alpha, eta, gamma, V are updated as in graph_aware.models with u_{mc}
subtracted on cell c's edges (V gets s2_{mc} 11' added, as b_var before).

Inference. At convergence alpha_c is the GLS estimate of a random-intercept
model for the precision-weighted cell average ybar_{nc} = 1'V_c^{-1}(y_{nc} -
eta_c - z_n'gamma) / w_c, whose covariance within subject is I/w_c + d_c 11'.
Model-based SEs are its exact GLS covariance; "clustered" (default) is the
subject sandwich of the same estimator. Both use the weights the estimates
use (V_c^{-1} 1), unlike GraphAwareBlockVEM's SEs, which use 1/v_e. gamma,
eta and the variance parameters are treated as known.
"""
import warnings

import numpy as np

from .inference import adjust_pvalues, z_to_pvals
from .models import GraphAwareBlockVEM, GraphAwareRandomInterceptEM


class _CellInterceptMixin:

    # ── helpers ──────────────────────────────────────────────────────

    def _is_block(self):
        return isinstance(self, GraphAwareBlockVEM)

    def _offset(self):
        if self.has_global and self.gamma is not None:
            return self.Z_global @ self.gamma
        return np.zeros(self.N_obs)

    def _quad_cell(self, c, r):
        if self._is_block():
            return ((r @ self._Vc_inv[c]) * r).sum(axis=1)
        return (r ** 2) @ (1.0 / self.V_diag[self.edges_per_cell[c]])

    def _logdet_cell(self, c):
        if self._is_block():
            return self._Vc_logdet[c]
        return float(np.log(self.V_diag[self.edges_per_cell[c]]).sum())

    def _per_subject(self, A):
        """Row sums of A (N, ...) by subject -> (M, ...)."""
        out = np.zeros((self.N_subjects,) + A.shape[1:])
        np.add.at(out, self.subject_id, A)
        return out

    # ── initialization ───────────────────────────────────────────────

    def initialize(self):
        super().initialize()
        cm = np.empty((self.N_obs, self.C))
        for c, eidx in enumerate(self.edges_per_cell):
            cm[:, c] = self.Y[:, eidx].mean(axis=1)
        self.d = np.array([self._initial_d(cm[:, c]) for c in range(self.C)])
        self.b_mean = np.zeros((self.N_subjects, self.C))
        self.b_var = np.zeros((self.N_subjects, self.C))
        if self.verbose:
            print(f"  d_c init    : [{self.d.min():.2e}, {self.d.max():.2e}] "
                  f"(median {np.median(self.d):.2e})")

    # ── E-step and variance M-step ───────────────────────────────────

    def e_step(self):
        off = self._offset()
        L = np.empty((self.N_obs, self.C))
        wv = np.empty(self.C)
        for c, eidx in enumerate(self.edges_per_cell):
            w, ws = self._cell_weights(c, eidx)
            r = self.Y[:, eidx] - off[:, None] - (self.X @ self.alpha[c])[:, None] - self.eta[eidx][None, :]
            L[:, c], wv[c] = r @ w, ws
        S = self._per_subject(L)
        self.b_var = 1.0 / (1.0 / self.d[None, :] + self.T_subj[:, None] * wv[None, :])
        self.b_mean = self.b_var * S

    def _update_d(self):
        self.d = np.maximum((self.b_mean ** 2 + self.b_var).mean(axis=0), 1e-12)

    def _update_gamma(self):
        if not self.has_global:
            return
        s = np.zeros(self.N_obs)
        w_tot = 0.0
        for c, eidx in enumerate(self.edges_per_cell):
            w, ws = self._cell_weights(c, eidx)
            r = self.Y[:, eidx] - (self.X @ self.alpha[c])[:, None] - self.eta[eidx][None, :]
            s += r @ w - self.b_mean[self.subject_id, c] * ws
            w_tot += ws
        Z = self.Z_global
        self.gamma = np.linalg.pinv(w_tot * (Z.T @ Z)) @ (Z.T @ s)

    def _update_alpha_eta(self):
        off = self._offset()
        alpha_new = np.zeros((self.C, self.p))
        eta_new = np.zeros(self.E)
        has_slopes = self.p > 1
        if has_slopes:
            X1 = self.X[:, 1:]
            X1_mean = X1.mean(axis=0)
            X1c = X1 - X1_mean
            XtX1_inv = np.linalg.pinv(X1c.T @ X1c)
        for c, eidx in enumerate(self.edges_per_cell):
            w, w_sum = self._cell_weights(c, eidx)
            Y_c = self.Y[:, eidx] - (off + self.b_mean[self.subject_id, c])[:, None]
            Y_c_mean = Y_c.mean(axis=0)
            if has_slopes:
                ybar_c = (Y_c - Y_c_mean) @ w / w_sum
                slopes = XtX1_inv @ (X1c.T @ ybar_c)
                edge_int = Y_c_mean - X1_mean @ slopes
            else:
                slopes, edge_int = np.zeros(0), Y_c_mean.copy()
            a0 = float(w @ edge_int) / w_sum
            alpha_new[c, 0], alpha_new[c, 1:] = a0, slopes
            eta_new[eidx] = edge_int - a0
        self.alpha, self.eta = alpha_new, eta_new

    def _update_V(self):
        off = self._offset()
        V_diag_new = np.empty(self.E)
        blocks = []
        lams = np.zeros(self.C)
        for c, eidx in enumerate(self.edges_per_cell):
            n = len(eidx)
            u = self.b_mean[self.subject_id, c]
            s2 = self.b_var[self.subject_id, c]
            r = self.Y[:, eidx] - (off + u)[:, None] - (self.X @ self.alpha[c])[:, None] - self.eta[eidx][None, :]
            if self._is_block():
                Vb = (r.T @ r) / self.N_obs + s2.mean()
                Vb, lams[c] = self._shrink_block(Vb, r, c)
                Vb += 1e-8 * np.eye(n)
                blocks.append(Vb)
                V_diag_new[eidx] = np.diag(Vb)
            else:
                V_diag_new[eidx] = np.mean(r ** 2 + s2[:, None], axis=0)
        self.V_diag = np.maximum(V_diag_new, 1e-8)
        if self._is_block():
            self.V_blocks = blocks
            self.v_shrink_lambda = lams
            self._precompute_block_quantities()

    # ── log-likelihood ───────────────────────────────────────────────

    def _marginal_ll(self, Y_adj, X, subj_idx, M, return_by_subject=False, offset=None):
        """Exact marginal LL: per subject and cell, I (x) V_c + d_c 11' (rank one)."""
        if np.any(~np.isfinite(self.d)) or np.any(self.d <= 0):
            return -np.inf
        T = np.bincount(subj_idx, minlength=M).astype(float)
        ll = np.zeros(M)
        for c, eidx in enumerate(self.edges_per_cell):
            w, ws = self._cell_weights(c, eidx)
            r = Y_adj[:, eidx] - (X @ self.alpha[c])[:, None] - self.eta[eidx][None, :]
            if offset is not None:
                r = r - offset[:, None]
            q = np.bincount(subj_idx, weights=self._quad_cell(c, r), minlength=M)
            b = np.bincount(subj_idx, weights=r @ w, minlength=M)
            kappa = 1.0 + self.d[c] * T * ws
            ll += -0.5 * (T * len(eidx) * np.log(2 * np.pi) + T * self._logdet_cell(c)
                          + np.log(kappa) + q - (self.d[c] / kappa) * b ** 2)
        return ll if return_by_subject else float(ll.sum())

    def compute_log_likelihood(self):
        return self._marginal_ll(self.Y, self.X, self.subject_id, self.N_subjects, offset=self._offset())

    # ── inference ────────────────────────────────────────────────────

    def _cell_se(self, se_type):
        """GLS SEs for alpha_c from the weighted cell average (see module docstring)."""
        off = self._offset()
        X, sid = self.X, self.subject_id
        sx = self._per_subject(X)                                   # (M, p)
        XtX = X.T @ X
        T = self.T_subj
        se = np.empty((self.C, self.p))
        self._alpha_cov = []
        for c, eidx in enumerate(self.edges_per_cell):
            w, ws = self._cell_weights(c, eidx)
            ybar = (self.Y[:, eidx] - off[:, None] - self.eta[eidx][None, :]) @ w / ws
            r = ybar - X @ self.alpha[c]
            k = self.d[c] * ws / (1.0 + T * self.d[c] * ws)          # (M,)
            A = ws * (XtX - (sx * k[:, None]).T @ sx)
            A_inv = np.linalg.pinv(A)
            if se_type == "model":
                var = A_inv
            else:
                xr = self._per_subject(X * r[:, None])               # (M, p)
                rs = np.bincount(sid, weights=r, minlength=self.N_subjects)
                u = ws * (xr - sx * (k * rs)[:, None])
                var = A_inv @ (u.T @ u) @ A_inv
            self._alpha_cov.append(var)
            se[c] = np.sqrt(np.maximum(np.diag(var), 0.0))
        return se

    def diagnostics(self, focus="age", cell_labels=None, z_threshold=1.96,
                    adjust_method="BH", alpha=0.05, se_type="clustered", top_k=5):
        if self.alpha is None:
            raise RuntimeError("Call fit() first")
        if se_type not in ("model", "clustered"):
            raise ValueError("se_type must be 'model' or 'clustered'")
        j = self._resolve_focus_col(focus)
        name = self.covariate_names_full[j]
        n_edges = np.array([len(e) for e in self.edges_per_cell])
        avg_v = np.array([self.V_diag[e].mean() for e in self.edges_per_cell])
        alpha_se = self._cell_se(se_type)
        alpha_z = self.alpha / np.maximum(alpha_se, 1e-15)
        z = alpha_z[:, j]
        p_raw = z_to_pvals(z)
        p_adj = adjust_pvalues(p_raw, method=adjust_method)
        sig_raw, sig_adj = np.abs(z) > z_threshold, p_adj < alpha
        if self.verbose:
            print(f"\n{'=' * 60}\n{type(self).__name__}: {self.C} cells, {self.E} edges, "
                  f"{self.N_subjects} subjects, {self.N_obs} observations\n{'=' * 60}")
            print(f"  SE type = {se_type!r};  d_c median {np.median(self.d):.2e} "
                  f"[{self.d.min():.2e}, {self.d.max():.2e}];  focus = {name!r}")
            print(f"  |z| > {z_threshold:.2f}: {sig_raw.sum()} / {self.C};  "
                  f"{adjust_method} at {alpha:.2f}: {sig_adj.sum()} / {self.C}")
            for idx in np.argsort(np.abs(z))[::-1][:top_k]:
                lbl = cell_labels[idx] if cell_labels is not None else idx
                print(f"  cell {idx:3d} {str(lbl):>35s}: {name}={self.alpha[idx, j]:+.6f} "
                      f"SE={alpha_se[idx, j]:.6f} z={z[idx]:+.2f} p_adj={p_adj[idx]:.3e} "
                      f"({n_edges[idx]} edges)")
        return {
            "alpha": self.alpha, "eta": self.eta, "d": self.d, "V_diag": self.V_diag,
            "alpha_se": alpha_se, "alpha_z": alpha_z, "n_edges": n_edges, "avg_v": avg_v,
            "focus_col": j, "focus_name": name,
            "focus_alpha": self.alpha[:, j], "focus_se": alpha_se[:, j], "focus_z": z,
            "focus_p_raw": p_raw, "focus_p_adj": p_adj,
            "focus_sig_raw": sig_raw, "focus_sig_adj": sig_adj,
            "covariate_names": self.covariate_names_full,
            "adjust_method": adjust_method, "alpha_level": alpha, "se_type": se_type,
            "gamma": self.gamma, "global_covariate_names": self.global_covariate_names,
        }


class GraphAwareCellInterceptEM(_CellInterceptMixin, GraphAwareRandomInterceptEM):
    """Subject x cell random intercepts, diagonal V."""


class GraphAwareBlockVCellInterceptEM(_CellInterceptMixin, GraphAwareBlockVEM):
    """Subject x cell random intercepts, block-diagonal V (one dense block per cell)."""


MODEL_CLASSES = {
    ("diag", "subject"): GraphAwareRandomInterceptEM,
    ("blockv", "subject"): GraphAwareBlockVEM,
    ("diag", "subject_cell"): GraphAwareCellInterceptEM,
    ("blockv", "subject_cell"): GraphAwareBlockVCellInterceptEM,
}


def model_kwargs(mcfg):
    """Constructor options from a config `model:` block (v_shrink for block V)."""
    if mcfg.get("type", "blockv") == "blockv" and mcfg.get("v_shrink") not in (None, "none"):
        return {"v_shrink": mcfg["v_shrink"]}
    return {}


class UnreliableInferenceWarning(UserWarning):
    """The chosen model's standard errors are known to be unreliable."""


_ALTERNATIVE = ("For tests use scripts/cell_average_lmm.py (cell-mean LMM with site; "
                "lmm.cell_average: diag | block for cross-fitted graph-aware weights). "
                "See README, 'Which model to use'.")

INFERENCE_WARNINGS = {
    ("diag", "subject"): (
        "one random intercept per subject shared by all cells leaves subject x cell variation "
        "unmodeled; p-values are anticonservative, especially for time-invariant covariates "
        "(sex, SES, race: ~0.09 rejections at nominal 0.05 in simulation)."),
    ("blockv", "subject"): (
        "one random intercept per subject shared by all cells leaves subject x cell variation "
        "unmodeled, and the SEs are computed for 1/v_e weights while the estimates use V_c^-1 "
        "weights; p-values are not trustworthy (in either direction)."),
    ("blockv", "subject_cell"): (
        "V_c is estimated and inverted on the same subjects; in cells with nearly as many edges "
        "as subjects the SEs are far too small (in simulation with cells of up to 210 edges for "
        "300 observations, ~70% rejections at nominal 5%)."),
}


def inference_warning(mcfg):
    """Warning text for a config `model:` block, or None if its inference is calibrated."""
    key = (mcfg.get("type", "blockv"), mcfg.get("random_effects", "subject"))
    msg = INFERENCE_WARNINGS.get(key)
    if msg is None:
        return None
    return f"model.type={key[0]}, random_effects={key[1]}: {msg} {_ALTERNATIVE}"


def model_class(mcfg, warn=True):
    """Model class from a config `model:` block (type, random_effects). Warns
    (UnreliableInferenceWarning) for models whose p-values are not calibrated;
    estimates and likelihoods (e.g. for cross-validation) are unaffected."""
    key = (mcfg.get("type", "blockv"), mcfg.get("random_effects", "subject"))
    if key not in MODEL_CLASSES:
        raise ValueError(f"model.type / model.random_effects {key} not one of {list(MODEL_CLASSES)}")
    msg = inference_warning(mcfg)
    if warn and msg:
        warnings.warn(msg, UnreliableInferenceWarning, stacklevel=2)
    return MODEL_CLASSES[key]
