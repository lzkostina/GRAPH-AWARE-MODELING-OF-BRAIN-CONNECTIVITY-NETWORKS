# graphaware

Graph-aware random-intercept models for longitudinal functional connectivity,
extending Kim, Kessler & Levina (2023, *AOAS*) to repeated measurements.
Works with **any number of waves**. Panels can be unbalanced, so subjects may
potentially miss waves. 

For observation *n* of subject *m*, and edge *e* in system-pair cell *c*:

```
y_ne = x_n' α_c + η_e + z_n' γ + b_m + ε_ne,    b_m ~ N(0, d),   ε_n ~ N(0, V)
```

| model | V |
|---|---|
| `GraphAwareRandomInterceptEM` | diagonal |
| `GraphAwareBlockVEM` | block-diagonal, one dense block per cell |

`α_c` holds the cell-level effects (intercept, age, extra covariates). `γ` holds
covariates with one shared effect on every edge (e.g. site). Both models are
fit by EM. Inference is per cell, using subject-clustered sandwich SEs with
BH/BY/Holm correction. **These two models' p-values are not calibrated; see
*Which model to use* before testing anything.**

## Which model to use

Every model here estimates a cell's effect from a weighted average of the
cell's edges plus a random intercept per child. They differ in the weights
(equal, 1/v_e, or V_c^-1 1) and in the random intercept (one per child shared
by all cells, or one per child and cell). Calibration was checked on synthetic
data (tests/) and with the permutation null (`scripts/permutation_null.py`):

| model | config | p-values |
|---|---|---|
| **Cell-mean LMM with site** (default for tests) | `scripts/cell_average_lmm.py`, `global_categorical: [site_id_l]` | calibrated |
| Two-stage, cross-fitted diag weights | `lmm: {cell_average: diag}` | calibrated; results ≈ cell-mean LMM |
| Two-stage, cross-fitted block weights | `lmm: {cell_average: block}` | calibrated, but see below |
| Graph-aware EM, diag V, subject x cell intercepts | `model: {type: diag, random_effects: subject_cell}` | calibrated; results ≈ cell-mean LMM |
| Graph-aware EM, block V, subject x cell intercepts | `model: {type: blockv, random_effects: subject_cell}` | **anticonservative**, worst in the largest cells |
| Graph-aware EM, diag or block V, shared subject intercept (the original models) | `model: {random_effects: subject}` (default) | **not trustworthy** |

`fit_model.py` prints a warning and writes `WARNING_inference.txt` for the last
two rows; `graph_aware.model_class` raises an `UnreliableInferenceWarning`.
Their estimates and likelihoods (e.g. for cross-validation) are not affected.

Why:
- **Shared intercept.** One random intercept per child for all cells has
  no room for child x cell variation, which is the largest noise component of
  a cell average. Time-invariant covariates (sex, SES, race) get SEs that are
  too small (~9% rejections at nominal 5% in simulation). The block-V version
  also computes its SEs for 1/v_e weights while estimating with V_c^-1
  weights.
- **In-sample V_c.** With subject x cell intercepts the random effects are
  right, but V_c is estimated and inverted on the same children; in cells
  with nearly as many edges as children the weighted average looks far more
  precise than it is. Shrinkage alone does not fix this; estimating the
  weights on other children (cross-fitting, `graph_aware/weights.py`) does.
- **Block weights and heterogeneous effects.** Block weights gain precision by
  contrasting edges (many weights are negative). If every edge in a cell has
  the same effect, that is pure gain (about 2.4x the z in simulation). If edge
  effects differ, the weighted average estimates a different quantity from the
  cell's average effect, and part of the signal cancels, so block weights can
  find fewer cells than the plain cell mean. Check homogeneity with
  `scripts/cell_heterogeneity.py` before preferring block weights.

**With 3 or more waves**, children can differ in their age slopes; the
cell-mean LMM has a random intercept only, which then may give too-small SEs
for age (and age^2). Run `scripts/permutation_null.py` once on your data: a
per-test rejection rate near 0.05 means the random intercept is enough.

## Quick start

```bash
# 1. Get the code
git clone github.com:lzkostina/GRAPH-AWARE-MODELING-OF-BRAIN-CONNECTIVITY-NETWORKS.git
cd graphaware-connectivity

# 2. Create an isolated environment (recommended)
python -m venv .venv
source .venv/bin/activate

# 3. Install the package 
pip install -e ".[dev]"

# 4. Optional: check the install (~3 s)
pytest -q   
```

## Quick example (bundled synthetic data)
```bash
# Run the example. Must be run from the repo root.
python scripts/fit_model.py examples/example_config.yaml
```
examples/data/ holds a tiny fully simulated panel: 20 subjects, 3 waves (some subjects miss a wave), 
16 ROIs in 4 systems (120 edges, 10 cells). Its files have exactly the layout real data needs.
Results go to examples/results/. examples/make_example_data.py regenerates the data.

Only age (in about half the cells) and site have true effects. With about 20 subject clusters, the sandwich SEs are 
badly anticonservative, so pure-noise subject-level covariates such as g can come out "significant". 
That's expected at this size: this example shows the mechanics, not the inference.

## Out of sample validation
```bash
python scripts/cross_validate.py config.yaml       
```
This refits each model on the training folds and predicts the held-out subjects, keeping all of a subject's waves 
on the same side of the split. It uses the same model: settings as fit_model.py, interactions included.

|cv.group_by	| folds                              |
|---------------|------------------------------------|
|subject	| k folds over subjects              |
|family	| k folds over families (family_col) | 
|site	| leave-one-site-out                 |

Centering, site dummy coding and the reference site are recomputed from the training rows in every fold. 
Held-out subjects are predicted from the fixed effects only (random intercept = 0).

Outputs in <output_dir>/cv/:

* cv_summary.csv: one row per model, with pooled and mean predictive $R^2$ (against the training edge means), RMSE, 
held-out log-likelihood per observation, and the number of cells with R² > 0 (pooled, and in every fold).
* cv_folds.csv: the same metrics per fold.
* cv_cells.csv: per-cell $R^2$, RMSE and mean per-edge correlation.

models: [ols, diag, blockv]: ols is the cell-mean OLS comparator. $R^2$ and RMSE see only the mean, which is almost 
the same for all three models. Block-V vs diagonal V differ in the covariance, which only the held-out log-likelihood 
measures (not defined for OLS). Expect small  $R^2$: covariates explain little of an individual connectome.

On the bundled 20-subject example, CV only demonstrates the mechanics. With 15 covariates fit on about 40 training
observations, the models overfit:  $R^2$ is negative, and block-V's covariance blocks are close to singular, 
so its held-out log-likelihood is extremely negative. The tests run CV on a 300-subject synthetic panel, 
where block-V beats diagonal V on held-out likelihood as it should.

## Benchmarks and sensitivity analyses

These need statsmodels: pip install -e ".[lmm]".

### Cell-averaged LMM (graphaware/lmm.py, scripts/cell_average_lmm.py)

```bash
python scripts/cell_average_lmm.py config.yaml
```

For each cell, the edges are averaged with equal weights, and an ordinary LMM with a subject random intercept is fit by REML (statsmodels MixedLM). It uses the same design as the main model; site dummies get cell-specific effects here. Wald z come from the model-based SEs. Multiple testing follows inference.adjust_scope and family. With global, one BH covers all cells × covariates. Output goes to <output_dir>/cell_average_lmm/, plus lmm_fit_info.csv with the variance components and convergence per cell. lmm: {strict: false} keeps the first optimizer's fit even when it raises convergence warnings, which is faster.

The functions can also be called step by step from a notebook:

```python
from graph_aware.lmm import cell_means, build_exog, fit_all_cells, wald_table, wald_table_global
est, se, info = fit_all_cells(cell_means(Y, edges_per_cell), build_exog(X, Z_site), subject_id)
tables = wald_table_global(est, se, x_names)          # one BH over cells x all covariates
```
Within/between split of age (scripts/within_between.py)

```bash
python scripts/within_between.py config.yaml
```

```yaml
within_between:
  form: split            # split: age = within slope, age_between = between slope
                         # mundlak: age = within slope, age_between = between minus within
  interact_between: true # repeat age interactions with age_between
  lmm: true              # also run the cell-averaged LMM on the same split
```

Each subject's age is split into their person-mean age and the deviation from it, and the graph-aware model is refit. With mundlak, the z of age_between tests, per cell, whether the within and between slopes differ. Use the LMM tables for age_between. The within slope is fine from either model. 

### Two-stage graph-aware model (graph_aware/weights.py)

`lmm.cell_average: block` (or `diag`; default `equal`) replaces each cell
mean by a precision-weighted average of the cell's edges, w_c'y with
w_c proportional to V_c^-1 1, before the cell-level LMM. V_c is the
covariance of the visit-level noise (from each child's deviations from their
own mean), shrunk toward its diagonal with an intensity chosen by
cross-validation for the weights. The weights applied to a child are
estimated only from the other half of the children (`lmm.crossfit: {folds: 2,
seed: 0}`), so the LMM standard errors stay honest; the one-stage block-V EM
uses an in-sample V_c^-1 and is anticonservative in large cells. Weights do
not depend on any covariate: they are computed once (minutes for ~5,000 observations and ~87,000 edges),
saved in the cache, and used by cell_average_lmm.py, within_between.py and
permutation_null.py (outputs in `cell_average_lmm_<scheme>/`,
`permutation_null[_between]_<scheme>/`; per-cell lambda and effective
number of edges in `cell_weights.csv`).

In simulations with cells nearly as large as the number of observations, all three
summaries are close to calibrated (5-8% at nominal 5%) and block weights give
about 2.4x the z of the plain cell mean (6.1 vs 2.5; diag 3.3).

`scripts/compare_runs.py A B --names a b` compares two result folders for
every covariate both have tables for (overlap of significant cells, sign
agreement, corr(z), |z| ratio) and SE ratios by cell size. Use
`inference: {focus: all}` to write a table per covariate.

The EM block-V classes also take `model.v_shrink` (`cv`, `lw` or a number in
[0, 1]); their plug-in SEs remain optimistic in large cells unless shrinkage is
heavy, so use the two-stage model for tests.

### Subject x cell random intercepts (graph_aware/cell_intercepts.py)

`model.random_effects: subject_cell` replaces the shared subject intercept
b_m ~ N(0, d) by one intercept per subject and cell, u_mc ~ N(0, d_c), as in
KKL; works with `type: blockv` and `type: diag` in fit_model.py,
within_between.py, permutation_null.py and CV (`blockv_cell`, `diag_cell`).
The E-step splits by cell; per-cell variances go to `cell_variances.csv`.
At convergence alpha_c is the GLS fit to the V_c^-1-weighted cell average, so
SEs are exact closed forms: `inference.se_type: clustered` (default) or `model`.
Both use the weights the estimates use (the shared-intercept block-V model
builds its SEs with 1/v_e weights instead).

On synthetic data with subject x cell effects and no true effects (400 tests
each), the shared-intercept models reject sex at ~0.09 at nominal 0.05; with
subject x cell intercepts (block V) 0.065 for sex and 0.068 for age, like the
cell-mean LMM (0.060, 0.068). With diagonal V, model-based SEs are badly
anticonservative when residuals are correlated within cell; use block V or
clustered SEs.

### Permutation null for age (graph_aware/permutation.py, scripts/permutation_null.py)

```bash
python scripts/permutation_null.py config.yaml --B 3     # quick test
python scripts/permutation_null.py config.yaml           # B from the config (default 200)
```

Each permutation shuffles every child's ages among the child's own visits,
then gives each child the shuffled trajectory of another child with the same
number of visits in the same site (`permutation.within`). Shuffling between
children alone is not a null for a longitudinal age effect. Brain data and the
other covariates stay put; age interactions are rebuilt from the permuted age.
Works for any number of waves and for unbalanced panels.

Methods on cell means, run in parallel over permutations (joblib):
`lmm` (cell-averaged LMM) and `change`, the model-free referee: change scores
with HC1 SEs when every child has two visits, within-child fixed-effects OLS
with child-clustered SEs otherwise. `graph_aware_B: 20` adds graph-aware fits
on the first 20 permutations, one at a time.

```yaml
permutation:
  B: 200
  seed: 0
  methods: [lmm, change]
  within: site_id_l       # null: shuffle children across the whole sample
  n_jobs: -1
  graph_aware_B: 0
```

`mode: between` tests the between-child age slope instead (split form, as in
`within_between.py`): person-mean ages are shuffled between children with the
same number of visits within site, deviations kept, and `age_between` is
tested; output in `permutation_null_between/`. This is the null for "no
between-child age effect", not for the Mundlak contextual effect (between
slope = within slope); the contextual test's calibration is checked on
synthetic data (`tests/test_lmm.py`, `tests/test_within_between_perm.py`).

Results go to `<output_dir>/permutation_null/`. `perm_z.csv` is appended after
every permutation, so an interrupted run resumes; a larger B adds only the new
permutations. `perm_summary.csv` gives, per method, the observed count, the
null mean and maximum, P(any significant cell), the 95% null max|z| and the
number of cells significant family-wise (max-T), and the per-test rejection
rate at alpha (unadjusted; alpha under the null) with its SD across
permutations; `perm_cells_<method>.csv`
gives per-cell permutation and max-T p-values. A calibrated method has a null
mean near 0.

### Within-cell heterogeneity (graph_aware/heterogeneity.py, scripts/cell_heterogeneity.py)

```bash
python scripts/cell_heterogeneity.py config.yaml --B 500
```

Edge-level age slopes from change scores (two visits) or within-child OLS
(otherwise), on the design columns that vary within child. Per cell: a test of
the mean slope (identical to the change-score referee on the cell mean), a test
of the spread of slopes across edges (do edges change differently?), and their
Cauchy combination (`any`: does anything in the cell change?). Nulls come from
the same permutations as `permutation_null.py`, so edge correlation needs no
model; the spread test stays valid when the cell has a common age effect.
`cells.csv` also gives tau (SD of the true edge slopes) and `share_same_sign`
(share of edges whose slope has the sign of the cell mean, normal
approximation): cells near 1 change coherently, cells near 0.5 only on
average. Edge slopes go to `edges.csv.gz`. With two waves, any edge-specific
change between visits (scanner, software) is indistinguishable from age.

Comparing two result tables (scripts/compare_cells.py)

```bash
python scripts/compare_cells.py results/cells_age.csv results/cell_average_lmm/cells_age.csv --names graph_aware lmm
```
This reports the overlap of significant cells (Jaccard), sign agreement, correlations of estimates and z, and the cells significant in only one table.

## Running on your data

1. Prepare one features CSV and one connectome `.npy` per wave. In the `.npy`,
   row *i* must belong to CSV row *i*, with shape `(n, E)` and
   `E = R(R-1)/2`, flattened in `np.triu_indices(R, k=1)` order. You also need
   a parcellation CSV with one row per ROI, in connectome order, that has
   `NetworkNumber` and `Community` columns.
2. Run `cp config.example.yaml config.yaml` and edit the paths. To add a wave,
   add an entry under `waves:`.
3. `python scripts/prepare_data.py config.yaml` (once; see *Data cache* below)
4. `python scripts/fit_model.py config.yaml`

### Data cache

`prepare_data.py` reads the raw waves once and writes `cache:` (default
`cache/` next to the config). Every script with `cache:` in its config then
reads the cache instead of the raw files; without `cache:` they read the raw
files as before. Results from the cache are bitwise identical to the raw path
(`tests/test_data_cache.py`).

| file | contents |
|---|---|
| `Y_edges.npy` | (N_obs, E) float64, memory-mapped; only the graph-aware fits read it |
| `Ybar.npy` | (N_obs, C) cell means; the LMM, change scores and permutations use only this |
| `panel.csv` | subject_id, wave, raw covariates, `age_between` / `age_within` (after `min_waves`) |
| `cells.npz` | cell structure and labels |
| `manifest.json` | sizes, settings hash, input fingerprints, checksums, fingerprint |

Covariates stay raw in `panel.csv`: the model code centers them, and CV must
center on training rows only. `Y_edges` is float64 because the models compute
in float64; float32 would mean a second full copy in memory at fit time.

The cache is refused, with the reason, if the config's data settings
(`waves`, `min_waves`, `time_invariant`, column names) or the raw inputs
changed since it was built; `--overwrite` rebuilds and `--check` only checks.
It can be copied to another machine without the raw files. Every script writes
`data_manifest.json` (with the cache fingerprint) and `config_used.yaml` next
to its results.

For ~5,000 observations and ~87,000 edges the cache takes about 3.4 GB of disk and
builds in under a minute with about 0.3 GB of working memory.

From a notebook:

```python
from graph_aware.data import load_cache
D = load_cache("cache/")       # instant: Y_edges is memory-mapped
P, cs, labels = D.panel, D.cells, D.labels
Ybar = D.Ybar                  # (N_obs, C)
age_within = P.covariates["age_within"].to_numpy()
```

Interactions go under model.interactions as pairs, either [age, g] or "age:g". Each term must be age or a column listed
in extra_covariates. Products are built from the centered columns, so the age main effect is the effect at the mean 
of the other covariate. List the interaction itself under inference.focus ("age:g"), or use focus: all. 

*Multiple testing*: by default (adjust_scope: per_covariate), the correction runs over the cells of each covariate
separately. With adjust_scope: global, a single correction runs over all cells of all covariates listed in family 
(all means every cell-level covariate except the intercept), so with 120 cells and 4 covariates that's one BH 
over 480 tests. In each cells_*.csv, the p_adj/significant columns follow the chosen scope. Under global, 
the per-covariate values are kept as p_adj_within/significant_within. multiple_testing_summary.csv counts significant
cells per covariate, plus how many were lost or gained under the global correction. A pooled BH can also gain 
discoveries: many strong signals in one covariate loosen the threshold for the others. 
The outputs, results/cells_<covariate>.csv and results/fit_summary.json, hold cell-level summaries only.

From Python:

```python
import scripts as G

P = G.stack_waves([{"features": f0, "connectomes": Y0},
                   {"features": f1, "connectomes": Y1},
                   {"features": f2, "connectomes": Y2}],
                  wave_names=["baseline", "year2", "year4"],
                  time_invariant=["site_id_l", "sex"])
cs = G.build_cells_from_gordon(regions, P.Y.shape[1])
sites, names = P.dummies("site_id_l")
m = G.GraphAwareBlockVEM(Y=P.Y, age=P.centered("age"), subject_id=P.subject_id,
                         cell_id_of_edge=cs.cell_id_of_edge, edges_per_cell=cs.edges_per_cell,
                         global_covariates=sites - sites.mean(0), global_covariate_names=names).fit()
res = m.diagnostics(focus="age", cell_labels=G.cell_labels_from_gordon(regions, cs))
```

`stack_waves` checks that rows are aligned and subjects are unique within each
wave, and that every wave has the same number of edges. For each subject it
sets time-invariant columns to their value at the first observed wave (for
example, site for subjects who moved), and it drops subjects seen in fewer
than `min_waves` waves.

**Memory.** `Y` is float64 with shape `(N_obs, E)`. With 2,400 subjects × 3
waves × 87,153 edges that is about 5 GB, and the M-step makes temporary copies
of the same size, so plan for roughly 3×.

## Layout

```
graph_aware/
  data.py      shared data cache: prepare_cache / load_cache / load_data
  cells.py     parcellation → system-pair cells
  panel.py     stack any number of waves into long format
  models.py    diagonal-V and block-V EM, LL, predictive LL, diagnostics
  cv.py        folds (subject / family / site), train-only preprocessing, CV metrics
  lmm.py       cell-averaged LMM benchmark, Wald tables (per-covariate and global BH)
  ols.py       pooled cell-wise OLS, naive + clustered SE
  inference.py p-values, BH/BY/Holm
  permutation.py permutation scheme for any number of waves, change-score / within referee
  weights.py   cross-fitted cell averages (equal / diag / block weights) for the two-stage model
  cell_intercepts.py subject x cell random intercepts; model_class, inference warnings
  heterogeneity.py edge-level age slopes, within-cell mean / spread / any tests
  simulate.py  synthetic panels drawn from the block-V model
scripts/prepare_data.py     build the shared data cache (run once)
scripts/fit_model.py        config-driven fit
scripts/cross_validate.py   config-driven out-of-sample validation
scripts/cell_average_lmm.py cell-averaged LMM benchmark
scripts/within_between.py   within/between split of age
scripts/permutation_null.py permutation null for age (LMM, change scores, graph-aware)
scripts/compare_cells.py    compare two cells_*.csv tables
scripts/compare_runs.py     compare two result folders (all covariates, SE ratios by cell size)
scripts/cell_heterogeneity.py within-cell heterogeneity of the age effect
tests/                 synthetic tests (no real data)
```

## Notes 

- **Shrinkage of large blocks** triggers when `E_c > N_obs`, where `N_obs`
  counts observations, not subjects. With more waves, fewer blocks get shrunk.
- **Convergence** uses relative LL change < `tol`. The LL is of order 1e8, so
  the default `1e-6` can stop after a few iterations.
- Random intercept only. With three or more waves, random age slopes become
  identifiable but are not implemented; check calibration with
  `scripts/permutation_null.py` (see *Which model to use*).
