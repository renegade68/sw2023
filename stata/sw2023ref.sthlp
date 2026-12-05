{smcl}
{title:sw2023ref 0.3.1 — independent fixed-H / LOO SW2023 reference}

{p 4 4 2}
{cmd:sw2023ref} {it:outputs} {ifin}, {cmd:inputs(}{it:inputs}{cmd:)}
{cmd:fixeddirection(}{it:numbers}{cmd:)}
{cmd:bandwidths(}{it:matrix}{cmd:)} or {cmd:bwselect(loo)}
[{cmd:multipliers(}{it:numlist}{cmd:)}]
[{cmd:basis(}{it:matrix}{cmd:)} {cmd:method(svkz|hms)} {cmd:generate(}{it:prefix}{cmd:)}]

{p 4 4 2}
Research reference, independently implemented from SW2023, not authors' code.
R15 project reference: fixed-H and LOO support s=p+q-1 in 1..5.
Continuous coordinates only, Stata 16.1. The previous 0.2.0 source is preserved separately.
No categorical kernels, confidence intervals, or individual inefficiency predictions.

{title:Fixed bandwidths and geometry}
{p 4 4 2}
For fixed-H estimation, bandwidths() is 3 by s, rows r1/r2/r3, columns in rotated Z order.
All entries must be positive and finite. Each row is used in a separate Gaussian
product-kernel local-linear regression, evaluated at the estimation observations.
For s=1..5, alternatively specify bwselect(loo), described below.
R9/R10 validate numerical fixed-H and LOO calculations through s=5. R12 tests
16 high-dimensional F.1 conditions with 64 replicates each, with zero failed fits.
This limited evidence is not full paper replication or a general stability guarantee.
Direction is in input-then-output order, input entries nonpositive, output entries
nonnegative; nonunit nonzero directions are allowed. The optional square basis
must be orthonormal with normalized direction in its last row. Otherwise a
deterministic, twice-orthogonalized Gram-Schmidt basis is constructed.
Product kernels depend on this basis; arbitrary rotation invariance is not promised.

{title:Estimation and numerical policy}
{p 4 4 2}
Residual = (U-r1)/norm(d). r2 and r3 regress residual squared/cubed on Z.
Default method(svkz) uses SW2023 equations (3.9)-(3.12).
method(hms) uses the supplement B positive-r3 recovery with constants
0.016741474 and 0.14471441. Negative estimated noise variance is truncated to zero.
QR solves the weighted local-linear system without ridge or fallback.
With fixed H, a local singular-value ratio below 1e-10 aborts the whole fit
before output variables are created. In LOO, it rejects that candidate;
the whole fit fails if a stage has no supported candidate. This threshold and the minimum sample size s+2 are
independent numerical choices, not documented author settings.
Effective sample size is descriptive; no improved-track fold or neff>=8 rule is imported.
if/in and complete-case selection apply to inputs and outputs. No further
observations are dropped to repair a local regression.

{title:Outputs}
{p 4 4 2}
Default prefix ref_: r1 r2 r3 sigma_eta mu_eta sigma_noise phi wrong_skew zero_noise.
All are double, missing outside the estimation sample. wrong_skew marks r3>0;
zero_noise marks the truncated noise variance equal to zero.
phi and r1 are in rotated U units; mu_eta and sigma_eta are scalar-direction
distance units. phi=r1+norm(d)*mu_eta. sigma_noise is a standard deviation.
These are conditional functions, not each observation's latent inefficiency.
Existing output names are rejected. Failed fits do not create these outputs.

{title:Returns}
{p 4 4 2}
r(N), r(s), r(direction_norm), r(bandwidths), r(rotation), r(diagnostics)
(rows r1/r2/r3, columns min_neff/min_singular_ratio), r(method),
r(criterion)=fixed_bandwidth, r(inference_status)=unavailable,
r(result_scope)=research_point_estimates, r(implementation).

{title:Example: one input and one output}
{p 4 4 2}
Install this package from its extracted directory in a fresh Stata session.
Use {help sw2023ref_eval} to replay the point specification and evaluate local slopes.
{p 4 4 2}{cmd:matrix H=(0.5 \ 0.7 \ 0.9)}
{p 4 4 2}{cmd:sw2023ref y, inputs(x) fixeddirection(-1 1) bandwidths(H)}

{p 4 4 2}
This reference does not reproduce Table F.1 automatically. Full table replication,
coordinate-wise bandwidth optimization, bank application and inference are separate stages.

{title:Independent finite-grid LOO selection}
{p 4 4 2}
Specify exactly one of bandwidths(H) or bwselect(loo). Neither is implicit.
For bwselect(loo), h0_j=sample SD(Z_j)*n^(-1/(s+4)), using complete-case n and
sample SD with divisor n-1. Thus s=1/2/3/4/5 use exponents 1/5, 1/6, 1/7, 1/8, 1/9.
The order is source-aligned; the SD scaling and optimizer settings are independent choices.
The default 21 multipliers are 10^(-1+2*k/20), k=0..20 (0.1 through 10).
Use multipliers() for 1..101 positive, finite, strictly increasing candidates.
Each stage selects its own scalar c and uses H=c*h0. This is not coordinate-wise
vector optimization or a reconstruction of the authors' unpublished MC optimizer.
There is no extra global-linear or 1e6 candidate. Inspect lower/upper flags.

{p 4 4 2}
Each candidate is evaluated by literal observation deletion and mean squared LOO
prediction error. All full and LOO local regressions must meet the rank threshold.
Unsupported candidates retain a missing score and supported=0. Diagnostic minima
for rejected candidates cover only fits evaluated before the first failure.
If all candidates fail, the entire estimation fails. No folds or neff floor are used.
Exact score ties choose the first candidate. Selected full-sample r1 supplies
residuals for r2/r3 CV; r1 is not refitted inside each moment-regression LOO deletion.
This is a sequential plug-in procedure, not nested CV.

{title:Additional LOO returns}
{p 4 4 2}
r(h0), r(bandwidth_exponent), r(selection) (rows r1/r2/r3; index, multiplier,
lower, upper, eligible), r(cv_r1), r(cv_r2), r(cv_r3) (multiplier, cv, supported,
full_ratio, loo_ratio, full_neff, loo_neff). r(criterion)=loo_scalar_grid and
r(bandwidth_scope)=independent_bounded_grid_not_author_optimizer.
The fixed-H path does not return these LOO matrices.

{p 4 4 2}{cmd:sw2023ref y, inputs(x) fixeddirection(-1 1) bwselect(loo)}
{p 4 4 2}{cmd:matrix list r(selection)}
{p 4 4 2}
Use a fresh Stata process after updating source; this avoids a previous Mata version
remaining in memory. Point-estimation CV does not supply the undersmoothing and
other conditions required for the paper's centered inference.

{title:Portable example and evidence}
{p 4 4 2}{cmd:findfile sw2023ref_workflow_example.do}
{p 4 4 2}{cmd:do "`r(fn)'"}
{p 4 4 2}
The included two-input, two-output fixture tests both recovery branches,
point estimates and local polynomial slopes at the same fixed bandwidths,
and an illustrative comparison of shapes at a fixed target. The example
preserves the current observations. Save important stored results before running.
Validation on synthetic fixtures concerns the calculations under stated settings.
Reproduction of the published simulation tables and bank application is separate.

{title:Version compatibility}
{p 4 4 2}
Version0.3.1 checks the loaded Mata API marker before estimation. A legacy core
without a marker, or a marker different from0.3.1, returns r(499) without generating
output variables. It does not clear or overwrite an existing Mata namespace.
Save your work, restart Stata and install matching ado/Mata files. A fresh
process with the new ado but a legacy Mata file is also rejected with r(499).
Ordinary numerical unsupported fits still use r(3498). Missing files and malformed
Mata compilation retain their ordinary errors; they are not automatically repaired.
{p 4 4 2}
Successful calls additionally return r(implementation_version) and r(mata_api_version),
both0.3.1. Existing data and output variables are protected on version rejection;
r() itself is cleared as before. The guard applies only when the new ado is executed.
It does not verify every function body or hot-swap old sessions. Restart after updates.
