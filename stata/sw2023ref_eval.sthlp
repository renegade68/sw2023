{smcl}
{title:sw2023ref_eval 0.1.0 -- SW2023 original coordinates and derivatives}

{p 4 4 2}
{cmd:sw2023ref_eval} outputs [if] [in], {cmd:inputs(}inputs{cmd:)}
{cmd:fixeddirection(}numlist{cmd:)} {cmd:bandwidths(}H{cmd:)}
[{cmd:basis(}R{cmd:)} {cmd:method(svkz|hms)} {cmd:generate(}prefix{cmd:)}
{cmd:at(}Z0{cmd:)}]

{p 4 4 2}
Run {help sw2023ref} first and save r(bandwidths) and r(rotation).
H has 3 rows (r1,r2,r3) and s=p+q-1 columns. R is the same fixed rotation.
All options are explicit; the command does not rely on a previous command's state.

{p 4 4 2}
Without at(), generate() creates variables for complete cases in the requested
sample (default prefix ev_). With at(), Z0 is a matrix of fixed rotated Z
coordinates, one target per row; r(estimates) is returned and generate() is
not allowed. Existing variables are not replaced.

{title:Outputs}
{p 4 4 2}
r1 r2 r3 sigma_eta mu_eta sigma_noise phi wrong_skew zero_noise reproduce
the point core at the same H. z# are rotated coordinates. frontier_w# and
average_w# invert the rotation; w order is inputs then outputs, also returned
in r(coordinate_order). Logs remain logs; no automatic exponentiation.

{p 4 4 2}
dr1_dz#, dr2_dz#, dr3_dz# are physical-coordinate local-linear polynomial
slopes. dsigma_dz#, dmu_dz#, dphi_dz# apply the moment transformation chain
rule. dmu_w# are gradients in the original coordinates. These are derivative
estimators, not finite differences of the moving smoother.

{p 4 4 2}
normal_w# is the surface normal (-gradient(phi),1)*R; jac_w#_z# is the
frontier parameterization Jacobian. mp_y#_x#=-normal_x#/normal_y#.
Near-zero denominators (relative tolerance 1e-10) produce missing ratios;
mp_undefined counts affected outputs. At exactly r3=0 the cube-root derivative
is undefined: derivative_defined=0 and derived slopes are missing.
Positive-r3 SVKZ points are locally on the truncated branch; their zero
inefficiency slope does not establish regular inference.

{p 4 4 2}
outside_bbox flags targets outside coordinatewise sample ranges; zero does
not establish convex-hull membership or good local support. No shape
constraints or causal interpretation are imposed.

{title:Stored results}
{p 4 4 2}
r(bandwidths), r(rotation), r(diagnostics), r(N), r(s), r(direction_norm),
r(method), r(variables), r(coordinate_order), r(evaluation_version).
r(estimates) and r(at) are returned for external targets only.
r(inference_status) is unavailable. The returned local slopes are point estimates.

{title:Sources}
{p 4 4 2}
Simar and Wilson (2023), JBES 41:1391-1403, Sections 2.4 and 3.1,
equations (2.26)-(2.32), (3.9)-(3.14); HMS branch in supplementary Appendix B.
Independent implementation. See {help sw2023ref} and sw2023ref_workflow_example.do.
