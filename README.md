# sw2023

**Research software for nonparametric multiple-input, multiple-output stochastic frontier analysis**

> [!IMPORTANT]
> This repository is at the research stage. The Stata research workflow
> provides fixed-direction point estimates and diagnostics. Independent
> checks cover specified inputs and settings. Reproduction of the
> published simulations and bank results is incomplete. The historical
> Python and Stata inference outputs are experimental.

> Simar, L., Wilson, P.W. (2023). Nonparametric, Stochastic Frontier Models
> with Multiple Inputs and Outputs. *Journal of Business & Economic Statistics*,
> 41(4), 1391–1403. https://doi.org/10.1080/07350015.2022.2110882

## Stata research workflow

Use the standalone Stata/Mata workflow for new fixed-direction point
analyses. It requires Stata 16.1 or later. `sw2023ref` returns fitted
conditional moments, the frontier coordinate, the conditional mean
directional inefficiency, and local support diagnostics.
`sw2023ref_eval` evaluates the fitted frontier and local marginal
products at specified sites. These commands provide point estimates.
They use inputs in the units supplied by the user.

From the repository root after cloning or downloading:

```stata
net install sw2023ref_workflow, from("`c(pwd)'/stata")
help sw2023ref
help sw2023ref_eval
findfile sw2023ref_workflow_example.do
do "`r(fn)'"
```

The deterministic synthetic example checks both recovery branches and
bandwidth replay. It has been run in Stata 16.1 and 19. A calculated
value can still violate fitted moment or shape restrictions. Report
the direction, scaling and bandwidths, and inspect the diagnostics.

## Historical Python and Stata code

The Python package and the older Stata files under `sw2023/stata/`
are retained for earlier scripts. The paths and options of the new
Stata commands differ from those of the earlier commands.

- The legacy variance-ratio routines `test_r3_significance` and
  `sw2023test` depart from the test of Parmeter et al. (2024, section 3.1).
  Their resamples use the unrestricted fit. Their p-values lack
  validation for the stated null.
- The legacy individual efficiency scores, bootstrap and asymptotic
  intervals have unresolved formula or coverage issues. The
  four-component panel extension is also experimental.
- Existing Python experiments and reproduction instructions are
  documented in [REPLICATION.md](REPLICATION.md). Use a separate
  Python environment for those experiments.

## Citation

If you use this package, please cite:

```bibtex
@misc{Lee2025sw2023,
  author = {Lee, Choonjoo},
  title  = {{sw2023}: Nonparametric Multiple-Output Stochastic Frontier
            Analysis in {Python}},
  year   = {2026},
  howpublished = {Research software},
  url    = {https://github.com/renegade68/sw2023}
}
```

---

## References

- Simar, L. & Wilson, P.W. (2023). Nonparametric, Stochastic Frontier Models
  with Multiple Inputs and Outputs. *Journal of Business & Economic Statistics*,
  41(4), 1391–1403.
- Parmeter, C.F., Simar, L., Van Keilegom, I. & Zelenyuk, V. (2024).
  Inference in the nonparametric stochastic frontier model.
  *Econometric Reviews*, 43(7), 518–539.
  https://doi.org/10.1080/07474938.2024.2339193
- Hafner, C.M., Manner, H. & Simar, L. (2018). The "wrong skewness" problem
  in stochastic frontier models: A new approach. *Econometric Reviews*, 37(4), 380–400.
  https://doi.org/10.1080/07474938.2016.1140284
- Jondrow, J., Lovell, C.A.K., Materov, I.S. & Schmidt, P. (1982).
  On the estimation of technical inefficiency in the stochastic frontier
  production function model. *Journal of Econometrics*, 19(2–3), 233–238.

---

## Acknowledgments and AI Assistance Disclosure

Claude (Anthropic) was used as an AI coding assistant during the preparation
of this software package, primarily to help revise the Python code, packaging
structure, documentation, and replication materials in response to journal
software-review requirements. The research design, econometric methodology,
analysis, interpretation of results, and manuscript writing remain the sole
responsibility of the author.

---

## License

GNU General Public License v3 or later (GPL-3.0-or-later).
See [LICENSE](LICENSE) for details.
