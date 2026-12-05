sw2023 — Nonparametric Multiple-Output Stochastic Frontier Analysis
====================================================================

.. warning::

   This material documents the historical Python research implementation.
   Individual scores, intervals and the panel extension are experimental.
   The variance-ratio routine differs from Parmeter et al. (2024, section 3.1);
   its p-values lack validation for the stated null.

The research package **sw2023** implements the nonparametric stochastic frontier estimator of
Simar & Wilson (2023, *Journal of Business & Economic Statistics*) for
production technologies with multiple inputs and multiple outputs.

.. code-block:: bash

   pip install sw2023

For the newer fixed-direction Stata point workflow, see the
`repository README <https://github.com/renegade68/sw2023#stata-research-workflow>`_.

.. toctree::
   :maxdepth: 2
   :caption: User Guide

   installation
   quickstart
   methodology

.. toctree::
   :maxdepth: 2
   :caption: API Reference

   api/model
   api/panel
   api/results
   api/bootstrap
   api/visualize
   api/bandwidth

.. toctree::
   :maxdepth: 1
   :caption: More

   replication
   changelog

References
----------

Simar, L. & Wilson, P.W. (2023). Nonparametric, Stochastic Frontier Models
with Multiple Inputs and Outputs. *Journal of Business & Economic Statistics*,
41(4), 1391–1403. https://doi.org/10.1080/07350015.2022.2110882

Parmeter, C.F., Simar, L., Van Keilegom, I. & Zelenyuk, V. (2024).
Inference in the Nonparametric Stochastic Frontier Model.
*Econometric Reviews*, 43(7), 518–539.
https://doi.org/10.1080/07474938.2024.2339193
