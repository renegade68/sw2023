Quick Start
===========

.. warning::

   This material documents the historical Python research implementation.
   Individual scores, intervals and the panel extension are experimental.
   The variance-ratio routine differs from Parmeter et al. (2024, section 3.1);
   its p-values lack validation for the stated null.

Cross-Sectional Model
---------------------

Fit a 2-component SW(2023) model and inspect the results:

.. code-block:: python

   import numpy as np
   from sw2023 import SW2023Model

   # Simulated data: 200 observations, 2 inputs, 2 outputs
   rng = np.random.default_rng(42)
   X = np.abs(rng.standard_normal((200, 2)))
   Y = np.abs(rng.standard_normal((200, 2)))

   m = SW2023Model(X, Y, method='HMS', bandwidth_method='silverman')
   m.fit()

   print(m)
   print(m.efficiency_.mean())       # mean efficiency score
   print(m.sigma_eta_.mean())        # mean inefficiency std dev

Diagnostic Plots
----------------

.. code-block:: python

   import matplotlib.pyplot as plt

   m.plot_efficiency()              # efficiency distribution
   m.plot_frontier(dim=0)           # U vs Z[0] with frontier
   fig = m.plot_diagnostics()       # 2×2 diagnostic panel
   plt.show()

Panel Model (4-Component)
--------------------------

.. code-block:: python

   from sw2023 import PanelSW2023

   m_panel = PanelSW2023(X, Y, firm_id, time_id, method='HMS')
   m_panel.fit()

   print(m_panel.eff_transient_.mean())   # transient efficiency
   print(m_panel.eff_persistent_.mean())  # persistent efficiency

   # Panel diagnostic plot
   from sw2023 import plot_panel_trend
   plot_panel_trend(m_panel, time_id)
   plt.show()
