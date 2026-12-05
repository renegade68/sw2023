Bootstrap Functions
===================

.. warning::

   This material documents the historical Python research implementation.
   Individual scores, intervals and the panel extension are experimental.
   The variance-ratio routine differs from Parmeter et al. (2024, section 3.1);
   its p-values lack validation for the stated null.

These standalone functions are the lower-level interface; in most cases
using :meth:`SW2023Model.bootstrap` is more convenient.

.. currentmodule:: sw2023

.. autofunction:: bootstrap_sw

.. autofunction:: bootstrap_panel

.. autofunction:: test_r3_significance
