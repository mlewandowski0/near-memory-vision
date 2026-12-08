"""Readable version of the measured RETINE CNN program (Lepecq et al. 2023, LeNet-5-like) on Cereals v1.

Read in this order: ``layout`` (the memory map and what is alive in each launch), ``resident`` (where each layer
computes, and the weights there), ``kernels`` (the eleven launches), ``program`` (one inference). ``test_identity``
proves it is the measured program; ``make_report`` writes ``build/readable/cnns/retine/REPORT.md``.
"""
