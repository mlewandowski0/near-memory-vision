"""Readable version of the measured MNIST CNN program (Bose et al., ECCV 2020, two-layer network) on Cereals v1.

Read in this order: ``conv_plan`` (the convolution as additions), ``layout`` (the memory map), ``resident`` (what the
host writes once), ``kernels`` (the five launches), ``program`` (one inference). ``test_identity`` proves it is the
measured program; ``make_report`` writes ``build/readable/cnns/mnist/REPORT.md``.
"""
