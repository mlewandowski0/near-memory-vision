"""Shared tools for the readable Cereals workload programs (``software/<workload>/readable/``).

Each workload has a *readable* program: a plain, commented Python re-expression of the program that was measured on
the KV260, written with the public ``cereals.KernelBuilder`` API. This package gives every one of them the same four
things, so that the per-workload code can stay about the algorithm:

``trace``     reads an instruction trace of the *deployed* program (what the board ran), recorded by the C++ host
              simulator: every distinct kernel's instruction words and the order of the launches of one output.
``identity``  proves a readable program is the deployed one: kernel by kernel, word for word, and launch by launch.
``cost``      the RTL-exact Cereals v1 cycle model: cycles of every instruction, grouped into what it does.
``disasm``    turns a 32-bit instruction word into a mnemonic a reader can follow.
``figures``   the standard report figures, in one style and palette.
``report``    a small Markdown writer for the per-workload ``REPORT.md``.

Import it with ``PYTHONPATH=simulation:software/common`` from the repository root::

    from readable import trace, identity, cost, figures, report

See ``README.md`` in this directory for the conventions every readable program follows.
"""

from __future__ import annotations

__all__ = ["trace", "identity", "cost", "disasm", "figures", "report", "paths"]
