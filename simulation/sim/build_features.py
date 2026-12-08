"""Instructions an RTL build has removed, so the Python model rejects them instead of running them.

The single-BRAM 10 x 10 io-boost image (``hardware/rtl``, "iob60") is built
without the systolic overlay and without patch moves:

* ``systolic``   -- ``SYS.STEP`` (Type-2 sub-op 6). RTL define ``CEREALS_NO_SYSTOLIC``. ``START`` and
  ``SCALE_CLIP`` (``SYS.INIT`` / ``SYS.DRAIN``) are ordinary Type-2 operations and stay.
* ``patch_move`` -- ``PATCH.E`` and ``PATCH.HOPS`` (S_OP sub-ops ``0011`` / ``1111``). RTL define
  ``CEREALS_NO_PATCH_MOVE``.

That RTL retires such a word as a one-cycle NOP and sets the sticky REMOVED_OP status (I/O register 17). A
program that contains one is wrong for that image, so the model refuses it: encoding the instruction
(``Instruction.encode_rtl``, hence ``Program.to_words``) and executing it in the NumPy simulator raise
:class:`RemovedInstructionError`.

The removed set comes from the environment variables ``CEREALS_NO_SYSTOLIC`` and ``CEREALS_NO_PATCH_MOVE``
(the RTL test runner sets them when the RTL tree under test forces those defines), or from
:func:`build_without` / :func:`set_removed`. By default nothing is removed. ``FabricConfig`` does not select
the removed set: ``FabricConfig.cereals_v1()`` / ``deployed_kv260()`` (the deployed image, which has neither
feature) still accepts these instructions unless the variables or an override say otherwise
(``docs/algorithm_development.md``, current boundary).
The native host simulator honours the same variables (fatal under ``CEREALS_SIM_STRICT=1``).
"""

from __future__ import annotations

import os
from contextlib import contextmanager
from typing import Iterable, Iterator, Optional

FEATURE_ENV = {"systolic": "CEREALS_NO_SYSTOLIC", "patch_move": "CEREALS_NO_PATCH_MOVE"}
FEATURE_WORDS = {"systolic": "SYS.STEP (Type-2 sub-op 6)", "patch_move": "PATCH.E / PATCH.HOPS (S_OP 0011 / 1111)"}

_override: Optional[frozenset] = None


class RemovedInstructionError(ValueError):
    """The instruction does not exist in the RTL build being modelled."""


def _truthy(value: Optional[str]) -> bool:
    return value not in (None, "", "0", "false", "False")


def removed_features() -> frozenset:
    """Features removed from the modelled build (``{"systolic", "patch_move"}`` for iob60)."""
    if _override is not None:
        return _override
    return frozenset(f for f, env in FEATURE_ENV.items() if _truthy(os.getenv(env)))


def set_removed(features: Optional[Iterable[str]]) -> None:
    """Fix the removed set (``None`` returns to the environment variables)."""
    global _override
    if features is None:
        _override = None
        return
    features = frozenset(features)
    unknown = features - set(FEATURE_ENV)
    if unknown:
        raise ValueError(f"unknown build features {sorted(unknown)}; known: {sorted(FEATURE_ENV)}")
    _override = features


@contextmanager
def build_without(*features: str) -> Iterator[None]:
    """Model a build without ``features`` inside the ``with`` block."""
    global _override
    previous = _override
    set_removed(features)
    try:
        yield
    finally:
        _override = previous


def instruction_feature(kind_value: str, op_value: Optional[str]) -> Optional[str]:
    """The removable feature an instruction belongs to, by ``InstructionKind`` / ``Type2Op`` value."""
    if kind_value in ("patch_move", "patch_hops"):
        return "patch_move"
    if kind_value == "type2" and op_value == "sys_step":
        return "systolic"
    return None


def check_instruction(instr) -> None:
    """Raise :class:`RemovedInstructionError` when ``instr`` was removed from the modelled build."""
    removed = removed_features()
    if not removed:
        return
    kind = getattr(instr.kind, "value", instr.kind)
    op = getattr(instr, "op", None)
    op = getattr(op, "value", op)
    feature = instruction_feature(str(kind), None if op is None else str(op))
    if feature in removed:
        raise RemovedInstructionError(
            f"{FEATURE_WORDS[feature]} is removed from this build ({FEATURE_ENV[feature]}); "
            f"the RTL would retire it as a NOP and flag REMOVED_OP. Instruction: {instr!r}")


def word_feature(word: int, *, after_repeat_header: bool = False) -> Optional[str]:
    """The removable feature of a raw 32-bit macro word (a REPEAT stride word is never an instruction)."""
    if after_repeat_header or word == 0:
        return None
    ty = (word >> 24) & 7
    alu = (word >> 20) & 0xF
    if ty == 7 and alu == 6:
        return "systolic"
    if ty == 6 and alu in (0x3, 0xF):
        return "patch_move"
    return None
