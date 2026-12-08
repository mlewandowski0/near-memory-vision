"""Public algorithm-development API for CEREALS.

The low-level, validated implementation remains in :mod:`sim`. This package
adds named registers, system-level phases, debugging, and hardware export.
"""

from sim.golden_module import ALUOps, NEWS_DIR
from sim.simulator_ir import (
    Instruction,
    InstructionKind,
    PatchCorner,
    PredicateIOOp,
    PredicateStateOp,
    Program,
    ReductionOp,
    RepeatLevel,
    Type2Op,
)

from .config import (
    CpuConfig,
    DmaCalibrationPoint,
    DmaConfig,
    FabricConfig,
    LinkConfig,
    SocConfig,
)
from .debug import Debugger, StepResult, WatchChange
from .deploy import export_kernel
from .fabric import FabricRun, FabricSimulator
from .memory import ArrayBufferProfile, AxiBurst, DmaTransferReport, model_dma_transfer
from .program import Kernel, KernelBuilder, Register
from .soc import SocReport, SocSimulator, TimelineEvent
from .timing import CycleStep, TimingReport, decode_word, model_kernel, model_words

__all__ = [
    "ALUOps",
    "ArrayBufferProfile",
    "AxiBurst",
    "CpuConfig",
    "DmaCalibrationPoint",
    "DmaConfig",
    "DmaTransferReport",
    "CycleStep",
    "Debugger",
    "FabricConfig",
    "FabricRun",
    "FabricSimulator",
    "Instruction",
    "InstructionKind",
    "Kernel",
    "KernelBuilder",
    "LinkConfig",
    "NEWS_DIR",
    "PatchCorner",
    "PredicateIOOp",
    "PredicateStateOp",
    "Program",
    "ReductionOp",
    "RepeatLevel",
    "Register",
    "SocConfig",
    "SocReport",
    "SocSimulator",
    "StepResult",
    "TimelineEvent",
    "TimingReport",
    "Type2Op",
    "WatchChange",
    "decode_word",
    "export_kernel",
    "model_kernel",
    "model_dma_transfer",
    "model_words",
]
