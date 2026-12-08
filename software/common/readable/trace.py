"""Read an instruction trace of a deployed program (format ``# cereals-itrace v1``).

The C++ host simulator writes, when run with ``CEREALS_SIM_ITRACE=<file.gz>``, one line per event
(``tools/profiling/README.md`` documents every field). A readable program only needs three of them:

``W,hash,n,w0,...``   the words of a distinct program, written once the first time it is launched;
``L,launch,hash,...`` one launch (CMD_EXECUTE ... READY) of the program with that hash, in execution order;
``D,after,kind,bytes,stage``  a host transfer (input frame, tile, read-back, data-buffer word, ...).

The dynamic ``I`` (instruction) and ``R`` (REPEAT) records are skipped here: the cycle model re-derives them from the
words (``cost.py``), and that model reproduces the recorded cycle counts exactly.
"""

from __future__ import annotations

import gzip
from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class Launch:
    """One kernel launch of the deployed run."""

    index: int            # position in the output, 0-based
    launch_id: int        # the host simulator's launch counter
    program: str          # hash of the program's words (key into DeployedRun.programs)


@dataclass(frozen=True)
class Transfer:
    """One host transfer recorded between launches."""

    after_launches: int   # number of launches of this output executed before it
    kind: str             # F input frame, T tile frame, R read-back, B data-buffer word, S reduction read, ...
    nbytes: int


@dataclass
class DeployedRun:
    """What the board ran for one output: its distinct programs and the launch order."""

    name: str
    header: str
    programs: dict[str, tuple[int, ...]]
    launches: list[Launch]
    transfers: list[Transfer] = field(default_factory=list)

    def words(self, launch: Launch | int) -> tuple[int, ...]:
        """The instruction words of one launch."""
        if isinstance(launch, int):
            launch = self.launches[launch]
        return self.programs[launch.program]

    def distinct_in_order(self) -> list[str]:
        """Program hashes in order of first launch."""
        seen: dict[str, None] = {}
        for launch in self.launches:
            seen.setdefault(launch.program, None)
        return list(seen)


def load_frozen(path: str | Path, name: str | None = None) -> DeployedRun:
    """Load deployed words frozen as JSON, for programs with no host-simulator trace (the CNNs).

    The file holds ``{"launches": [{"sha256": ..., "words": ["0c000000", ...]}, ...], ...}`` in launch order
    (``software/cnns/readable/deployed/export_deployed.py`` writes it, with the hashes it was checked against).
    """
    import json

    path = Path(path)
    record = json.loads(path.read_text())
    programs: dict[str, tuple[int, ...]] = {}
    launches: list[Launch] = []
    for i, launch in enumerate(record["launches"]):
        programs[launch["sha256"]] = tuple(int(w, 16) for w in launch["words"])
        launches.append(Launch(i, i, launch["sha256"]))
    header = f"{record.get('source', path.name)} | frozen words {path.name}"
    return DeployedRun(name or record.get("net", path.stem), header, programs, launches)


def load(path: str | Path, name: str | None = None) -> DeployedRun:
    """Parse a ``.itrace.gz`` file."""
    path = Path(path)
    programs: dict[str, tuple[int, ...]] = {}
    launches: list[Launch] = []
    transfers: list[Transfer] = []
    headers: list[str] = []
    with gzip.open(path, "rt") as f:
        for line in f:
            tag = line[0]
            if tag == "#":
                headers.append(line[1:].strip())
                continue
            if tag not in "WLD":
                continue
            parts = line.rstrip("\n").split(",")
            if tag == "W":
                count = int(parts[2])
                programs[parts[1]] = tuple(int(w, 16) for w in parts[3:3 + count])
            elif tag == "L":
                launches.append(Launch(len(launches), int(parts[1]), parts[2]))
            else:
                transfers.append(Transfer(len(launches), parts[2], int(parts[3])))
    missing = {l.program for l in launches} - programs.keys()
    if missing:
        raise ValueError(f"{path}: launches of programs with no W record: {sorted(missing)[:3]}")
    return DeployedRun(name or path.name.split(".")[0], " | ".join(headers), programs, launches, transfers)
