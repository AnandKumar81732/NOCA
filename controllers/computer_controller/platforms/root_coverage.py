"""Worker-local coverage information for partial accessibility scans."""

from __future__ import annotations

from dataclasses import dataclass, field

from computer_controller.contracts.base import UNSET
from computer_controller.contracts.roots import IncompleteRootProcess


@dataclass
class RootCoverage:
    incomplete_processes: list[IncompleteRootProcess] = field(default_factory=list)
    enumeration_incomplete: bool = False

    def mark_process(self, pid: int, generation: int | None = None) -> None:
        self.incomplete_processes.append(
            IncompleteRootProcess(
                pid=pid,
                process_generation=generation if generation is not None else UNSET,
            )
        )
