from collections.abc import Mapping
from dataclasses import dataclass
from typing import Protocol

import numpy.typing as npt

from firefly.dtypes import DType
from firefly.ir.model import Array, Graph


class BackendError(RuntimeError):
    pass


class BackendCapabilityError(BackendError):
    pass


class BackendExecutionError(BackendError):
    pass


@dataclass(frozen=True, slots=True)
class BackendCapabilities:
    operators: frozenset[str]
    dtypes: frozenset[DType]
    devices: frozenset[str]


class CompiledGraph[StorageT](Protocol):
    @property
    def graph(self) -> Graph: ...

    def run(self, inputs: Mapping[str, StorageT]) -> tuple[StorageT, ...]: ...


class Backend[StorageT](Protocol):
    @property
    def name(self) -> str: ...

    @property
    def capabilities(self) -> BackendCapabilities: ...

    @property
    def compile_count(self) -> int: ...

    def store(
        self,
        value: npt.ArrayLike,
        *,
        device: str = "cpu",
    ) -> StorageT: ...

    def compile(
        self,
        graph: Graph,
        *,
        device: str = "cpu",
    ) -> CompiledGraph[StorageT]: ...

    def execute(
        self,
        executable: CompiledGraph[StorageT],
        inputs: Mapping[str, StorageT],
    ) -> tuple[StorageT, ...]: ...

    def transfer(
        self,
        storage: StorageT,
        *,
        device: str,
    ) -> StorageT: ...

    def to_numpy(self, storage: StorageT) -> Array: ...
