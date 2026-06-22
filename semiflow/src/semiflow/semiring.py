from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

class Semiring(ABC):
    batch_size: int
    device: torch.device
    dtype: torch.dtype

    
    def __init__(self) -> None:
        self.node_states: dict[Any, dict[str, Any]] = {}
        # TODO: Remove?
        #self.viz_states: dict[Any, dict[str, Any]] = {}

    @abstractmethod
    def add(self, a: Tensor, b: Tensor) -> Tensor:
        raise NotImplementedError 

    @abstractmethod
    def multiply(self, a: Tensor, b: Tensor) -> Tensor:
        raise NotImplementedError
     
    @abstractmethod
    def sum(self, a: Tensor, dims: tuple[int, ...]) -> Tensor:
        raise NotImplementedError
    
    @abstractmethod
    def zeros(self, shape: tuple[int, ...], dtype: torch.dtype, device: torch.device) -> Tensor:
        raise NotImplementedError
    
    @abstractmethod
    def ones(self, shape: tuple[int, ...], dtype: torch.dtype, device: torch.device) -> Tensor:
        raise NotImplementedError
    
    @abstractmethod
    def init_loss_state(self, loss_tensor: Tensor) -> None:
        raise NotImplementedError

    @abstractmethod
    def init_node_state(self, node: Any) -> dict[str, Any]:
        raise NotImplementedError

    @abstractmethod
    def compute_grad_inputs(
        self,
        node: Any,
        grad_output: Tensor | tuple[Tensor, ...],
    ) -> tuple[Tensor | None, ...]:
        raise NotImplementedError

    @abstractmethod
    def accumulate_gradients(
        self,
        node: Any,
        next_fn: Any,
        output_idx: int,
        grad_input: Tensor,
        input_idx: int,
    ) -> None:
        """Accumulate grad_input into next_fn's slot output_idx.
        Called by the engine for every edge during backward traversal.
        Semirings override to customize storage and tracking.
        """
        raise NotImplementedError

    # def process_edge(self, node: Any, next_fn: Any, grad_input: Tensor) -> None:
    #     raise NotImplementedError

    # @abstractmethod
    # def process_leaf(self, node: Any, grad_output: tuple[Tensor, ...]) -> None:
    #     raise NotVkImplementedError

    @abstractmethod
    def write_results(self, results_dir: str | Path) -> None:
        raise NotImplementedError

    @staticmethod
    def detach(x: Any) -> Any:
        """Recursively detaches tensors from the graph."""
        if isinstance(x, Tensor):
            return x.detach()
        
        if isinstance(x, tuple):
            return tuple(Semiring.detach(i) for i in x)

        if isinstance(x, list):
            return [Semiring.detach(i) for i in x]

        return x

    @staticmethod
    def call_torch_backward(
        node: Any,
        grad_output: Tensor | tuple[Tensor, ...],
    ) -> tuple[Tensor | None, ...]:
        print(f"Calling {node.name()}")
        # TODO: Do we even need the else case?
        if isinstance(grad_output, Tensor):
            try:
                grad_inputs = node(grad_output)
            except:
                breakpoint()
        else:
            grad_inputs = node(*grad_output)

        # if not isinstance(grad_inputs, tuple):
        #     grad_inputs = (grad_inputs,)

        return grad_inputs

    # TODO: I think we can implement this generally using the add operation
    # but need to think a bit about it.
    @staticmethod
    def aggregate_derivative(grad_input: Tensor) -> Tensor:
        raise NotImplementedError
        #return grad_input.reshape(grad_input.shape[0], -1).amax(dim=1)
