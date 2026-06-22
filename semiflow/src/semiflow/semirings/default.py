from pathlib import Path
from typing import Any

import torch
from torch import Tensor

from ..semiring import Semiring


class DefaultSemiring(Semiring):
    def add(self, a: Tensor, b: Tensor) -> Tensor:
        return a + b

    def multiply(self, a: Tensor, b: Tensor) -> Tensor:
        return a * b
     
    def sum(self, a: Tensor, dims: tuple[int, ...]) -> Tensor:
        return a.sum(dims=dims)
    
    def zeros(self, shape: tuple[int, ...], dtype: torch.dtype, device: torch.device) -> Tensor:
        return torch.zeros(shape, dtype=dtype, device=device)

    def ones(self, shape: tuple[int, ...], dtype: torch.dtype, device: torch.device) -> Tensor:
        return torch.ones(shape, dtype=dtype, device=device)
    
    def accumulate_gradients(
        self,
        node: Any,
        next_fn: Any,
        output_idx: int,
        grad_input: Tensor,
    ) -> None:
        grad_input = self.detach(grad_input)
        next_state = self.node_states.get(next_fn)
        
        if next_state is None:
            next_state = self.init_node_state(next_fn)
            self.node_states[next_fn] = next_state

        grads = next_state["grads"]

        if output_idx >= len(grads):
            grads.extend([None] * (output_idx + 1 - len(grads)))

        if grads[output_idx] is None:
            grads[output_idx] = grad_input
        else:
            grads[output_idx] = self.detach(self.add(grads[output_idx], grad_input))

    # TODO: Maybe we should allow seeding of grads. This is important if we
    # start with a tensor that isn't the loss.
    def init_loss_state(self, loss_tensor: Tensor) -> None:
        self.node_states = {
            loss_tensor.grad_fn: {
                "grads": [self.ones(loss_tensor.shape, loss_tensor.dtype, loss_tensor.device), ],
            }
        }
        self.viz_states = {}

    # TODO: Is zero rly ok?
    def init_node_state(self, node: Any) -> dict[str, Any]:
        #return {"grads": self.zeros(node.shape, node.dtype, node.device)}
        # TODO: I think its bad adding an empty tuple no?
        return {"grads": []}

    def compute_grad_inputs(
        self,
        node: Any,
        grad_output: tuple[Tensor, ...],
    ) -> tuple[Tensor | None, ...]:
        return self.call_torch_backward(node, grad_output)

    def write_results(self, results_dir: str | Path) -> None:
        return None
