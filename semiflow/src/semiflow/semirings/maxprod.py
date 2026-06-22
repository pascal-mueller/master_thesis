from collections import Counter
from itertools import product
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

from ..semiring import Semiring
from ..utils import get_parameter_name


class MaxProductSemiring(Semiring):
    # TODO: Adapt
    def add(self, a: Tensor, b: Tensor) -> Tensor:
        return a + b

    # TODO: Adapt
    def multiply(self, a: Tensor, b: Tensor) -> Tensor:
        return a * b
     
    # TODO: Adapt
    def sum(self, a: Tensor, dims: tuple[int, ...]) -> Tensor:
        return a.sum(dims=dims)
    
    # TODO: Adapt
    def zeros(self, shape: tuple[int, ...], dtype: torch.dtype, device: torch.device) -> Tensor:
        return torch.zeros(shape, dtype=dtype, device=device)

    # TODO: Adapt
    def ones(self, shape: tuple[int, ...], dtype: torch.dtype, device: torch.device) -> Tensor:
        return torch.ones(shape, dtype=dtype, device=device)
    
    # Helper function
    def make_node_ptr(self, shape: torch.Size, node: Any) -> Any:
        if len(shape) == 0:
            return node
        return [self.make_node_ptr(shape[1:], node) for _ in range(shape[0])]
    def replace_node_ptr(self, mask: Tensor, current_ptr: Any, node: Any) -> Any:
        if mask.ndim == 0:
            return node if mask.item() else current_ptr

        return [
            self.replace_node_ptr(mask[i], current_ptr[i], node)
            for i in range(mask.shape[0])
        ]

    def make_identity_coord_map(self, tensor: Tensor) -> Tensor:
        if tensor.ndim == 0:
            return torch.empty((0,), dtype=torch.long, device=tensor.device)

        return torch.stack(
            torch.meshgrid(
                [torch.arange(size, device=tensor.device) for size in tensor.shape],
                indexing="ij",
            ),
            dim=-1,
        )
    
    # TODO: Adapt
    def accumulate_gradients(
        self,
        node: Any,
        next_fn: Any,
        output_idx: int,
        grad_input: dict[str, Any],
        input_idx: int,
    ) -> None:
        grad_input = self.detach(grad_input)
        next_state = self.node_states.get(next_fn)

        if next_state is None:
            next_state = self.init_node_state(next_fn)
            self.node_states[next_fn] = next_state


        # First incoming candidate for this node.
        # NOTE: we should in theory check if top_pos AND top_neg are None because
        # they should either both be None or neither.
        if next_state["top_pos"] is None:
            next_state["top_pos"] = grad_input["top_pos"]
            next_state["top_neg"] = grad_input["top_neg"]

            next_state["top_pos_ptr"]["node"] = self.make_node_ptr(grad_input["top_pos"].shape, node)
            next_state["top_neg_ptr"]["node"] = self.make_node_ptr(grad_input["top_neg"].shape, node)
            next_state["top_pos_ptr"]["input_idx"] = torch.full(
                grad_input["top_pos"].shape,
                input_idx,
                dtype=torch.long,
                device=grad_input["top_pos"].device,
            )
            next_state["top_neg_ptr"]["input_idx"] = torch.full(
                grad_input["top_neg"].shape,
                input_idx,
                dtype=torch.long,
                device=grad_input["top_neg"].device,
            )
            
            # next_state["top_pos_ptr"] = {
            #     "node": self.make_node_ptr(grad_input["top_pos"].shape, node),
            #     "top_pos_out_idx": None,
            #     "top_pos_in_idx": None,
            # }
            # next_state["top_neg_ptr"] = {
            #     "node": self.make_node_ptr(grad_input["top_neg"].shape, node),
            #     "top_neg_out_idx": None,
            #     "top_neg_in_idx": None,
            # }
            return

        current_top_pos = next_state["top_pos"]
        current_top_neg = next_state["top_neg"]

        candidate_top_pos = grad_input["top_pos"]
        candidate_top_neg = grad_input["top_neg"]

        pos_replace = candidate_top_pos > current_top_pos
        neg_replace = candidate_top_neg < current_top_neg

        next_state["top_pos"] = torch.where(
            pos_replace,
            candidate_top_pos,
            current_top_pos,
        )

        next_state["top_neg"] = torch.where(
            neg_replace,
            candidate_top_neg,
            current_top_neg,
        )

        next_state["top_pos_ptr"]["node"] = self.replace_node_ptr(
            pos_replace,
            next_state["top_pos_ptr"]["node"],
            node,
        )
        next_state["top_pos_ptr"]["input_idx"] = torch.where(
            pos_replace,
            torch.full(
                pos_replace.shape,
                input_idx,
                dtype=torch.long,
                device=pos_replace.device,
            ),
            next_state["top_pos_ptr"]["input_idx"],
        )

        next_state["top_neg_ptr"]["node"] = self.replace_node_ptr(
            neg_replace,
            next_state["top_neg_ptr"]["node"],
            node,
        )
        next_state["top_neg_ptr"]["input_idx"] = torch.where(
            neg_replace,
            torch.full(
                neg_replace.shape,
                input_idx,
                dtype=torch.long,
                device=neg_replace.device,
            ),
            next_state["top_neg_ptr"]["input_idx"],
        )

    def init_loss_state(self, loss_tensor: Tensor) -> None:
        self.node_states = {
            # TODO: I think loss_tensor might be the top pos ptr but not sure yet about what to use as the ptr
            loss_tensor.grad_fn: {
                "top_pos": self.ones(loss_tensor.shape, loss_tensor.dtype, loss_tensor.device),
                "top_pos_ptr": {
                    "node": None,
                    "input_idx": None,
                    "top_pos_forward_out_idx": None,
                    # "top_pos_in_idx":   None
                },
                "top_neg": self.ones(loss_tensor.shape, loss_tensor.dtype, loss_tensor.device),
                "top_neg_ptr": {
                    "node": None,
                    "input_idx": None,
                    "top_neg_forward_out_idx": None,
                    # "top_neg_in_idx":   None
                }
            }
        }

    # TODO: Adapt
    def init_node_state(self, node: Any) -> dict[str, Any]:
        return {
                "top_pos": None,
                "top_pos_ptr": {
                    "node": None,
                    "input_idx": None,
                    "top_pos_forward_out_idx": None,
                    # "top_pos_in_idx":   None
                },
                "top_neg": None,
                "top_neg_ptr": {
                    "node": None,
                    "input_idx": None,
                    "top_neg_forward_out_idx": None,
                    # "top_neg_in_idx":   None
                }
            }

    # TODO: Adapt
    def compute_grad_inputs(
        self,
        node: Any,
        node_state,
    ) -> tuple[Tensor | None, ...]:
        fn_name = "_" + node.name()

        if not hasattr(self, fn_name):
            raise NotImplementedError(
                f"{fn_name} not implemented for {type(self).__name__}"
            )

        backward_fn = getattr(self, fn_name)

        return backward_fn(node, node_state)
        #return self.call_torch_backward(node, grad_output)

    # TODO: Adapt
    def write_results(self, results_dir: str | Path) -> None:
        return None

    
    # torch.add computes out_i = input_i + alpha * other_i.
    # Local derivatives are 1 for input and alpha for other, so backward
    # returns grad_output_i * 1 and grad_output_i * alpha.
    def _AddBackward0(
        self,
        node: Any,
        node_state
    ) -> list[dict[str, Any] | None]:
        v_k_top_pos = node_state.get("top_pos")
        v_k_top_neg = node_state.get("top_neg")

        grad_inputs = []
        node_state["top_pos_ptr"]["top_pos_forward_out_idx"] = []
        node_state["top_neg_ptr"]["top_neg_forward_out_idx"] = []

        input_next_fn = node.next_functions[0][0]

        if input_next_fn is None:
            grad_inputs.append(None)
            node_state["top_pos_ptr"]["top_pos_forward_out_idx"].append(None)
            node_state["top_neg_ptr"]["top_neg_forward_out_idx"].append(None)
        else:
            input_dvkdvj = torch.ones_like(v_k_top_pos)
            input_geq_zero = input_dvkdvj >= 0

            input_top_pos = torch.where(
                input_geq_zero,
                v_k_top_pos * input_dvkdvj,
                v_k_top_neg * input_dvkdvj,
            )

            input_top_neg = torch.where(
                input_geq_zero,
                v_k_top_neg * input_dvkdvj,
                v_k_top_pos * input_dvkdvj,
            )


            # torch.add: out = input + alpha * other, so input_i maps to out_i.
            input_out_coords = self.make_identity_coord_map(input_top_pos)
            node_state["top_pos_ptr"]["top_pos_forward_out_idx"].append(
                input_out_coords
            )
            node_state["top_neg_ptr"]["top_neg_forward_out_idx"].append(
                input_out_coords
            )

            # node_state["top_pos_ptr"]["top_pos_in_idx"] = torch.ones_like(v_k_top_pos)
            # node_state["top_pos_ptr"]["top_pos_out_idx"] = torch.ones_like(v_k_top_pos)
            # node_state["top_neg_ptr"]["top_neg_in_idx"] = torch.ones_like(v_k_top_neg)
            # node_state["top_neg_ptr"]["top_neg_out_idx"] = torch.ones_like(v_k_top_neg)

            grad_inputs.append({
                "top_pos": input_top_pos,
                "top_pos_ptr": {
                    "node": None,
                    "top_pos_forward_out_idx": None,
                    #"top_pos_in_idx":  None
                },
                "top_neg": input_top_neg,
                "top_neg_ptr": {
                    "node": None,
                    "top_neg_forward_out_idx": None,
                    #"top_neg_in_idx":  None
                },
            })

        other_next_fn = node.next_functions[1][0]

        if other_next_fn is None:
            grad_inputs.append(None)
            node_state["top_pos_ptr"]["top_pos_forward_out_idx"].append(None)
            node_state["top_neg_ptr"]["top_neg_forward_out_idx"].append(None)
        else:
            print(f"Alpha: {node._saved_alpha}")
            other_dvkdvj = torch.ones_like(v_k_top_pos) * node._saved_alpha
            other_geq_zero = other_dvkdvj >= 0

            other_top_pos = torch.where(
                other_geq_zero,
                v_k_top_pos * other_dvkdvj,
                v_k_top_neg * other_dvkdvj,
            )

            other_top_neg = torch.where(
                other_geq_zero,
                v_k_top_neg * other_dvkdvj,
                v_k_top_pos * other_dvkdvj,
            )

            # torch.add: out = input + alpha * other, so other_i maps to out_i.
            other_out_coords = self.make_identity_coord_map(other_top_pos)
            node_state["top_pos_ptr"]["top_pos_forward_out_idx"].append(
                other_out_coords
            )
            node_state["top_neg_ptr"]["top_neg_forward_out_idx"].append(
                other_out_coords
            )

            # # write top pos index stuff to current node state
            # # return
            # node_state["top_pos_ptr"]["top_pos_in_idx"] = torch.ones_like(v_k_top_pos)
            # node_state["top_pos_ptr"]["top_pos_out_idx"] = torch.ones_like(v_k_top_pos)
            # node_state["top_neg_ptr"]["top_neg_in_idx"] = torch.ones_like(v_k_top_neg)
            # node_state["top_neg_ptr"]["top_neg_out_idx"] = torch.ones_like(v_k_top_neg)

            grad_inputs.append({
                "top_pos": other_top_pos,
                "top_pos_ptr": {
                    "node": None,
                    "top_pos_forward_out_idx": None,
                    # "top_pos_in_idx":  None
                },
                "top_neg": other_top_neg,
                "top_neg_ptr": {
                    "node": None,
                    "top_neg_forward_out_idx": None,
                    # "top_neg_in_idx":  None
                },
            })

        return grad_inputs

    def _MmBackward0(
        self,
        node: Any,
        node_state,
    ) -> list[dict[str, Any] | None]:
        v_k_top_pos = node_state.get("top_pos")
        v_k_top_neg = node_state.get("top_neg")

        saved_self = self.detach(node._saved_self)
        saved_mat2 = self.detach(node._saved_mat2)

        grad_inputs = []
        node_state["top_pos_ptr"]["top_pos_forward_out_idx"] = []
        node_state["top_neg_ptr"]["top_neg_forward_out_idx"] = []

        # self: out[i, j] depends on self[i, k] through mat2[k, j].
        self_next_fn = node.next_functions[0][0]
        if self_next_fn is None:
            grad_inputs.append(None)
            node_state["top_pos_ptr"]["top_pos_forward_out_idx"].append(None)
            node_state["top_neg_ptr"]["top_neg_forward_out_idx"].append(None)
        else:
            self_dvkdvj = saved_mat2
            self_geq_zero = self_dvkdvj >= 0

            self_top_pos_candidates = torch.where(
                self_geq_zero.unsqueeze(0),
                v_k_top_pos.unsqueeze(1) * self_dvkdvj.unsqueeze(0),
                v_k_top_neg.unsqueeze(1) * self_dvkdvj.unsqueeze(0),
            )

            self_top_neg_candidates = torch.where(
                self_geq_zero.unsqueeze(0),
                v_k_top_neg.unsqueeze(1) * self_dvkdvj.unsqueeze(0),
                v_k_top_pos.unsqueeze(1) * self_dvkdvj.unsqueeze(0),
            )

            self_top_pos, self_top_pos_forward_out_idx = torch.max(
                self_top_pos_candidates,
                dim=2,
            )
            self_top_neg, self_top_neg_forward_out_idx = torch.min(
                self_top_neg_candidates,
                dim=2,
            )

            # For out = self @ mat2, self[b, i] maps to winning out[b, o].
            self_row_idx = torch.arange(
                self_top_pos.shape[0],
                device=self_top_pos.device,
            ).unsqueeze(1).expand_as(self_top_pos_forward_out_idx)
            self_top_pos_out_coords = torch.stack(
                (self_row_idx, self_top_pos_forward_out_idx),
                dim=-1,
            )
            self_top_neg_out_coords = torch.stack(
                (self_row_idx, self_top_neg_forward_out_idx),
                dim=-1,
            )

            node_state["top_pos_ptr"]["top_pos_forward_out_idx"].append(
                self_top_pos_out_coords
            )
            node_state["top_neg_ptr"]["top_neg_forward_out_idx"].append(
                self_top_neg_out_coords
            )

            grad_inputs.append({
                "top_pos": self_top_pos,
                "top_pos_ptr": {
                    "node": None,
                    "top_pos_forward_out_idx": None,
                },
                "top_neg": self_top_neg,
                "top_neg_ptr": {
                    "node": None,
                    "top_neg_forward_out_idx": None,
                },
            })

        # mat2: out[i, j] depends on mat2[k, j] through self[i, k].
        mat2_next_fn = node.next_functions[1][0]
        if mat2_next_fn is None:
            grad_inputs.append(None)
            node_state["top_pos_ptr"]["top_pos_forward_out_idx"].append(None)
            node_state["top_neg_ptr"]["top_neg_forward_out_idx"].append(None)
        else:
            mat2_dvkdvj = saved_self
            mat2_geq_zero = mat2_dvkdvj >= 0

            mat2_top_pos_candidates = torch.where(
                mat2_geq_zero.unsqueeze(2),
                v_k_top_pos.unsqueeze(1) * mat2_dvkdvj.unsqueeze(2),
                v_k_top_neg.unsqueeze(1) * mat2_dvkdvj.unsqueeze(2),
            )

            mat2_top_neg_candidates = torch.where(
                mat2_geq_zero.unsqueeze(2),
                v_k_top_neg.unsqueeze(1) * mat2_dvkdvj.unsqueeze(2),
                v_k_top_pos.unsqueeze(1) * mat2_dvkdvj.unsqueeze(2),
            )

            mat2_top_pos, mat2_top_pos_forward_out_idx = torch.max(
                mat2_top_pos_candidates,
                dim=0,
            )
            mat2_top_neg, mat2_top_neg_forward_out_idx = torch.min(
                mat2_top_neg_candidates,
                dim=0,
            )

            # For out = self @ mat2, mat2[i, o] maps to winning out[b, o].
            mat2_col_idx = torch.arange(
                mat2_top_pos.shape[1],
                device=mat2_top_pos.device,
            ).unsqueeze(0).expand_as(mat2_top_pos_forward_out_idx)
            mat2_top_pos_out_coords = torch.stack(
                (mat2_top_pos_forward_out_idx, mat2_col_idx),
                dim=-1,
            )
            mat2_top_neg_out_coords = torch.stack(
                (mat2_top_neg_forward_out_idx, mat2_col_idx),
                dim=-1,
            )

            node_state["top_pos_ptr"]["top_pos_forward_out_idx"].append(
                mat2_top_pos_out_coords
            )
            node_state["top_neg_ptr"]["top_neg_forward_out_idx"].append(
                mat2_top_neg_out_coords
            )

            grad_inputs.append({
                "top_pos": mat2_top_pos,
                "top_pos_ptr": {
                    "node": None,
                    "top_pos_forward_out_idx": None,
                },
                "top_neg": mat2_top_neg,
                "top_neg_ptr": {
                    "node": None,
                    "top_neg_forward_out_idx": None,
                },
            })

        return grad_inputs

    def _AddmmBackward0(
        self,
        node: Any,
        node_state,
    ) -> list[dict[str, Any] | None]:
        v_k_top_pos = node_state.get("top_pos")
        v_k_top_neg = node_state.get("top_neg")

        saved_mat1 = self.detach(node._saved_mat1)
        saved_mat2 = self.detach(node._saved_mat2)
        alpha = node._saved_alpha
        beta = node._saved_beta

        grad_inputs = []
        node_state["top_pos_ptr"]["top_pos_forward_out_idx"] = []
        node_state["top_neg_ptr"]["top_neg_forward_out_idx"] = []

        # input: out = beta * input + ...
        input_next_fn, input_output_idx = node.next_functions[0]
        if input_next_fn is None:
            grad_inputs.append(None)
            node_state["top_pos_ptr"]["top_pos_forward_out_idx"].append(None)
            node_state["top_neg_ptr"]["top_neg_forward_out_idx"].append(None)
        else:
            input_shape = None
            if hasattr(input_next_fn, "variable"):
                input_shape = input_next_fn.variable.shape
            elif hasattr(input_next_fn, "_input_metadata"):
                input_shape = torch.Size(input_next_fn._input_metadata[input_output_idx].shape)

            input_dvkdvj = torch.ones_like(v_k_top_pos) * beta
            input_geq_zero = input_dvkdvj >= 0

            input_top_pos = torch.where(
                input_geq_zero,
                v_k_top_pos * input_dvkdvj,
                v_k_top_neg * input_dvkdvj,
            )

            input_top_neg = torch.where(
                input_geq_zero,
                v_k_top_neg * input_dvkdvj,
                v_k_top_pos * input_dvkdvj,
            )

            input_top_pos_forward_out_idx = torch.zeros_like(
                input_top_pos,
                dtype=torch.long,
            )
            input_top_neg_forward_out_idx = torch.zeros_like(
                input_top_neg,
                dtype=torch.long,
            )
            input_top_pos_out_coords = self.make_identity_coord_map(input_top_pos)
            input_top_neg_out_coords = self.make_identity_coord_map(input_top_neg)

            if input_shape is not None and input_shape != v_k_top_pos.shape:
                if (
                    len(input_shape) == 1
                    and v_k_top_pos.dim() == 2
                    and input_shape[0] == v_k_top_pos.shape[1]
                ):
                    input_top_pos, input_top_pos_forward_out_idx = torch.max(
                        input_top_pos,
                        dim=0,
                    )
                    input_top_neg, input_top_neg_forward_out_idx = torch.min(
                        input_top_neg,
                        dim=0,
                    )
                    # Bias input[o] is broadcast, so it maps to winning out[b, o].
                    input_col_idx = torch.arange(
                        input_top_pos.shape[0],
                        device=input_top_pos.device,
                    )
                    input_top_pos_out_coords = torch.stack(
                        (input_top_pos_forward_out_idx, input_col_idx),
                        dim=-1,
                    )
                    input_top_neg_out_coords = torch.stack(
                        (input_top_neg_forward_out_idx, input_col_idx),
                        dim=-1,
                    )
                else:
                    breakpoint()

            node_state["top_pos_ptr"]["top_pos_forward_out_idx"].append(
                input_top_pos_out_coords
            )
            node_state["top_neg_ptr"]["top_neg_forward_out_idx"].append(
                input_top_neg_out_coords
            )

            grad_inputs.append({
                "top_pos": input_top_pos,
                "top_pos_ptr": {
                    "node": None,
                    "top_pos_forward_out_idx": None,
                },
                "top_neg": input_top_neg,
                "top_neg_ptr": {
                    "node": None,
                    "top_neg_forward_out_idx": None,
                },
            })

        # mat1: out[i, j] depends on mat1[i, k] through alpha * mat2[k, j].
        mat1_next_fn = node.next_functions[1][0]
        if mat1_next_fn is None:
            grad_inputs.append(None)
            node_state["top_pos_ptr"]["top_pos_forward_out_idx"].append(None)
            node_state["top_neg_ptr"]["top_neg_forward_out_idx"].append(None)
        else:
            mat1_dvkdvj = alpha * saved_mat2
            mat1_geq_zero = mat1_dvkdvj >= 0

            mat1_top_pos_candidates = torch.where(
                mat1_geq_zero.unsqueeze(0),
                v_k_top_pos.unsqueeze(1) * mat1_dvkdvj.unsqueeze(0),
                v_k_top_neg.unsqueeze(1) * mat1_dvkdvj.unsqueeze(0),
            )

            mat1_top_neg_candidates = torch.where(
                mat1_geq_zero.unsqueeze(0),
                v_k_top_neg.unsqueeze(1) * mat1_dvkdvj.unsqueeze(0),
                v_k_top_pos.unsqueeze(1) * mat1_dvkdvj.unsqueeze(0),
            )

            mat1_top_pos, mat1_top_pos_forward_out_idx = torch.max(
                mat1_top_pos_candidates,
                dim=2,
            )
            mat1_top_neg, mat1_top_neg_forward_out_idx = torch.min(
                mat1_top_neg_candidates,
                dim=2,
            )

            # For out = input + mat1 @ mat2, mat1[b, i] maps to winning out[b, o].
            mat1_row_idx = torch.arange(
                mat1_top_pos.shape[0],
                device=mat1_top_pos.device,
            ).unsqueeze(1).expand_as(mat1_top_pos_forward_out_idx)
            mat1_top_pos_out_coords = torch.stack(
                (mat1_row_idx, mat1_top_pos_forward_out_idx),
                dim=-1,
            )
            mat1_top_neg_out_coords = torch.stack(
                (mat1_row_idx, mat1_top_neg_forward_out_idx),
                dim=-1,
            )

            node_state["top_pos_ptr"]["top_pos_forward_out_idx"].append(
                mat1_top_pos_out_coords
            )
            node_state["top_neg_ptr"]["top_neg_forward_out_idx"].append(
                mat1_top_neg_out_coords
            )

            grad_inputs.append({
                "top_pos": mat1_top_pos,
                "top_pos_ptr": {
                    "node": None,
                    "top_pos_forward_out_idx": None,
                },
                "top_neg": mat1_top_neg,
                "top_neg_ptr": {
                    "node": None,
                    "top_neg_forward_out_idx": None,
                },
            })

        # mat2: out[i, j] depends on mat2[k, j] through alpha * mat1[i, k].
        mat2_next_fn = node.next_functions[2][0]
        if mat2_next_fn is None:
            grad_inputs.append(None)
            node_state["top_pos_ptr"]["top_pos_forward_out_idx"].append(None)
            node_state["top_neg_ptr"]["top_neg_forward_out_idx"].append(None)
        else:
            mat2_dvkdvj = alpha * saved_mat1
            mat2_geq_zero = mat2_dvkdvj >= 0

            mat2_top_pos_candidates = torch.where(
                mat2_geq_zero.unsqueeze(2),
                v_k_top_pos.unsqueeze(1) * mat2_dvkdvj.unsqueeze(2),
                v_k_top_neg.unsqueeze(1) * mat2_dvkdvj.unsqueeze(2),
            )

            mat2_top_neg_candidates = torch.where(
                mat2_geq_zero.unsqueeze(2),
                v_k_top_neg.unsqueeze(1) * mat2_dvkdvj.unsqueeze(2),
                v_k_top_pos.unsqueeze(1) * mat2_dvkdvj.unsqueeze(2),
            )

            mat2_top_pos, mat2_top_pos_forward_out_idx = torch.max(
                mat2_top_pos_candidates,
                dim=0,
            )
            mat2_top_neg, mat2_top_neg_forward_out_idx = torch.min(
                mat2_top_neg_candidates,
                dim=0,
            )

            # For out = input + mat1 @ mat2, mat2[i, o] maps to winning out[b, o].
            mat2_col_idx = torch.arange(
                mat2_top_pos.shape[1],
                device=mat2_top_pos.device,
            ).unsqueeze(0).expand_as(mat2_top_pos_forward_out_idx)
            mat2_top_pos_out_coords = torch.stack(
                (mat2_top_pos_forward_out_idx, mat2_col_idx),
                dim=-1,
            )
            mat2_top_neg_out_coords = torch.stack(
                (mat2_top_neg_forward_out_idx, mat2_col_idx),
                dim=-1,
            )

            node_state["top_pos_ptr"]["top_pos_forward_out_idx"].append(
                mat2_top_pos_out_coords
            )
            node_state["top_neg_ptr"]["top_neg_forward_out_idx"].append(
                mat2_top_neg_out_coords
            )

            grad_inputs.append({
                "top_pos": mat2_top_pos,
                "top_pos_ptr": {
                    "node": None,
                    "top_pos_forward_out_idx": None,
                },
                "top_neg": mat2_top_neg,
                "top_neg_ptr": {
                    "node": None,
                    "top_neg_forward_out_idx": None,
                },
            })

        return grad_inputs

    def _BinaryCrossEntropyBackward0(
        self,
        node: Any,
        node_state,
    ) -> list[dict[str, Any] | None]:
        v_k_top_pos = node_state.get("top_pos")
        v_k_top_neg = node_state.get("top_neg")

        prediction = self.detach(node._saved_self)
        target = self.detach(node._saved_target)
        weight = self.detach(node._saved_weight)
        reduction = node._saved_reduction
        eps = 1e-12

        if reduction != 1:
            raise NotImplementedError(
                "MaxProductSemiring only supports BinaryCrossEntropyBackward0 "
                "with reduction='mean'."
            )

        grad_inputs = []
        node_state["top_pos_ptr"]["top_pos_forward_out_idx"] = []
        node_state["top_neg_ptr"]["top_neg_forward_out_idx"] = []

        input_next_fn = node.next_functions[0][0]
        if input_next_fn is None:
            grad_inputs.append(None)
            node_state["top_pos_ptr"]["top_pos_forward_out_idx"].append(None)
            node_state["top_neg_ptr"]["top_neg_forward_out_idx"].append(None)
        else:
            input_dvkdvj = (prediction - target) / (
                prediction * (1.0 - prediction)
            ).clamp(min=eps)
            if weight is not None:
                input_dvkdvj = input_dvkdvj * weight
            if reduction == 1:
                input_dvkdvj = input_dvkdvj / prediction.numel()

            input_geq_zero = input_dvkdvj >= 0

            input_top_pos = torch.where(
                input_geq_zero,
                v_k_top_pos * input_dvkdvj,
                v_k_top_neg * input_dvkdvj,
            )

            input_top_neg = torch.where(
                input_geq_zero,
                v_k_top_neg * input_dvkdvj,
                v_k_top_pos * input_dvkdvj,
            )

            # BCE(mean) maps every input_i to the scalar loss output coordinate ().
            input_out_coords = torch.empty(
                (*input_top_pos.shape, 0),
                dtype=torch.long,
                device=input_top_pos.device,
            )
            node_state["top_pos_ptr"]["top_pos_forward_out_idx"].append(
                input_out_coords
            )
            node_state["top_neg_ptr"]["top_neg_forward_out_idx"].append(
                input_out_coords
            )

            grad_inputs.append({
                "top_pos": input_top_pos,
                "top_pos_ptr": {
                    "node": None,
                    "top_pos_forward_out_idx": None,
                },
                "top_neg": input_top_neg,
                "top_neg_ptr": {
                    "node": None,
                    "top_neg_forward_out_idx": None,
                },
            })

        target_next_fn = node.next_functions[1][0]
        if target_next_fn is None:
            grad_inputs.append(None)
            node_state["top_pos_ptr"]["top_pos_forward_out_idx"].append(None)
            node_state["top_neg_ptr"]["top_neg_forward_out_idx"].append(None)
        else:
            target_dvkdvj = torch.log((1.0 - prediction).clamp(min=eps)) - torch.log(
                prediction.clamp(min=eps)
            )
            if weight is not None:
                target_dvkdvj = target_dvkdvj * weight
            if reduction == 1:
                target_dvkdvj = target_dvkdvj / prediction.numel()

            target_geq_zero = target_dvkdvj >= 0

            target_top_pos = torch.where(
                target_geq_zero,
                v_k_top_pos * target_dvkdvj,
                v_k_top_neg * target_dvkdvj,
            )

            target_top_neg = torch.where(
                target_geq_zero,
                v_k_top_neg * target_dvkdvj,
                v_k_top_pos * target_dvkdvj,
            )

            # BCE(mean) maps every target_i to the scalar loss output coordinate ().
            target_out_coords = torch.empty(
                (*target_top_pos.shape, 0),
                dtype=torch.long,
                device=target_top_pos.device,
            )
            node_state["top_pos_ptr"]["top_pos_forward_out_idx"].append(
                target_out_coords
            )
            node_state["top_neg_ptr"]["top_neg_forward_out_idx"].append(
                target_out_coords
            )

            grad_inputs.append({
                "top_pos": target_top_pos,
                "top_pos_ptr": {
                    "node": None,
                    "top_pos_forward_out_idx": None,
                },
                "top_neg": target_top_neg,
                "top_neg_ptr": {
                    "node": None,
                    "top_neg_forward_out_idx": None,
                },
            })

        return grad_inputs

    def _SigmoidBackward0(
        self,
        node: Any,
        node_state,
    ) -> list[dict[str, Any] | None]:
        v_k_top_pos = node_state.get("top_pos")
        v_k_top_neg = node_state.get("top_neg")

        grad_inputs = []
        node_state["top_pos_ptr"]["top_pos_forward_out_idx"] = []
        node_state["top_neg_ptr"]["top_neg_forward_out_idx"] = []

        input_next_fn = node.next_functions[0][0]

        if input_next_fn is None:
            grad_inputs.append(None)
            node_state["top_pos_ptr"]["top_pos_forward_out_idx"].append(None)
            node_state["top_neg_ptr"]["top_neg_forward_out_idx"].append(None)
        else:
            sigmoid_output = self.detach(node._saved_result)
            input_dvkdvj = sigmoid_output * (1.0 - sigmoid_output)
            input_geq_zero = input_dvkdvj >= 0

            input_top_pos = torch.where(
                input_geq_zero,
                v_k_top_pos * input_dvkdvj,
                v_k_top_neg * input_dvkdvj,
            )

            input_top_neg = torch.where(
                input_geq_zero,
                v_k_top_neg * input_dvkdvj,
                v_k_top_pos * input_dvkdvj,
            )

            # tanh is elementwise: out_i = tanh(input_i), so input_i maps to out_i.
            input_out_coords = self.make_identity_coord_map(input_top_pos)
            node_state["top_pos_ptr"]["top_pos_forward_out_idx"].append(
                input_out_coords
            )
            node_state["top_neg_ptr"]["top_neg_forward_out_idx"].append(
                input_out_coords
            )

            grad_inputs.append({
                "top_pos": input_top_pos,
                "top_pos_ptr": {
                    "node": None,
                    "top_pos_forward_out_idx": None,
                },
                "top_neg": input_top_neg,
                "top_neg_ptr": {
                    "node": None,
                    "top_neg_forward_out_idx": None,
                },
            })

        return grad_inputs

    def _TBackward0(
        self,
        node: Any,
        node_state,
    ) -> list[dict[str, Any] | None]:
        v_k_top_pos = node_state.get("top_pos")
        v_k_top_neg = node_state.get("top_neg")

        grad_inputs = []
        node_state["top_pos_ptr"]["top_pos_forward_out_idx"] = []
        node_state["top_neg_ptr"]["top_neg_forward_out_idx"] = []

        input_next_fn = node.next_functions[0][0]

        if input_next_fn is None:
            grad_inputs.append(None)
            node_state["top_pos_ptr"]["top_pos_forward_out_idx"].append(None)
            node_state["top_neg_ptr"]["top_neg_forward_out_idx"].append(None)
        else:
            input_top_pos = v_k_top_pos.transpose(-2, -1)
            input_top_neg = v_k_top_neg.transpose(-2, -1)

            input_coords = torch.stack(
            torch.meshgrid(
                    [
                        torch.arange(size, device=input_top_pos.device)
                        for size in input_top_pos.shape
                    ],
                    indexing="ij",
                ),
                dim=-1,
            )

            transpose_output_coords = input_coords.clone()
            transpose_output_coords[..., -2] = input_coords[..., -1]
            transpose_output_coords[..., -1] = input_coords[..., -2]

            node_state["top_pos_ptr"]["top_pos_forward_out_idx"].append(
                transpose_output_coords
            )
            node_state["top_neg_ptr"]["top_neg_forward_out_idx"].append(
                transpose_output_coords
)

            grad_inputs.append({
                "top_pos": input_top_pos,
                "top_pos_ptr": {
                    "node": None,
                    "top_pos_forward_out_idx": None,
                },
                "top_neg": input_top_neg,
                "top_neg_ptr": {
                    "node": None,
                    "top_neg_forward_out_idx": None,
                },
            })

        return grad_inputs

    def _TanhBackward0(
        self,
        node: Any,
        node_state,
    ) -> list[dict[str, Any] | None]:
        v_k_top_pos = node_state.get("top_pos")
        v_k_top_neg = node_state.get("top_neg")

        grad_inputs = []
        node_state["top_pos_ptr"]["top_pos_forward_out_idx"] = []
        node_state["top_neg_ptr"]["top_neg_forward_out_idx"] = []

        input_next_fn = node.next_functions[0][0]

        if input_next_fn is None:
            grad_inputs.append(None)
            node_state["top_pos_ptr"]["top_pos_forward_out_idx"].append(None)
            node_state["top_neg_ptr"]["top_neg_forward_out_idx"].append(None)
        else:
            tanh_output = self.detach(node._saved_result)
            input_dvkdvj = 1.0 - (tanh_output * tanh_output)
            input_geq_zero = input_dvkdvj >= 0

            input_top_pos = torch.where(
                input_geq_zero,
                v_k_top_pos * input_dvkdvj,
                v_k_top_neg * input_dvkdvj,
            )

            input_top_neg = torch.where(
                input_geq_zero,
                v_k_top_neg * input_dvkdvj,
                v_k_top_pos * input_dvkdvj,
            )

            # tanh is elementwise: out_i = tanh(input_i), so input_i maps to out_i.
            input_out_coords = self.make_identity_coord_map(input_top_pos)
            node_state["top_pos_ptr"]["top_pos_forward_out_idx"].append(
                input_out_coords
            )
            node_state["top_neg_ptr"]["top_neg_forward_out_idx"].append(
                input_out_coords
            )

            grad_inputs.append({
                "top_pos": input_top_pos,
                "top_pos_ptr": {
                    "node": None,
                    "top_pos_forward_out_idx": None,
                },
                "top_neg": input_top_neg,
                "top_neg_ptr": {
                    "node": None,
                    "top_neg_forward_out_idx": None,
                },
            })

        return grad_inputs

    def reconstruct_path(
        self,
        start_node: Any,
        element_idx: tuple[int, ...] | int | None = (),
        kind: str = "pos",
        print_path: bool = True,
        return_coords: bool = False,
    ) -> list[Any] | list[tuple[Any, tuple[int, ...]]]:
        # Get node reference for start_node
        node = next(n for n in self.node_states if type(n).__name__ == "AccumulateGrad" and getattr(n, "variable", None) is start_node)
        node_state = self.node_states[node]

        path: list[Any] = [node]
        coords: list[tuple[int, ...]] = [element_idx] if return_coords else []

        # Get list of nodes for
        input_coord_map = element_idx
        input_idx = 0
        while node_state["top_pos_ptr"]["node"] is not None:
            # Get output coord_map
            output_coord_map = node_state["top_pos_ptr"]["top_pos_forward_out_idx"]
            if isinstance(output_coord_map, list):
                output_coord_map = output_coord_map[input_idx]
            for idx in input_coord_map:
                output_coord_map = output_coord_map[idx]

            # Select next node
            next_node = node_state["top_pos_ptr"]["node"]
            next_input_idx = node_state["top_pos_ptr"]["input_idx"]
            for idx in output_coord_map:
                next_node = next_node[idx]
                next_input_idx = next_input_idx[idx]
            
            
            print(" > ", next_node)
            path.append(next_node)
            if return_coords:
                coords.append(tuple(int(x) for x in output_coord_map.tolist()))
            input_idx = int(next_input_idx.item())
            node_state = self.node_states[next_node]
            input_coord_map = output_coord_map 

        if return_coords:
            return list(zip(path, coords))
        return path

    def reconstruct_all_paths(
        self,
        model: Any | None = None,
        kind: str = "pos",
        print_histogram: bool = True,
    ) -> tuple[list[list[Any]], list[float], list[str | None]]:
        paths = []
        top_pos_values = []
        names = []
        # 1. Get all AccumulateGrad nodes
        accumulate_grad_nodes = []
        for node in self.node_states:
            if type(node).__name__ == "AccumulateGrad" and hasattr(node, "variable"):
                accumulate_grad_nodes.append(node)
        
        # 2. Call reconstruct_path for each AccumulateGrad node and do paths.append(path)
        for accumulate_grad_node in accumulate_grad_nodes:
            variable = accumulate_grad_node.variable
            name = get_parameter_name(model, variable) if model is not None else None
            top_pos = self.node_states[accumulate_grad_node]["top_pos"]

            # scalar variables
            if variable.ndim == 0:
                raise NotImplementedError("Scalar variable path reconstruction is not implemented.")
                continue
            
            print(accumulate_grad_node)
            for element_idx in product(*[range(size) for size in variable.shape]):
                print(" > ", element_idx)
                path = self.reconstruct_path(variable, element_idx=element_idx, kind=kind)
                paths.append(path)
                top_pos_values.append(float(top_pos[element_idx].detach().item()))
                names.append(name)
        
        return paths, top_pos_values, names
        
