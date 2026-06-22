from itertools import product
from pathlib import Path
from typing import Any

import torch
import torch_semiring_einsum as tse
from torch import Tensor

from ..semiring import Semiring

_MAXPROD_BI_OI_TO_BO = tse.compile_equation("bo,io->bi")

class MaxProductSemiring(Semiring):
    def add(self, a: Tensor, b: Tensor) -> Tensor:
        return torch.maximum(a, b)

    def multiply(self, a: Tensor, b: Tensor) -> Tensor:
        return a * b

    def sum(self, a: Tensor, dims: tuple[int, ...]) -> Tensor:
        if not dims:
            return a
        return a.amax(dim=dims)

    def zeros(
        self,
        shape: tuple[int, ...],
        dtype: torch.dtype,
        device: torch.device,
    ) -> Tensor:
        return torch.zeros(shape, dtype=dtype, device=device)

    def ones(
        self,
        shape: tuple[int, ...],
        dtype: torch.dtype,
        device: torch.device,
    ) -> Tensor:
        return torch.ones(shape, dtype=dtype, device=device)

    # Required by the abstract base class. Maxprod should use sf.run_messages().
    def init_loss_state(self, loss_tensor: Tensor) -> None:
        self.node_states = {
            # TODO: Init with correct values
            loss_tensor.grad_fn: {
                "top_pos": 0,
                "top_pos_ptr": None,
                "top_neg": 0,
                "top_neg_ptr": None,
            }
        }

    def init_node_state(self, node: Any) -> dict[str, Any]:
        return self.init_empty_message_state(node)

    def compute_grad_inputs(
        self,
        node: Any,
        grad_output: Tensor | tuple[Tensor, ...],
    ) -> tuple[Tensor | None, ...]:
        raise RuntimeError(
            "MaxProductSemiring uses message propagation. Call sf.run_messages(...)."
        )

    def accumulate_gradients(
        self,
        node: Any,
        next_fn: Any,
        output_idx: int,
        grad_input: Tensor,
    ) -> None:
        raise RuntimeError(
            "MaxProductSemiring uses message propagation. Call sf.run_messages(...)."
        )

    def init_root_message_state(self, loss_tensor: Tensor) -> None:
        self.batch_size = 1
        if loss_tensor.ndim > 0:
            self.batch_size = int(loss_tensor.shape[0])

        self.device = loss_tensor.device
        self.dtype = loss_tensor.dtype
        self.node_states = {
            loss_tensor.grad_fn: {
                "messages": [
                    self._make_message(
                        top_pos=torch.ones_like(loss_tensor).detach(),
                        top_neg=torch.full_like(loss_tensor, float("inf")).detach(),
                    )
                ]
            }
        }

    def init_empty_message_state(self, node: Any) -> dict[str, Any]:
        return {"messages": []}

    def reduce_leaf_message(self, node: Any) -> None:
        state = self.node_states.get(node)
        if state is None or not state["messages"] or state["messages"][0] is None:
            return

        param = node.variable
        message = state["messages"][0]
        (
            message["top_pos"],
            message["top_pos_ptr"],
            message["top_pos_src"],
        ) = self._reduce_to_shape_with_metadata(
            message["top_pos"],
            message["top_pos_ptr"],
            message["top_pos_src"],
            param.shape,
            "pos",
        )
        (
            message["top_neg"],
            message["top_neg_ptr"],
            message["top_neg_src"],
        ) = self._reduce_to_shape_with_metadata(
            message["top_neg"],
            message["top_neg_ptr"],
            message["top_neg_src"],
            param.shape,
            "neg",
        )

    def compute_message_inputs(
        self,
        node: Any,
        messages: list[dict[str, Any] | None],
    ) -> list[dict[str, Any] | None]:
        fn_name = "_" + node.name()

        if not hasattr(self, fn_name):
            raise NotImplementedError(
                f"{fn_name} not implemented for {type(self).__name__}"
            )

        backward_fn = getattr(self, fn_name)

        return backward_fn(messages, node)

    def accumulate_message(
        self,
        node: Any,
        next_fn: Any,
        output_idx: int,
        message: dict[str, Any],
    ) -> None:
        next_state = self.node_states.get(next_fn)
        if next_state is None:
            next_state = self.init_empty_message_state(next_fn)
            self.node_states[next_fn] = next_state

        slots = next_state["messages"]
        if output_idx >= len(slots):
            slots.extend([None] * (output_idx + 1 - len(slots)))

        current = slots[output_idx]
        if current is None:
            current = self._make_message(
                top_pos=message["top_pos"],
                top_neg=message["top_neg"],
                top_pos_src=message["top_pos_src"],
                top_neg_src=message["top_neg_src"],
            )
            self._assign_ptrs_where(
                current["top_pos_ptr"],
                torch.isfinite(message["top_pos"]),
                node,
            )
            self._assign_ptrs_where(
                current["top_neg_ptr"],
                torch.isfinite(message["top_neg"]),
                node,
            )
            slots[output_idx] = current
            return

        current_pos = current["top_pos"]
        current_neg = current["top_neg"]
        candidate_pos = message["top_pos"]
        candidate_neg = message["top_neg"]

        pos_replace = candidate_pos > current_pos
        neg_replace = candidate_neg < current_neg

        current["top_pos"] = torch.maximum(current_pos, candidate_pos).detach()
        current["top_neg"] = torch.minimum(current_neg, candidate_neg).detach()
        current["top_pos_src"] = torch.where(
            pos_replace,
            message["top_pos_src"],
            current["top_pos_src"],
        ).detach()
        current["top_neg_src"] = torch.where(
            neg_replace,
            message["top_neg_src"],
            current["top_neg_src"],
        ).detach()
        self._assign_ptrs_where(current["top_pos_ptr"], pos_replace, node)
        self._assign_ptrs_where(current["top_neg_ptr"], neg_replace, node)

    def write_results(self, results_dir: str | Path) -> None:
        return None

    def _make_message(
        self,
        top_pos: Tensor,
        top_neg: Tensor,
        top_pos_ptr: list[Any | None] | None = None,
        top_neg_ptr: list[Any | None] | None = None,
        top_pos_src: Tensor | None = None,
        top_neg_src: Tensor | None = None,
    ) -> dict[str, Any]:
        if top_pos_ptr is None:
            top_pos_ptr = [None] * top_pos.numel()
        if top_neg_ptr is None:
            top_neg_ptr = [None] * top_neg.numel()
        if top_pos_src is None:
            top_pos_src = torch.zeros_like(top_pos, dtype=torch.bool)
        if top_neg_src is None:
            top_neg_src = torch.zeros_like(top_neg, dtype=torch.bool)

        return {
            "top_pos": top_pos.detach(),
            "top_neg": top_neg.detach(),
            "top_pos_ptr": list(top_pos_ptr),
            "top_neg_ptr": list(top_neg_ptr),
            "top_pos_src": top_pos_src.detach(),
            "top_neg_src": top_neg_src.detach(),
        }

    def _check_single_incoming_message(
        self,
        messages: list[dict[str, Any] | None],
    ) -> dict[str, Any]:
        if len(messages) != 1 or messages[0] is None:
            raise ValueError("Expected a single incoming message for this node")
        return messages[0]

    def _reduce_to_shape(
        self,
        tensor: Tensor,
        target_shape: torch.Size,
        reduction: str,
    ) -> Tensor:
        if reduction == "pos":
            reduce_fn = torch.amax
        elif reduction == "neg":
            reduce_fn = torch.amin
        else:
            raise ValueError(f"Unknown reduction '{reduction}'")

        reduced = tensor
        while reduced.ndim > len(target_shape):
            reduced = reduce_fn(reduced, dim=0)

        for dim, target_size in enumerate(target_shape):
            if reduced.shape[dim] == target_size:
                continue
            if target_size != 1:
                raise ValueError(
                    f"Cannot reduce {reduction} tensor of shape {tuple(tensor.shape)} "
                    f"to {tuple(target_shape)}"
                )
            reduced = reduce_fn(reduced, dim=dim, keepdim=True)

        return reduced.detach()

    @staticmethod
    def _flatten_index(shape: tuple[int, ...], index: tuple[int, ...]) -> int:
        if not shape:
            return 0

        flat_index = 0
        stride = 1
        for size, dim_index in zip(reversed(shape), reversed(index)):
            flat_index += dim_index * stride
            stride *= size
        return flat_index

    def _reduce_to_shape_with_metadata(
        self,
        tensor: Tensor,
        ptrs: list[Any | None],
        src: Tensor,
        target_shape: torch.Size,
        reduction: str,
    ) -> tuple[Tensor, list[Any | None], Tensor]:
        if reduction == "pos":
            reduce_fn = torch.amax
            index_fn = torch.argmax
        elif reduction == "neg":
            reduce_fn = torch.amin
            index_fn = torch.argmin
        else:
            raise ValueError(f"Unknown reduction '{reduction}'")

        reduced = tensor
        reduced_ptrs = list(ptrs)
        reduced_src = src

        while reduced.ndim > len(target_shape):
            indices = index_fn(reduced, dim=0)
            next_reduced = reduce_fn(reduced, dim=0)
            next_ptrs = [None] * next_reduced.numel()
            next_src = torch.empty_like(next_reduced, dtype=torch.bool)
            next_shape = tuple(next_reduced.shape)

            for out_index in product(*(range(size) for size in next_shape)) if next_shape else [()]:
                chosen = int(indices[out_index].item())
                source_index = (chosen,) + out_index
                flat_out = self._flatten_index(next_shape, out_index)
                flat_source = self._flatten_index(tuple(reduced.shape), source_index)
                next_ptrs[flat_out] = reduced_ptrs[flat_source]
                next_src[out_index] = reduced_src[source_index]

            reduced = next_reduced
            reduced_ptrs = next_ptrs
            reduced_src = next_src

        for dim, target_size in enumerate(target_shape):
            if reduced.shape[dim] == target_size:
                continue
            if target_size != 1:
                raise ValueError(
                    f"Cannot reduce {reduction} tensor of shape {tuple(tensor.shape)} "
                    f"to {tuple(target_shape)}"
                )

            indices = index_fn(reduced, dim=dim, keepdim=True)
            next_reduced = reduce_fn(reduced, dim=dim, keepdim=True)
            next_ptrs = [None] * next_reduced.numel()
            next_src = torch.empty_like(next_reduced, dtype=torch.bool)
            next_shape = tuple(next_reduced.shape)

            for out_index in product(*(range(size) for size in next_shape)) if next_shape else [()]:
                chosen = int(indices[out_index].item())
                source_index = list(out_index)
                source_index[dim] = chosen
                source_index_tuple = tuple(source_index)
                flat_out = self._flatten_index(next_shape, out_index)
                flat_source = self._flatten_index(tuple(reduced.shape), source_index_tuple)
                next_ptrs[flat_out] = reduced_ptrs[flat_source]
                next_src[out_index] = reduced_src[source_index_tuple]

            reduced = next_reduced
            reduced_ptrs = next_ptrs
            reduced_src = next_src

        return reduced.detach(), reduced_ptrs, reduced_src.detach()

    def _assign_ptrs_where(
        self,
        ptrs: list[Any | None],
        mask: Tensor,
        node: Any,
    ) -> None:
        for flat_index, should_replace in enumerate(mask.reshape(-1).tolist()):
            if should_replace:
                ptrs[flat_index] = node

    def _elementwise_from_values(
        self,
        top_pos: Tensor,
        top_neg: Tensor,
        local_gradient: Tensor | float,
    ) -> dict[str, Any]:
        if not isinstance(local_gradient, Tensor):
            local_gradient = torch.tensor(
                local_gradient,
                dtype=top_pos.dtype,
                device=top_pos.device,
            )

        pos_valid = torch.isfinite(top_pos)
        neg_valid = torch.isfinite(top_neg)
        pos_values = torch.where(pos_valid, top_pos, torch.zeros_like(top_pos))
        neg_values = torch.where(neg_valid, top_neg, torch.zeros_like(top_neg))
        neg_inf = torch.full_like(pos_values, float("-inf"))
        pos_inf = torch.full_like(neg_values, float("inf"))

        pos_from_pos = torch.where(
            (local_gradient >= 0) & pos_valid,
            pos_values * local_gradient,
            neg_inf,
        )
        pos_from_neg = torch.where(
            (local_gradient < 0) & neg_valid,
            neg_values * local_gradient,
            neg_inf,
        )
        neg_from_neg = torch.where(
            (local_gradient >= 0) & neg_valid,
            neg_values * local_gradient,
            pos_inf,
        )
        neg_from_pos = torch.where(
            (local_gradient < 0) & pos_valid,
            pos_values * local_gradient,
            pos_inf,
        )

        top_pos_src = pos_from_neg > pos_from_pos
        top_neg_src = neg_from_neg <= neg_from_pos

        return self._make_message(
            top_pos=torch.maximum(pos_from_pos, pos_from_neg),
            top_neg=torch.minimum(neg_from_neg, neg_from_pos),
            top_pos_src=top_pos_src,
            top_neg_src=top_neg_src,
        )

    def _elementwise_message(
        self,
        message: dict[str, Any],
        local_gradient: Tensor | float,
    ) -> dict[str, Any]:
        return self._elementwise_from_values(
            message["top_pos"],
            message["top_neg"],
            local_gradient,
        )

    def _max_product_contract(self, lhs: Tensor, rhs: Tensor) -> Tensor:
        def func(compute_sum):
            def add_in_place(a: Tensor, b: Tensor) -> None:
                torch.maximum(a, b, out=a)

            def sum_block(a: Tensor, dims: tuple[int, ...]) -> Tensor:
                if not dims:
                    return a
                return a.amax(dim=dims)

            def multiply_in_place(a: Tensor, b: Tensor) -> None:
                a.mul_(b)

            return compute_sum(add_in_place, sum_block, multiply_in_place)

        return tse.semiring_einsum_forward(
            _MAXPROD_BI_OI_TO_BO,
            (lhs, rhs),
            tse.AUTOMATIC_BLOCK_SIZE,
            func,
        )

    def _path_exists(self, lhs_valid: Tensor, rhs_mask: Tensor) -> Tensor:
        return (lhs_valid.unsqueeze(1) & rhs_mask.unsqueeze(0)).any(dim=2)

    def _linear_input_message(
        self,
        message: dict[str, Any],
        weights: Tensor,
    ) -> dict[str, Any]:
        top_pos = message["top_pos"]
        top_neg = message["top_neg"]

        pos_valid = torch.isfinite(top_pos)
        neg_valid = torch.isfinite(top_neg)
        pos_mag = torch.where(pos_valid, top_pos, torch.zeros_like(top_pos))
        neg_mag = torch.where(neg_valid, -top_neg, torch.zeros_like(top_neg))

        weight_pos = weights.clamp_min(0)
        weight_neg_mag = (-weights).clamp_min(0)
        weight_nonneg = weights >= 0
        weight_nonpos = weights <= 0

        pos_from_pos = self._max_product_contract(pos_mag, weight_pos)
        pos_from_neg = self._max_product_contract(neg_mag, weight_neg_mag)
        neg_mag_from_neg = self._max_product_contract(neg_mag, weight_pos)
        neg_mag_from_pos = self._max_product_contract(pos_mag, weight_neg_mag)

        pos_valid_out = self._path_exists(pos_valid, weight_nonneg) | self._path_exists(
            neg_valid,
            weight_nonpos,
        )
        neg_valid_out = self._path_exists(neg_valid, weight_nonneg) | self._path_exists(
            pos_valid,
            weight_nonpos,
        )

        pos_candidate = torch.maximum(pos_from_pos, pos_from_neg)
        neg_candidate = -torch.maximum(neg_mag_from_neg, neg_mag_from_pos)
        top_pos_src = torch.where(
            pos_valid_out,
            pos_from_neg > pos_from_pos,
            torch.zeros_like(pos_valid_out),
        )
        top_neg_src = torch.where(
            neg_valid_out,
            neg_mag_from_neg >= neg_mag_from_pos,
            torch.zeros_like(neg_valid_out),
        )

        return self._make_message(
            top_pos=torch.where(
                pos_valid_out,
                pos_candidate,
                torch.full_like(pos_candidate, float("-inf")),
            ),
            top_neg=torch.where(
                neg_valid_out,
                neg_candidate,
                torch.full_like(neg_candidate, float("inf")),
            ),
            top_pos_src=top_pos_src,
            top_neg_src=top_neg_src,
        )

    def _SumBackward0(
        self,
        messages: list[dict[str, Any] | None],
        node: Any,
    ) -> list[dict[str, Any] | None]:
        message = self._check_single_incoming_message(messages)
        top_pos = message["top_pos"]
        top_neg = message["top_neg"]
        input_sizes = tuple(node._saved_self_sym_sizes)
        dims = getattr(node, "_saved_dim", None)
        keepdim = getattr(node, "_saved_keepdim", True)

        if dims is None:
            expanded_pos = top_pos.expand(input_sizes)
            expanded_neg = top_neg.expand(input_sizes)
            return [
                self._make_message(
                    expanded_pos,
                    expanded_neg,
                    top_pos_src=message["top_pos_src"].expand(input_sizes),
                    top_neg_src=message["top_neg_src"].expand(input_sizes),
                )
            ]

        dims_tuple = dims if isinstance(dims, tuple) else (dims,)
        normalized_dims = tuple(
            dim if dim >= 0 else dim + len(input_sizes)
            for dim in dims_tuple
        )

        expanded_pos = top_pos
        expanded_neg = top_neg
        expanded_pos_src = message["top_pos_src"]
        expanded_neg_src = message["top_neg_src"]
        if not keepdim:
            for dim in sorted(normalized_dims):
                expanded_pos = expanded_pos.unsqueeze(dim)
                expanded_neg = expanded_neg.unsqueeze(dim)
                expanded_pos_src = expanded_pos_src.unsqueeze(dim)
                expanded_neg_src = expanded_neg_src.unsqueeze(dim)

        expanded_pos = expanded_pos.expand(input_sizes)
        expanded_neg = expanded_neg.expand(input_sizes)
        expanded_pos_src = expanded_pos_src.expand(input_sizes)
        expanded_neg_src = expanded_neg_src.expand(input_sizes)
        return [
            self._make_message(
                expanded_pos,
                expanded_neg,
                top_pos_src=expanded_pos_src,
                top_neg_src=expanded_neg_src,
            )
        ]

    def _SumBackward1(
        self,
        messages: list[dict[str, Any] | None],
        node: Any,
    ) -> list[dict[str, Any] | None]:
        return self._SumBackward0(messages, node)

    def _AddBackward0(
        self,
        messages: list[dict[str, Any] | None],
        node: Any,
    ) -> list[dict[str, Any] | None]:
        message = self._check_single_incoming_message(messages)
        alpha = node._saved_alpha
        return [
            self._elementwise_message(message, 1.0),
            self._elementwise_message(message, alpha),
        ]

    def _MulBackward0(
        self,
        messages: list[dict[str, Any] | None],
        node: Any,
    ) -> list[dict[str, Any] | None]:
        message = self._check_single_incoming_message(messages)
        grad_self = None
        grad_other = None

        if node._saved_other is not None:
            grad_self = self._elementwise_message(message, self.detach(node._saved_other))

        if node._saved_self is not None:
            grad_other = self._elementwise_message(message, self.detach(node._saved_self))

        return [grad_self, grad_other]

    def _SelectBackward0(
        self,
        messages: list[dict[str, Any] | None],
        node: Any,
    ) -> list[dict[str, Any] | None]:
        message = self._check_single_incoming_message(messages)
        input_sizes = tuple(node._saved_self_sym_sizes)
        dim = node._saved_dim
        index = node._saved_index

        grad_pos = torch.zeros(input_sizes, device=self.device, dtype=self.dtype)
        grad_neg = torch.zeros(input_sizes, device=self.device, dtype=self.dtype)
        grad_pos_src = torch.zeros(input_sizes, device=self.device, dtype=torch.bool)
        grad_neg_src = torch.zeros(input_sizes, device=self.device, dtype=torch.bool)
        grad_pos.select(dim, index).copy_(message["top_pos"])
        grad_neg.select(dim, index).copy_(message["top_neg"])
        grad_pos_src.select(dim, index).copy_(message["top_pos_src"])
        grad_neg_src.select(dim, index).copy_(message["top_neg_src"])
        return [
            self._make_message(
                grad_pos,
                grad_neg,
                top_pos_src=grad_pos_src,
                top_neg_src=grad_neg_src,
            )
        ]

    def _BinaryCrossEntropyBackward0(
        self,
        messages: list[dict[str, Any] | None],
        node: Any,
    ) -> list[dict[str, Any] | None]:
        message = self._check_single_incoming_message(messages)
        self_tensor = self.detach(node._saved_self)
        target_tensor = node._saved_target
        eps = 1e-12
        denominator = (self_tensor * (1 - self_tensor)).clamp(min=eps)
        local_gradient = (self_tensor - target_tensor) / denominator
        return [self._elementwise_message(message, local_gradient), None]

    def _TBackward0(
        self,
        messages: list[dict[str, Any] | None],
        node: Any,
    ) -> list[dict[str, Any] | None]:
        message = self._check_single_incoming_message(messages)
        return [
            self._make_message(
                message["top_pos"].transpose(-2, -1),
                message["top_neg"].transpose(-2, -1),
                top_pos_src=message["top_pos_src"].transpose(-2, -1),
                top_neg_src=message["top_neg_src"].transpose(-2, -1),
            )
        ]

    def _PermuteBackward0(
        self,
        messages: list[dict[str, Any] | None],
        node: Any,
    ) -> list[dict[str, Any] | None]:
        message = self._check_single_incoming_message(messages)
        dims = tuple(node._saved_dims)
        leading_dims = message["top_pos"].ndim - len(dims)
        permute_dims = tuple(range(leading_dims)) + tuple(
            leading_dims + dim for dim in dims
        )
        return [
            self._make_message(
                message["top_pos"].permute(permute_dims),
                message["top_neg"].permute(permute_dims),
                top_pos_src=message["top_pos_src"].permute(permute_dims),
                top_neg_src=message["top_neg_src"].permute(permute_dims),
            )
        ]

    def _SigmoidBackward0(
        self,
        messages: list[dict[str, Any] | None],
        node: Any,
    ) -> list[dict[str, Any] | None]:
        message = self._check_single_incoming_message(messages)
        sigmoid_output = self.detach(node._saved_result)
        local_gradient = sigmoid_output * (1.0 - sigmoid_output)
        return [self._elementwise_message(message, local_gradient)]

    def _MmBackward0(
        self,
        messages: list[dict[str, Any] | None],
        node: Any,
    ) -> list[dict[str, Any] | None]:
        message = self._check_single_incoming_message(messages)
        grad_self = None
        grad_mat2 = None
        saved_self = self.detach(node._saved_self)
        saved_mat2 = self.detach(node._saved_mat2)

        if saved_mat2 is not None:
            grad_self = self._linear_input_message(message, saved_mat2)

        if saved_self is not None:
            local_gradient = saved_self.unsqueeze(2)
            grad_mat2 = self._elementwise_from_values(
                message["top_pos"].unsqueeze(1),
                message["top_neg"].unsqueeze(1),
                local_gradient,
            )

        return [grad_self, grad_mat2]

    def _AddmmBackward0(
        self,
        messages: list[dict[str, Any] | None],
        node: Any,
    ) -> list[dict[str, Any] | None]:
        message = self._check_single_incoming_message(messages)
        saved_mat1 = self.detach(node._saved_mat1)
        saved_mat2 = self.detach(node._saved_mat2)
        alpha = node._saved_alpha
        beta = node._saved_beta

        grad_bias = self._elementwise_message(message, beta)
        grad_mat1 = None
        grad_mat2 = None

        if saved_mat2 is not None:
            grad_mat1 = self._linear_input_message(message, alpha * saved_mat2)

        if saved_mat1 is not None:
            local_gradient = alpha * saved_mat1.unsqueeze(2)
            grad_mat2 = self._elementwise_from_values(
                message["top_pos"].unsqueeze(1),
                message["top_neg"].unsqueeze(1),
                local_gradient,
            )

        return [grad_bias, grad_mat1, grad_mat2]

    def _TanhBackward0(
        self,
        messages: list[dict[str, Any] | None],
        node: Any,
    ) -> list[dict[str, Any] | None]:
        message = self._check_single_incoming_message(messages)
        tanh_output = self.detach(node._saved_result)
        local_gradient = 1.0 - (tanh_output * tanh_output)
        return [self._elementwise_message(message, local_gradient)]
