from collections.abc import Iterable
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

from .semiring import Semiring


class BackpropEngine:
    def run(
        self,
        loss_tensor: Tensor,
        semiring: Semiring,
        collect_local_grads: bool = False,
        results_dir: str | Path | None = None,
    ) -> Semiring:
        if loss_tensor.grad_fn is None:
            raise ValueError("loss_tensor must have a grad_fn")

        if isinstance(semiring, type) and issubclass(semiring, Semiring):
            raise TypeError(
                f"Expected a Semiring instance, but got the class {semiring.__name__}. "
                f"Did you mean {semiring.__name__}()?"
            )

        if not isinstance(semiring, Semiring):
            raise TypeError(
                f"Expected a Semiring instance, got {type(semiring).__name__}"
            )

        semiring.init_loss_state(loss_tensor)

        # - Forward node: (e, f) = H(a, b, c)
        # - Stored at node before processing it:
        #   node_states[node]["grads"] = (dL/de, dL/df)
        #   (incoming to this node in backward direction)
        # - Node computes outgoing contributions with one formula per input:
        #   - dL/da = (dL/de)(de/da) + (dL/df)(df/da)
        #   - dL/db = (dL/de)(de/db) + (dL/df)(df/db)
        #   - dL/dc = (dL/de)(de/dc) + (dL/df)(df/dc)
        # - Send each of these to its target input-node slot.
        # - If target slot already has a value, add:
        #   - stored = stored + new_contribution
        #   - else initialize stored = new_contribution
        for node in reversed(self._topological_order(loss_tensor.grad_fn)):
            print(f"Engine: {node} / {type(node).__name__}")
            node_state = semiring.node_states.get(node)

            # node_state is only None if the node is non-differentiable
            if node_state is None:
                print(f"node_state was None for {node}")
                continue

            #grad_outputs = node_state["grads"]

            # Check for AccumulateGrad (leaf parameter nodes)
            if "AccumulateGrad" in type(node).__name__:
                if node_state["top_pos"].shape != node.variable.shape:
                    breakpoint()
                    print("Shape issue in Accumulate Grad top_pos")
                
                if node_state["top_neg"].shape != node.variable.shape:
                    breakpoint()
                    print("Shape issue in Accumulate Grad top_neg")
                
                # AccumulateGrad has no local op, so its local coordinate map is identity.
                node_state["top_pos_ptr"]["top_pos_forward_out_idx"] = [semiring.make_identity_coord_map(node_state["top_pos"])]
                node_state["top_neg_ptr"]["top_neg_forward_out_idx"] = [semiring.make_identity_coord_map(node_state["top_neg"])]

                # TODO: Maybe some shape fixing?
                # breakpoint()
                # if isinstance(grad_outputs, (tuple, list)):
                #     # AccumulateGrad node only ever has one edge so we know we
                #     # always get a one-tuple and hence can use [0]
                #     grad_outputs = grad_outputs[0]
                
                # # Reduce over batch dimension
                # # Parameters (e.g. biases) may receive gradients with extra dimensions
                # # due to broadcasting during the forward pass. For example, a bias of
                # # shape (D,) is broadcast to (B, D) across the batch dimension.
                # # Backward must undo this broadcasting by summing over the broadcasted
                # # dimensions so the gradient matches the original parameter shape.
                # # TODO: Is this reduction semiring specific?
                # # TODO: Sum to size should be semiring function?
                # param = node.variable
                # if grad_outputs.shape != param.shape:
                #     grad_outputs = grad_outputs.sum_to_size(param.shape)
                # #grad = semiring.detach(grad_output)

                # # semiring.process_leaf(node, (grad,))
                # # TODO: Apparently grad is already accumulated? check that.
                # # TODO: Possible dimensionality issue?
                # semiring.node_states[node]["grads"] = grad_outputs
                # # if collect_local_grads:
                # #     semiring.viz_states[node] = {
                # #         "grads": grad_output,
                # #         "local_grads": (),
                # #     }
                continue

            # Basically computes grad_inputs = grad_outputs * local derivative
            grad_inputs = semiring.compute_grad_inputs(node, node_state)
            # print(f"Compute grad_inputs for {node.name()}:")
            # for i, gi in enumerate(grad_inputs):
            #     if gi is None:
            #         print(f"  [{i}] None")
            #     else:
            #         print(f"  [{i}] {tuple(gi.shape)}")

            # if collect_local_grads:
            #     semiring.viz_states[node] = {
            #         "grads": grad_output,
            #         "local_grads": grad_inputs,
            #     }

            # for (next_fn, _), grad_input in zip(
            #     node.next_functions,
            #     grad_inputs,
            #     strict=True,
            # ):
            
            # Note: Backward functions return one or more tensors. If it's one,
            # we get the tensor back, if it's more than one, we get a tuple
            # back. The for loop assumes we have a tuple.
            # We only do this for the loop below to always work.
            # TODO: Maybe this should be a list?
            if isinstance(grad_inputs, Tensor):
                grad_inputs = (grad_inputs,)

            # Route each grad_input to the correct target node and output slot.
            # i: position in grad_inputs (which forward input of this node).
            # output_idx: slot in next_fn's grads list where this contribution belongs.
            #
            # output_idx: If we have a node x,y = f(a,b,c) then the jacobian
            # of that function would have two rows and three columns:
            # J = [[dx/da, dx/db, dx/dc], [dy/da, dy/db, dy/dc]]
            # Most of the time we only have one output and we just automatically
            # know where to aggregate grads but e.g. split() has several outputs.
            # output_idx tells us which output var we use i.e. which row of the
            # jacobian we use. See split test case in /tests.
            for i, (next_fn, output_idx) in enumerate(node.next_functions):
                # Guard: next_functions may have entries without a grad_input.
                # TODO: I think this is very defensive since generally a
                # backward fucntion should always return something for each
                # input. I leave it because we write our own backward functions
                # so it might help debugging.
                if i >= len(grad_inputs):
                    breakpoint()
                    continue

                grad_input = grad_inputs[i]

                # next_fn is None for constants graph inputs; grad_input is None for non-differentiable paths.
                # TODO: Explain why each of them could be None
                if next_fn is None or grad_input is None:
                    continue

                semiring.accumulate_gradients(node, next_fn, output_idx, grad_input, i)

                # # semiring.process_edge(node, next_fn, grad_input)
                # grad_input = semiring.detach(grad_input)
                # next_state = semiring.node_states.get(next_fn)
                #
                # # None means node wasn't seen before
                # if next_state is None:
                #     next_state = semiring.init_node_state(next_fn)
                #     semiring.node_states[next_fn] = next_state
                #
                #
                # # Dynamically grow grads list for this output_idx slot.
                # # Total slot count is unknown upfront because edges are
                # # discovered lazily during backward traversal.
                # grads = next_state["grads"]
                # if output_idx >= len(grads):
                #     grads.extend([None] * (output_idx + 1 - len(grads)))
                #
                # # First contribution to this slot: store directly.
                # # Subsequent contributions: accumulate via semiring.add.
                # if grads[output_idx] is None:
                #     grads[output_idx] = grad_input
                # else:
                #     # TODO: I think this detach can be removed
                #     grads[output_idx] = semiring.detach(semiring.add(grads[output_idx], grad_input))


        if results_dir is not None:
            semiring.write_results(results_dir)

        return semiring

    def _topological_order(self, root: Any) -> list[Any]:
        ordered_nodes: list[Any] = []
        visited: set[Any] = set()

        def build_topology(node: Any | None) -> None:
            if node is None or node in visited:
                return

            visited.add(node)

            next_functions: Iterable[tuple[Any | None, int]] = getattr(
                node,
                "next_functions",
                (),
            )
            for next_fn, _ in next_functions:
                build_topology(next_fn)

            ordered_nodes.append(node)

        build_topology(root)

        return ordered_nodes


def run(
    loss_tensor: Tensor,
    semiring: Semiring,
    collect_local_grads: bool = False,
    results_dir: str | Path | None = None,
) -> Semiring:
    return BackpropEngine().run(
        loss_tensor,
        semiring=semiring,
        collect_local_grads=collect_local_grads,
            results_dir=results_dir,
    )
