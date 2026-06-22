import torch

import semiflow as sf


def get_leaf_message(semiring, variable):
    for node, state in semiring.node_states.items():
        if "AccumulateGrad" in type(node).__name__ and node.variable is variable:
            return state["messages"][0]
    raise AssertionError("Leaf message not found")


def test_maxprod_reconstructs_leaf_to_loss_path():
    x = torch.tensor(2.0, requires_grad=True)
    loss = ((x * 3.0) + (x * -2.0)).sum()

    semiring = sf.run_messages(loss, semiring=sf.MaxProductSemiring())
    message = get_leaf_message(semiring, x)

    assert torch.allclose(message["top_pos"], torch.tensor(3.0), atol=1e-7)
    assert torch.allclose(message["top_neg"], torch.tensor(-2.0), atol=1e-7)

    path = sf.reconstruct_path(x, semiring.node_states)
    assert [type(node).__name__ for node in path] == [
        "AccumulateGrad",
        "MulBackward0",
        "AddBackward0",
        "SumBackward0",
    ]


def test_maxprod_tracks_different_elementwise_parents():
    x = torch.tensor([1.0, 1.0], requires_grad=True)
    a = x * torch.tensor([10.0, 1.0])
    b = x * torch.tensor([1.0, 20.0])
    output = a + b

    semiring = sf.run_messages(output, semiring=sf.MaxProductSemiring())
    message = get_leaf_message(semiring, x)

    assert torch.allclose(message["top_pos"], torch.tensor([10.0, 20.0]), atol=1e-7)
    assert message["top_pos_ptr"][0] is not message["top_pos_ptr"][1]

    path_first = sf.reconstruct_path(x, semiring.node_states, sample_idx=None, element_idx=(0,))
    path_second = sf.reconstruct_path(x, semiring.node_states, sample_idx=None, element_idx=(1,))

    assert path_first[1] is not path_second[1]
    assert [type(node).__name__ for node in path_first] == [
        "AccumulateGrad",
        "MulBackward0",
        "AddBackward0",
    ]
    assert [type(node).__name__ for node in path_second] == [
        "AccumulateGrad",
        "MulBackward0",
        "AddBackward0",
    ]


def test_maxprod_reconstruction_follows_sign_flips():
    x = torch.tensor(1.0, requires_grad=True)
    a = x * -2.0
    b = a * -4.0
    c = x * 3.0
    loss = b + c

    semiring = sf.run_messages(loss, semiring=sf.MaxProductSemiring())
    message = get_leaf_message(semiring, x)

    assert torch.allclose(message["top_pos"], torch.tensor(8.0), atol=1e-7)
    assert torch.isinf(message["top_neg"]) and message["top_neg"].item() > 0

    path = sf.reconstruct_path(x, semiring.node_states)
    assert [type(node).__name__ for node in path] == [
        "AccumulateGrad",
        "MulBackward0",
        "MulBackward0",
        "AddBackward0",
    ]
