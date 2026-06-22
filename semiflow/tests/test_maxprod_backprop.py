import torch
import torch.nn as nn

import semiflow as sf


class XORSimpleModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.mlp_hidden = nn.Linear(2, 2)
        self.mlp_out = nn.Linear(2, 1)
        self.skip = nn.Linear(2, 1, bias=False)

    def forward(self, x):
        h = torch.tanh(self.mlp_hidden(x))
        mlp_out = self.mlp_out(h)
        skip_out = self.skip(x)
        return torch.sigmoid(mlp_out + skip_out)


def get_leaf_message(semiring, variable):
    for node, state in semiring.node_states.items():
        if "AccumulateGrad" in type(node).__name__ and node.variable is variable:
            return state["messages"][0]
    raise AssertionError("Leaf message not found")


def test_maxprod_scalar_branch_tracks_positive_and_negative_paths():
    x = torch.tensor(2.0, requires_grad=True)
    loss = ((x * 3.0) + (x * -2.0)).sum()

    semiring = sf.run_messages(loss, semiring=sf.MaxProductSemiring())
    message = get_leaf_message(semiring, x)

    assert torch.allclose(message["top_pos"], torch.tensor(3.0))
    assert torch.allclose(message["top_neg"], torch.tensor(-2.0))

    path = sf.reconstruct_path(x, semiring.node_states)
    assert [type(node).__name__ for node in path] == [
        "AccumulateGrad",
        "MulBackward0",
        "AddBackward0",
        "SumBackward0",
    ]


def test_maxprod_double_negative_branch_beats_weaker_positive_branch():
    x = torch.tensor(1.0, requires_grad=True)
    a = x * -2.0
    b = a * -4.0
    c = x * 3.0
    loss = b + c

    semiring = sf.run_messages(loss, semiring=sf.MaxProductSemiring())
    message = get_leaf_message(semiring, x)

    assert torch.allclose(message["top_pos"], torch.tensor(8.0))
    assert torch.isinf(message["top_neg"]) and message["top_neg"].item() > 0


def test_maxprod_mm_uses_max_contraction_not_sum():
    x = torch.tensor([[1.0, 1.0]], requires_grad=True)
    w = torch.tensor(
        [[2.0, 100.0], [3.0, 4.0]],
        requires_grad=True,
    )
    y = x @ w.T

    semiring = sf.run_messages(y, semiring=sf.MaxProductSemiring())
    message = get_leaf_message(semiring, x)

    expected_top_pos = torch.tensor([[3.0, 100.0]])
    assert torch.allclose(message["top_pos"], expected_top_pos)
    assert torch.isinf(message["top_neg"]).all()
    assert (message["top_neg"] > 0).all()


def test_maxprod_xor_batch_tracks_one_path_per_sample():
    # We use a fixed XOR-style network so the winning max-product paths can be
    # derived by hand for every sample in the batch.
    #
    # Model definition:
    #   h1 = tanh(x1)
    #   h2 = tanh(x2)
    #   z  = 2*h1 - h2 + 0.25*x1 + 0.5*x2
    #   s  = sigmoid(z)
    #
    # Implemented by setting:
    #   mlp_hidden.weight = [[1, 0],
    #                        [0, 1]]
    #   mlp_hidden.bias   = [0, 0]
    #   mlp_out.weight    = [[2, -1]]
    #   mlp_out.bias      = [0]
    #   skip.weight       = [[0.25, 0.5]]
    #
    # For a single sample (x1, x2), let:
    #   t1 = 1 - tanh(x1)^2
    #   t2 = 1 - tanh(x2)^2
    #   g  = sigmoid(z) * (1 - sigmoid(z))
    #
    # Then the local path contributions to the two input features are:
    #
    # Paths to x1:
    #   skip branch     : g * 0.25
    #   hidden-1 branch : g * 2 * t1
    #
    # So:
    #   top_pos(x1) = g * max(0.25, 2*t1)
    #
    # There is no strictly negative path to x1, but the dense first linear layer
    # still contains a zero-weight path through hidden unit 2. That gives a
    # zero-valued candidate, so in the current maxprod implementation:
    #   top_neg(x1) = 0
    #
    # Paths to x2:
    #   skip branch     : g * 0.5
    #   hidden-2 branch : g * (-1) * t2
    #
    # So:
    #   top_pos(x2) = g * 0.5
    #   top_neg(x2) = -g * t2
    #
    # Evaluating that by hand on the four XOR samples gives:
    #
    # sample [0, 0]: z = 0.0,        g = 0.25
    #   top_pos = [0.5,        0.125     ]
    #   top_neg = [0.0,       -0.25      ]
    #
    # sample [0, 1]: z = -0.26159416, g = 0.24577134
    #   top_pos = [0.49154268, 0.12288567]
    #   top_neg = [0.0,       -0.10321766]
    #
    # sample [1, 0]: z = 1.77318831,  g = 0.12407884
    #   top_pos = [0.10421986, 0.06203942]
    #   top_neg = [0.0,       -0.12407884]
    #
    # sample [1, 1]: z = 1.51159416,  g = 0.14804921
    #   top_pos = [0.12435374, 0.07402460]
    #   top_neg = [0.0,       -0.06217687]
    #
    # The graph-level winning positive path is the same for every sample:
    #   SigmoidBackward0 -> AddBackward0 -> AddmmBackward0
    #   -> TanhBackward0 -> AddmmBackward0 -> AccumulateGrad(X)
    #
    # Because we run maxprod on the batched output tensor itself, not on a
    # reduced scalar loss, the current implementation stores one graph-level
    # path per sample via sample_idx.
    x = torch.tensor(
        [[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]],
        requires_grad=True,
    )

    model = XORSimpleModel()
    with torch.no_grad():
        model.mlp_hidden.weight.copy_(torch.tensor([[1.0, 0.0], [0.0, 1.0]]))
        model.mlp_hidden.bias.zero_()
        model.mlp_out.weight.copy_(torch.tensor([[2.0, -1.0]]))
        model.mlp_out.bias.zero_()
        model.skip.weight.copy_(torch.tensor([[0.25, 0.5]]))

    output = model(x)
    semiring = sf.run_messages(output, semiring=sf.MaxProductSemiring())
    message = get_leaf_message(semiring, x)

    expected_top_pos = torch.tensor(
        [
            [0.5, 0.125],
            [0.49154268, 0.12288567],
            [0.10421986, 0.06203942],
            [0.12435374, 0.07402460],
        ]
    )
    expected_top_neg_second = torch.tensor(
        [-0.25, -0.10321766, -0.12407884, -0.06217687]
    )

    assert torch.allclose(message["top_pos"], expected_top_pos, atol=1e-6)
    assert torch.allclose(message["top_neg"][:, 0], torch.zeros(4), atol=1e-7)
    assert torch.allclose(message["top_neg"][:, 1], expected_top_neg_second, atol=1e-6)

    expected_path = [
        "AccumulateGrad",
        "AddmmBackward0",
        "TanhBackward0",
        "AddmmBackward0",
        "AddBackward0",
        "SigmoidBackward0",
    ]
    for sample_idx in range(x.shape[0]):
        path = sf.reconstruct_path(
            x,
            semiring.node_states,
            sample_idx=sample_idx,
            element_idx=(0,),
        )
        assert [type(node).__name__ for node in path] == expected_path
