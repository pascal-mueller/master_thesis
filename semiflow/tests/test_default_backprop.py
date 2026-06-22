import torch
import torch.nn as nn

import semiflow as sf


class XORSimpleModel(nn.Module):
    """XOR model with skip connection (tree/DAG structure)."""

    def __init__(self):
        super().__init__()
        self.mlp_hidden = nn.Linear(2, 2)
        self.mlp_out = nn.Linear(2, 1)
        self.skip = nn.Linear(2, 1, bias=False)

    def forward(self, x):
        h = torch.tanh(self.mlp_hidden(x))
        mlp_out = self.mlp_out(h)
        skip_out = self.skip(x)
        combined = mlp_out + skip_out
        return torch.sigmoid(combined)


class TwoInputCombined(nn.Module):
    """Complex DAG with shared layer."""

    def __init__(self, input_size, hidden_size, output_size=1):
        super().__init__()
        self.mlp1 = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
        )
        self.mlp2 = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
        )
        self.shared = nn.Linear(hidden_size, hidden_size)
        self.out = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        h1 = self.mlp1(x)
        h2 = self.mlp2(x)
        z1 = self.shared(h1)
        z2 = self.shared(h2)
        z = z1 + z2
        return self.out(z)


class SimpleRNN(nn.Module):
    """Simple RNN architecture."""

    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.Wx = nn.Linear(input_size, hidden_size, bias=False)
        self.Wh = nn.Linear(hidden_size, hidden_size, bias=True)

    def forward(self, x, h0=None):
        seq_len = x.shape[0]

        if h0 is None:
            h = torch.zeros(self.Wh.in_features)
        else:
            h = h0

        for t in range(seq_len):
            h = torch.tanh(self.Wx(x[t]) + self.Wh(h))

        return h


def extract_semiflow_param_grads(model, semiring):
    param_to_name = {param: name for name, param in model.named_parameters()}
    grads = {}

    for node, state in semiring.node_states.items():
        if "AccumulateGrad" not in type(node).__name__:
            continue

        param = node.variable
        name = param_to_name.get(param)
        if name is None:
            continue

        grad = state["grads"]
        if isinstance(grad, tuple):
            assert len(grad) == 1, f"Expected single grad tuple for {name}, got {len(grad)}"
            grad = grad[0]

        grads[name] = grad.detach().clone()

    return grads


def test_default_backprop_tree():
    torch.manual_seed(0)
    x = torch.tensor([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]], dtype=torch.float32)
    y = torch.tensor([[0.0], [1.0], [1.0], [0.0]], dtype=torch.float32)

    model_torch = XORSimpleModel()
    model_torch.train()
    criterion = nn.BCELoss()
    loss = criterion(model_torch(x), y)
    loss.backward()

    torch.manual_seed(0)
    model_sf = XORSimpleModel()
    model_sf.train()
    criterion = nn.BCELoss()
    loss = criterion(model_sf(x), y)
    semiring = sf.run(loss, semiring=sf.DefaultSemiring())

    grads_torch = {
        name: param.grad.detach().clone()
        for name, param in model_torch.named_parameters()
    }
    grads_sf = extract_semiflow_param_grads(model_sf, semiring)

    assert grads_torch.keys() == grads_sf.keys()
    for name in grads_torch:
        assert torch.allclose(grads_torch[name], grads_sf[name], atol=1e-7), name


def test_default_backprop_complex():
    torch.manual_seed(0)
    x = torch.tensor([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]], dtype=torch.float32)
    y = torch.tensor([[0.0], [1.0], [1.0], [0.0]], dtype=torch.float32)

    model_torch = TwoInputCombined(input_size=2, hidden_size=4)
    model_torch.train()
    criterion = nn.BCELoss()
    loss = criterion(model_torch(x), y)
    loss.backward()

    torch.manual_seed(0)
    model_sf = TwoInputCombined(input_size=2, hidden_size=4)
    model_sf.train()
    criterion = nn.BCELoss()
    loss = criterion(model_sf(x), y)
    semiring = sf.run(loss, semiring=sf.DefaultSemiring())

    grads_torch = {
        name: param.grad.detach().clone()
        for name, param in model_torch.named_parameters()
    }
    grads_sf = extract_semiflow_param_grads(model_sf, semiring)

    assert grads_torch.keys() == grads_sf.keys()
    for name in grads_torch:
        assert torch.allclose(grads_torch[name], grads_sf[name], atol=1e-7), name


def test_default_backprop_split():
    torch.manual_seed(0)
    x_torch = torch.tensor([1.0, 2.0, 3.0, 4.0], requires_grad=True, dtype=torch.float32)
    a_t, b_t = torch.chunk(x_torch, 2)
    y_torch = a_t.sum() + b_t.sum()
    y_torch.backward()

    torch.manual_seed(0)
    x_sf = torch.tensor([1.0, 2.0, 3.0, 4.0], requires_grad=True, dtype=torch.float32)
    a_sf, b_sf = torch.chunk(x_sf, 2)
    y_sf = a_sf.sum() + b_sf.sum()
    semiring = sf.run(y_sf, semiring=sf.DefaultSemiring())

    sf_grad = None
    for node, state in semiring.node_states.items():
        if "AccumulateGrad" in type(node).__name__ and node.variable is x_sf:
            grad_output = state["grads"]
            if isinstance(grad_output, (tuple, list)):
                grad_output = grad_output[0]
            sf_grad = grad_output.detach().clone()
            break

    assert sf_grad is not None
    assert torch.allclose(x_torch.grad, sf_grad, atol=1e-7)


def test_default_backprop_rnn():
    torch.manual_seed(0)
    x = torch.tensor([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]], dtype=torch.float32)

    model_torch = SimpleRNN(input_size=2, hidden_size=4)
    model_torch.train()
    loss = model_torch(x).mean()
    loss.backward()

    torch.manual_seed(0)
    model_sf = SimpleRNN(input_size=2, hidden_size=4)
    model_sf.train()
    loss = model_sf(x).mean()
    semiring = sf.run(loss, semiring=sf.DefaultSemiring())

    grads_torch = {
        name: param.grad.detach().clone()
        for name, param in model_torch.named_parameters()
    }
    grads_sf = extract_semiflow_param_grads(model_sf, semiring)

    assert grads_torch.keys() == grads_sf.keys()
    for name in grads_torch:
        assert torch.allclose(grads_torch[name], grads_sf[name], atol=1e-7), name
