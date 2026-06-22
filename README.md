# Max-Product Semiring Backpropagation for Top Gradient Path Analysis

Master thesis repository.

## Structure

- `report/` — LaTeX thesis
- `experiments/` — Experiment scripts (XOR top gradient path analysis)
- `semiflow/` — Semiflow: max-product generalized backpropagation engine
- `pytorchviz/` — Local fork of PyTorchViz with gradient annotation support

## Setup

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
pip install -e semiflow/
pip install -e pytorchviz/
```

## Experiments

```bash
python experiments/1_top_grad_path/xor.py
python experiments/2_top_pos_training_dynamics/xor_epoch_toppos.py
```
