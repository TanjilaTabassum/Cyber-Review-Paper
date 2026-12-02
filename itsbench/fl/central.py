"""Diagnostic: ordinary (non-private) training, to see if the task is learnable.

    python -m itsbench.fl.central --config configs/tune_0.003.yaml
"""
import sys

import torch
from torch import nn

from .day import SpeedGRU, evaluate, prepare

text = open(sys.argv[sys.argv.index("--config") + 1]).read()
_, clients, train_keys, test_keys = prepare(text)
vmax = 27.78
X = torch.cat([clients[k][0] for k in train_keys])
Y = torch.cat([clients[k][1] for k in train_keys])
torch.manual_seed(0)
model = SpeedGRU(32)
opt = torch.optim.Adam(model.parameters(), lr=0.01)
for step in range(1, 3001):
    j = torch.randint(len(Y), (256,))
    opt.zero_grad()
    nn.functional.mse_loss(model(X[j]), Y[j]).backward()
    opt.step()
    if step % 1000 == 0:
        mae, rmse = evaluate(model, clients, test_keys, vmax)
        print(f"central step {step}: MAE {mae:.3f}, RMSE {rmse:.3f}", flush=True)
mae, rmse = evaluate(None, clients, test_keys, vmax)
print(f"persistence: MAE {mae:.3f}, RMSE {rmse:.3f}")