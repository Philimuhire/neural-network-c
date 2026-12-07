"""Compare the C engine against PyTorch autograd in float64.

usage: python scripts/validate_torch.py BUILD_DIR   (normally via `make validate`)
"""
import os
import subprocess
import sys

import torch
import torch.nn.functional as F

torch.set_default_dtype(torch.float64)

TOLERANCE_SINGLE = 1e-12
TOLERANCE_TRAINED = 1e-9

CONFIGS = [
    ("moons, tanh, BCE", "moons", "bce", "8", "tanh"),
    ("moons, relu x2, BCE", "moons", "bce", "8,8", "relu"),
    ("circles, sigmoid, BCE", "circles", "bce", "6", "sigmoid"),
    ("regression, tanh, MSE", "regression", "mse", "16", "tanh"),
    ("regression, sigmoid x2, MSE", "regression", "mse", "8,8", "sigmoid"),
    ("spiral, relu x2, CCE", "spiral", "cce", "16,16", "relu"),
    ("spiral, tanh, CCE", "spiral", "cce", "12", "tanh"),
]


def run(*args):
    return subprocess.run(args, check=True, capture_output=True, text=True).stdout


def read_csv(path):
    with open(path) as f:
        header = f.readline().strip().split(",")
        rows = [[float(v) for v in line.split(",")] for line in f if line.strip()]
    nx = sum(1 for h in header if h.startswith("x"))
    data = torch.tensor(rows)
    return data[:, :nx], data[:, nx:]


def read_model(path):
    tok = open(path).read().split()
    assert tok[0:2] == ["NNC", "1"], path
    loss, num_layers, size = tok[3], int(tok[5]), int(tok[7])
    i = 8
    shapes, acts = [], []
    for _ in range(num_layers):
        out = int(tok[i + 1])
        shapes.append((out, size))
        acts.append(tok[i + 2])
        size = out
        i += 3
    params = []
    for out, inp in shapes:
        i += 2
        W = torch.tensor([float(v) for v in tok[i:i + out * inp]]).reshape(out, inp)
        i += out * inp + 2
        b = torch.tensor([float(v) for v in tok[i:i + out]])
        i += out
        params.append((W, b))
    assert tok[i] == "end"
    return loss, acts, params


def read_dump(text):
    lines = text.splitlines()
    n, m = (int(v) for v in lines[0].split()[1:])
    outputs = torch.tensor([[float(v) for v in lines[1 + k].split()] for k in range(n)])
    loss = float(lines[1 + n].split()[1])
    grads = {}
    for line in lines[2 + n:]:
        parts = line.split()
        grads[(parts[0], int(parts[1]))] = torch.tensor([float(v) for v in parts[2:]])
    return outputs, loss, grads


def forward(params, acts, X):
    a = X
    for (W, b), act in zip(params, acts):
        z = a @ W.T + b
        if act == "softmax":
            return F.softmax(z, dim=1), z
        a = {"tanh": torch.tanh, "relu": torch.relu, "sigmoid": torch.sigmoid,
             "linear": lambda t: t}[act](z)
    return a, None


def loss_fn(name, A, logits, Y):
    if name == "mse":
        return ((A - Y) ** 2).mean()
    if name == "bce":
        return F.binary_cross_entropy(A, Y)
    return -(Y * F.log_softmax(logits, dim=1)).sum(dim=1).mean()


def mixed_error(a, b):
    a, b = a.flatten(), b.flatten()
    scale = torch.clamp(torch.maximum(a.abs(), b.abs()), min=1.0)
    return ((a - b).abs() / scale).max().item()


def torch_reference(model_path, X, Y):
    loss_name, acts, params = read_model(model_path)
    leaves = [(W.clone().requires_grad_(), b.clone().requires_grad_()) for W, b in params]
    A, logits = forward(leaves, acts, X)
    loss = loss_fn(loss_name, A, logits, Y)
    loss.backward()
    return A.detach(), loss.item(), leaves


def torch_train(model_path, X, Y, steps, lr, momentum, l2):
    loss_name, acts, params = read_model(model_path)
    Ws = [W.clone().requires_grad_() for W, _ in params]
    bs = [b.clone().requires_grad_() for _, b in params]
    opt = torch.optim.SGD([{"params": Ws, "weight_decay": l2},
                           {"params": bs, "weight_decay": 0.0}], lr=lr, momentum=momentum)
    for _ in range(steps):
        opt.zero_grad()
        A, logits = forward(list(zip(Ws, bs)), acts, X)
        loss_fn(loss_name, A, logits, Y).backward()
        opt.step()
    return [(W.detach(), b.detach()) for W, b in zip(Ws, bs)]


def main():
    build = sys.argv[1]
    work = os.path.join(build, "validate")
    os.makedirs(work, exist_ok=True)
    nn, datagen, dump = (os.path.join(build, t) for t in ("nn", "datagen", "dump_grads"))
    for d in ("moons", "circles", "regression", "spiral"):
        run(datagen, d, f"{work}/{d}.csv", "--n", "200", "--seed", "11")

    failures = 0
    print(f"{'configuration':30s} {'outputs':>9s} {'loss':>9s} {'gradients':>9s}"
          f" {'50 steps':>9s}")
    for label, data, loss, hidden, act in CONFIGS:
        csv_path = f"{work}/{data}.csv"
        model = f"{work}/model.txt"
        run(nn, "train", "--data", csv_path, "--loss", loss, "--hidden", hidden, "--act", act,
            "--epochs", "3", "--val", "0", "--print-every", "0", "--save", model)
        X, Y = read_csv(csv_path)

        c_out, c_loss, c_grads = read_dump(run(dump, model, csv_path))
        t_out, t_loss, leaves = torch_reference(model, X, Y)
        err_out = mixed_error(c_out, t_out)
        err_loss = mixed_error(torch.tensor([c_loss]), torch.tensor([t_loss]))
        err_grad = max(max(mixed_error(c_grads[("grad_W", l)], W.grad),
                           mixed_error(c_grads[("grad_b", l)], b.grad))
                       for l, (W, b) in enumerate(leaves))

        steps, lr, momentum, l2 = 50, 0.1, 0.9, 1e-3
        trained = f"{work}/trained.txt"
        run(dump, model, csv_path, str(steps), str(lr), str(momentum), str(l2), trained)
        _, _, c_params = read_model(trained)
        t_params = torch_train(model, X, Y, steps, lr, momentum, l2)
        err_train = max(max(mixed_error(cw, tw), mixed_error(cb, tb))
                        for (cw, cb), (tw, tb) in zip(c_params, t_params))

        ok = max(err_out, err_loss, err_grad) < TOLERANCE_SINGLE and err_train < TOLERANCE_TRAINED
        failures += not ok
        print(f"{label:30s} {err_out:9.1e} {err_loss:9.1e} {err_grad:9.1e} {err_train:9.1e}"
              f"  {'ok' if ok else 'MISMATCH'}")

    print(f"\nmax error = |c - torch| / max(1, |c|, |torch|) over every value; float64 throughout"
          f"\nthresholds: {TOLERANCE_SINGLE:g} for one evaluation, {TOLERANCE_TRAINED:g} after"
          f" {steps} full-batch steps (lr {lr}, momentum {momentum}, l2 {l2})"
          f"\ntorch {torch.__version__}")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
