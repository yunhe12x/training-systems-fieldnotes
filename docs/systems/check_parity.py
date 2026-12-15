"""A reproducible CPU microscope for PPO and a VJP. Python 3.12, no model/data files.
pip install numpy==2.2.6 jax==0.6.2 optax==0.2.5 chex==0.1.90 torch==2.8.0
python check_parity.py
python check_parity.py --write-js parity-data.js

All examples synthetic. The old policy and rollout remain frozen for 16
updates. Full batch, no shuffling, no stochastic operations, no scheduler.
"""
import argparse
import hashlib
import json
import os
import platform
from pathlib import Path

os.environ["JAX_PLATFORMS"] = "cpu"
import jax
import jax.numpy as jnp
import jaxlib
import numpy as np
import optax
import torch

jax.config.update("jax_enable_x64", True)
torch.set_num_threads(1)
STEPS = 16
LR = 1e-3
WD = 0.01

# Two shared parameters. X controls the mean of a unit-variance Gaussian,
# Z controls the value head. Both are linearized around the frozen policy.
DATA = {
    "theta0": [0.125, -0.25],
    "returns": [0., 0., 1., 1.],
    "baseline": [0., -0.25, 0.5, 0.25],
    "actions": [1., 0.75, -0.5, 0.5],
    "X": [[1., 0.], [0., 1.], [0., 1.], [0., 1.]],
    "Z": [[0., 0.], [0., 1.], [1., 0.], [1., 0.]],
}


def objective(p, data, std, xp):
    adv = data["returns"] - data["baseline"]
    normalized = (adv - adv.mean()) / xp.maximum(std, xp.asarray(0.04, dtype=p.dtype))
    change = p - data["theta0"]
    mean = data["X"] @ change
    value = data["baseline"] + data["Z"] @ change
    a = data["actions"]
    log_ratio = 0.5 * (a**2 - (a - mean)**2)
    ratio = xp.exp(xp.clip(log_ratio, -10., 10.))
    actor = -xp.minimum(ratio * normalized, xp.clip(ratio, 0.8, 1.2) * normalized).mean()
    critic = 0.5 * ((value - data["returns"])**2).mean()
    return actor + critic, (actor, critic, ratio, normalized)


def record(std, loss, aux, grad, old, new, m, v, count):
    actor, critic, ratio, advantage = aux
    def array(x):
        if isinstance(x, torch.Tensor):
            x = x.detach().numpy()
        return np.asarray(x).tolist()
    return {name: array(x) for name, x in (
        ("std", std), ("adv", advantage), ("ratio", ratio), ("actor", actor),
        ("critic", critic), ("loss", loss), ("grad", grad), ("step", count),
        ("m", m), ("v", v), ("update", new - old), ("theta", new)
    )}


def run_torch(dtype):
    data = {k: torch.tensor(v, dtype=dtype) for k, v in DATA.items()}
    p = torch.nn.Parameter(data["theta0"].clone())
    update = torch.optim.AdamW([p], lr=LR, weight_decay=WD, eps=1e-8, betas=(0.9, 0.999),
                               foreach=False, fused=False)
    # Intentionally leave correction at the PyTorch default.
    std = (data["returns"] - data["baseline"]).std()
    rows = []
    for i in range(STEPS):
        before = p.detach().clone()
        update.zero_grad(set_to_none=True)
        loss, aux = objective(p, data, std, torch)
        loss.backward()
        # Match the unclipped branch in both frameworks. Never assume it.
        assert p.grad.norm().item() < 0.499
        update.step()
        state = update.state[p]
        rows.append(record(std, loss, aux, p.grad, before, p.detach(),
                           state["exp_avg"], state["exp_avg_sq"], int(state["step"])))
    return rows


def run_jax(dtype, variant):
    data = {k: jnp.asarray(v, dtype=dtype) for k, v in DATA.items()}
    p = data["theta0"]
    raw = data["returns"] - data["baseline"]
    std = jnp.std(raw) if variant == "defaults" else jnp.std(raw, ddof=1)
    inside = variant == "epsilon"
    optimizer = optax.adamw(LR, b1=0.9, b2=0.999, eps=0. if inside else 1e-8,
                            eps_root=1e-8 if inside else 0., weight_decay=WD)

    def step(q, state, batch, sigma):
        f = lambda x: objective(x, batch, sigma, jnp)
        (loss, aux), grad = jax.value_and_grad(f, has_aux=True)(q)
        updates, state = optimizer.update(grad, state, q)
        return optax.apply_updates(q, updates), state, loss, aux, grad

    compiled = step if variant == "eager" else jax.jit(step)
    history = []
    state = optimizer.init(p)
    for i in range(STEPS):
        if i == 8 and variant == "restart":
            state = optimizer.init(p)  # injected: restore weights but lose optimizer slots
        before = p
        p, state, loss, aux, grad = compiled(p, state, data, std)
        assert float(jnp.linalg.norm(grad)) < 0.499
        moments = state[0]
        history.append(record(std, loss, aux, grad, before, p, moments.mu, moments.nu,
                              int(moments.count)))
    return history


def vjp_probe(t):
    # Row-vector convention. Both implementations use the same external cotangent.
    mat = np.array([[1., 2.], [-0.5, 0.25]])
    x = np.array([0.25, -0.5])
    prev = np.array([0.125, -0.1875])
    y = x - t * (x @ mat)
    g = prev - y
    expected = g - t * (g @ mat.T)
    y_jax, back = jax.vjp(lambda z: z - t * (z @ jnp.asarray(mat)), jnp.asarray(x))
    jgrad, = back(jnp.asarray(g))
    results = {}
    for name in ("late", "early"):
        z = torch.from_numpy(x.copy())
        if name == "early":
            z.requires_grad_(True)
        velocity = z @ torch.from_numpy(mat)
        z.requires_grad_(True)
        out = z - t * velocity
        grad, = torch.autograd.grad(out, z, grad_outputs=torch.from_numpy(g))
        np.testing.assert_array_equal(out.detach().numpy(), y)
        np.testing.assert_array_equal(grad.numpy(), expected if name == "early" else g)
        results[name] = grad.tolist()
    np.testing.assert_array_equal(y_jax, y)
    np.testing.assert_array_equal(jgrad, expected)
    return dict(t=t, output=y.tolist(), g=g.tolist(), analytic=expected.tolist(),
                jax=np.asarray(jgrad).tolist(), **results)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--write-js", type=Path)
    args = parser.parse_args()
    print("CPU", platform.python_version(), "torch", torch.__version__,
          "jax", jax.__version__, "optax", optax.__version__)
    payload = {
        "versions": [platform.python_version(), torch.__version__, jax.__version__,
                     jaxlib.__version__, optax.__version__, np.__version__],
        "steps": STEPS,
        "inputs": DATA,
        "sha256": hashlib.sha256(json.dumps(DATA, sort_keys=True, separators=(",", ":")).encode()).hexdigest(),
        "vjp": [vjp_probe(i / 4) for i in range(5)],
        "torch64": run_torch(torch.float64),
        "torch32": run_torch(torch.float32),
        "cases": {},
    }
    for variant in ("defaults", "aligned", "eager", "fp32", "epsilon", "restart"):
        fp32 = variant == "fp32"
        ref = payload["torch32" if fp32 else "torch64"]
        got = run_jax(jnp.float32 if fp32 else jnp.float64, variant)
        payload["cases"][variant] = got

        def error(a, b, field):
            return np.max(np.abs(np.asarray(a[field]) - np.asarray(b[field])))

        step = 8 if variant == "restart" else 0
        a, b = ref[step], got[step]
        worst = max(error(x, y, "theta") for x, y in zip(ref, got))
        print(f"{variant:>9} update={step+1} |dL|={error(a,b,'loss'):.3g}",
              f"|dg|inf={error(a,b,'grad'):.3g} max|dtheta|={worst:.6g}")
        if variant == "defaults":
            assert error(a, b, "loss") < 1e-14
            assert a["grad"][0] < 0 < b["grad"][0]
            assert a["update"][0] > 0 > b["update"][0]
            for row, ddof in ((a, 1), (b, 0)):
                sigma = np.sqrt(0.3125 / (4 - ddof))
                analytic = np.array([0.375, -0.03125]) / (4 * sigma) - np.array([0.3125, 0.0625])
                np.testing.assert_allclose(row["grad"], analytic, atol=1e-13, rtol=0.)
        elif variant == "restart":
            assert error(ref[7], got[7], "theta") < 1e-12
            assert error(a, b, "grad") < 1e-12 and (a["step"], b["step"]) == (9, 1)
            assert error(a, b, "update") > 1e-7
        elif variant == "epsilon":
            assert error(a, b, "grad") < 1e-12 and error(a, b, "update") > 1e-10
        else:
            for x, y in zip(ref, got):
                for field in x:
                    assert error(x, y, field) < (1e-5 if fp32 else 1e-12), (variant, field)
    if args.write_js:
        args.write_js.write_text(
            "// CPU measurements from check_parity.py --write-js\nconst parityData = " +
            json.dumps(payload, allow_nan=False, separators=(",", ":")) + ";\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
