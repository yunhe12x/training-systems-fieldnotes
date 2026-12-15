"""CPU reference for Training Systems 101. Run: python check_update.py

Two local Gloo workers. No model download, GPUs, dataset or external service.
Default DDP gradient averaging. Tested on Windows with PyTorch 2.7.1+cpu.
"""
from contextlib import nullcontext
from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
import math
import sys

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.nn.functional import cross_entropy
from torch.multiprocessing import spawn

# Each row is a rank. Each tuple is (valid targets, targets in class 1).
TRIALS = {
    "uneven": (((6, 5), (2, 2)), ((1, 0), (1, 0))),
    "empty_rank": (((6, 5), (2, 2)), ((0, 0), (0, 0))),
    "empty_step": (((0, 0), (0, 0)), ((0, 0), (0, 0))),
}


def batch(n, ones):
    # All inputs are 1. Only the second logit is trainable.
    labels = [1] * ones + [0] * (n - ones) + [-100] * (6 - n)
    return torch.tensor(labels)


def loss_sum(model, labels):
    score = model(torch.ones(len(labels), 1, dtype=torch.float64))
    logits = torch.cat((torch.zeros_like(score), score), dim=1)
    return cross_entropy(logits, labels, ignore_index=-100, reduction="sum")


def loopback_gloo(store, rank, world_size, timeout):
    # Windows 2.7.1: avoid the default adapter on a multi-homed machine.
    # These options are version-specific. The gradient reducer is unchanged.
    gloo = dist.ProcessGroupGloo
    options = gloo._Options()
    options._devices = [gloo.create_device(hostname="127.0.0.1")]
    options._threads = 2
    options._timeout = timeout
    return gloo(store, rank, world_size, options)


def domain_update(model, rank):
    """Mid-training. A1,A2,B1 are generic. B2 is a short video answer."""
    rows = TRIALS["uneven"]
    local = [batch(*item) for item in rows[rank]]
    domains = (0, 0) if rank == 0 else (0, 1)
    counts = torch.zeros(2, dtype=torch.int64)
    for domain, labels in zip(domains, local):
        counts[domain] += (labels != -100).sum()
    dist.all_reduce(counts)
    assert counts.tolist() == [9, 1]
    with torch.no_grad():
        model.module.weight.zero_()
    for video_share in (0.25, 0.40):
        weights = (1 - video_share, video_share)
        model.zero_grad(set_to_none=True)
        for i, (domain, labels) in enumerate(zip(domains, local)):
            with model.no_sync() if i == 0 else nullcontext():
                total = loss_sum(model, labels)
                (dist.get_world_size() * weights[domain] * total / counts[domain]).backward()
        # Independent whole-batch check. Derivative of BCE at z=0 is 0.5-y.
        expected = 0.5 - (1 - video_share) * (7 / 9)
        actual = model.module.weight.grad.item()
        assert math.isclose(actual, expected, rel_tol=1e-12, abs_tol=1e-12)
        if rank == 0:
            print(f"video={video_share:.0%} DDP={actual:+.6f} analytic={expected:+.6f}")


def work(rank, rendezvous):
    torch.set_num_threads(1)
    timeout = timedelta(seconds=25)
    store = dist.FileStore(rendezvous, 2)
    backend = "gloo"
    if sys.platform == "win32":
        backend = "loopback_gloo"
        dist.Backend.register_backend(backend, loopback_gloo, devices=["cpu"])
    dist.init_process_group(backend, store=store, rank=rank, world_size=2, timeout=timeout)
    try:
        model = DDP(torch.nn.Linear(1, 1, bias=False, dtype=torch.float64))
        for name, rows in TRIALS.items():
            local = [batch(*item) for item in rows[rank]]
            n_local = sum((labels != -100).sum() for labels in local)
            n = n_local.clone()
            dist.all_reduce(n, op=dist.ReduceOp.SUM)
            if not n.item():
                if rank == 0:
                    print(name, "skip on every rank")
                continue
            for z in (0.0, -1.25, 1.25):
                with torch.no_grad():
                    model.module.weight.fill_(z)
                reference = torch.nn.Linear(1, 1, bias=False, dtype=torch.float64)
                reference.load_state_dict(model.module.state_dict())
                combined = torch.cat([batch(*item) for row in rows for item in row])
                (loss_sum(reference, combined) / n).backward()
                modes = ("token", "rank", "microbatch") if name == "uneven" else ("token",)
                for mode in modes:
                    model.zero_grad(set_to_none=True)
                    for i, labels in enumerate(local):
                        sync = i == len(local) - 1
                        with nullcontext() if sync else model.no_sync():
                            total = loss_sum(model, labels)
                            if mode == "token":
                                objective = total * dist.get_world_size() / n
                            elif mode == "rank":
                                objective = total / n_local
                            else:
                                objective = total / (labels != -100).sum() / len(local)
                            objective.backward()
                    grad = model.module.weight.grad
                    if mode == "token":
                        torch.testing.assert_close(grad, reference.weight.grad, rtol=1e-12, atol=1e-12)
                    elif z == 0:
                        expected = 1 / 16 if mode == "rank" else 1 / 24
                        assert math.isclose(grad.item(), expected)
                        assert math.isclose(reference.weight.grad.item(), -0.2)
                    if rank == 0:
                        print(f"{name} {mode} z={z:+.2f} DDP={grad.item():+.6f} reference={reference.weight.grad.item():+.6f}")
        domain_update(model, rank)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    with TemporaryDirectory() as tmp:
        spawn(work, args=(str(Path(tmp) / "rendezvous"),), nprocs=2, join=True)
