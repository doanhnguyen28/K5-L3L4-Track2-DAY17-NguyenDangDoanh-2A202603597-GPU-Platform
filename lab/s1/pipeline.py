"""Section 1 · the pipeline you optimise.

This file trains ResNet-18 for one epoch on 10k parcel-sized images and then
serves batched predictions. It is correct, and it is slow ON PURPOSE in
several places. Do not guess which: profile first (`python run.py s1 profile`),
name the bottleneck, change ONE thing, re-measure (`python run.py s1 bench --tag ...`).

Contract with the frozen benchmark (lab/s1/bench.py) — keep these names:
    build_model() -> nn.Module
    make_optimizer(model) -> torch.optim.Optimizer
    train_loader() / infer_loader() -> iterable of (x, y)   x: uint8 or float, any layout
    train_one_epoch(model, opt, loader, device) -> list[float]  (per-step losses)
    prepare_for_inference(model, device) -> nn.Module
    infer_step(model, x_on_device) -> logits   (x already moved by the bench)
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
import torchvision

from lab.common import DATA

IMAGE_SIZE = 64          # the camera crop size used at the sorting station
BATCH_SIZE = 16
INFER_BATCH = 512
NUM_WORKERS = 0
MEAN, STD = (0.491, 0.482, 0.447), (0.247, 0.243, 0.262)


class ParcelImages(torch.utils.data.Dataset):
    """Raw uint8 32x32 crops. Resize + normalise moved to the GPU (see gpu_preprocess):
    the CPU no longer runs PIL per image, and PCIe carries uint8 32x32 (12x less data than
    float32 64x64)."""

    def __init__(self, split: str):
        d = np.load(DATA / "cifar10k.npz")
        # one-time layout change N,H,W,C -> N,C,H,W; stays uint8
        self.x = torch.from_numpy(d[f"x_{split}"]).permute(0, 3, 1, 2).contiguous()
        self.y = torch.from_numpy(d[f"y_{split}"].astype(np.int64))

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return self.x[i], self.y[i]


def gpu_preprocess(x: torch.Tensor) -> torch.Tensor:
    """uint8 N,3,32,32 already on the device -> normalised float N,3,64,64.
    Same maths as PIL bilinear resize + ToTensor + Normalize, done by the GPU."""
    x = x.float().div_(255)
    x = F.interpolate(x, size=(IMAGE_SIZE, IMAGE_SIZE), mode="bilinear", align_corners=False)
    mean = x.new_tensor(MEAN).view(1, 3, 1, 1)
    std = x.new_tensor(STD).view(1, 3, 1, 1)
    return ((x - mean) / std).contiguous(memory_format=torch.channels_last)


def build_model() -> torch.nn.Module:
    # NHWC layout lets cuDNN pick tensor-core conv kernels (only pays off with fp16)
    return torchvision.models.resnet18(num_classes=10).to(memory_format=torch.channels_last)


def make_optimizer(model):
    return torch.optim.SGD(model.parameters(), lr=0.05, momentum=0.9, weight_decay=5e-4)


def _batched_loader(split: str, batch: int, shuffle: bool):
    """Fetch a whole batch with ONE tensor index (ds.x[list_of_ids]) instead of `batch`
    __getitem__ calls + collate; pinned host memory makes the H2D copy async."""
    ds = ParcelImages(split)
    order = torch.utils.data.RandomSampler(ds) if shuffle else torch.utils.data.SequentialSampler(ds)
    sampler = torch.utils.data.BatchSampler(order, batch_size=batch, drop_last=False)
    return torch.utils.data.DataLoader(ds, sampler=sampler, batch_size=None,
                                       num_workers=NUM_WORKERS, pin_memory=torch.cuda.is_available())


def train_loader():
    return _batched_loader("train", BATCH_SIZE, shuffle=True)


def infer_loader():
    return _batched_loader("test", INFER_BATCH, shuffle=False)


def train_one_epoch(model, opt, loader, device) -> list[float]:
    model.train()
    losses = []
    use_amp = device.type == "cuda"          # fp16 tensor cores on T4; bf16 is not fast there
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    for step, (x, y) in enumerate(loader):
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        with torch.autocast(device.type, dtype=torch.float16, enabled=use_amp):
            loss = F.cross_entropy(model(gpu_preprocess(x)), y)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        losses.append(loss.detach())          # stays on the GPU: no CPU<->GPU sync per step
        if step % 100 == 0:
            print(f"  step {step:4d}  loss {torch.stack(losses[-100:]).mean().item():.3f}")
    return torch.stack(losses).float().cpu().tolist()   # one sync at the end


def prepare_for_inference(model, device):
    return model.to(device, memory_format=torch.channels_last).eval()


@torch.no_grad()
def infer_step(model, x):
    with torch.autocast(x.device.type, dtype=torch.float16, enabled=x.is_cuda):
        return model(gpu_preprocess(x)).float()
