"""Multitask sequence model. Only observed RGB and audio features enter forward()."""

import torch
from torch import nn

from .data import END, GAP, OFFSET


class Anticipator(nn.Module):
    def __init__(self, n_classes, mode="av", width=32):
        super().__init__()
        if mode not in ("video", "audio", "av"):
            raise ValueError(mode)
        self.mode = mode

        def branch(size):
            return nn.Sequential(
                nn.Linear(size, width), nn.LayerNorm(width), nn.GELU(), nn.Dropout(0.25)
            )

        if mode != "audio":
            self.video = branch(768)
        if mode != "video":
            self.audio = branch(80)
        self.gru = nn.GRU(width * (1 + (mode == "av")), width, batch_first=True)
        self.classifier = nn.Linear(width, n_classes)
        self.latency = nn.Linear(width, 1)

    def forward(self, v, a):
        h = []
        if self.mode != "audio":
            h.append(self.video(v))
        if self.mode != "video":
            h.append(self.audio(a))
        _, states = self.gru(torch.cat(h, dim=-1))
        hidden = states[-1]
        low = OFFSET + GAP
        delay = low + (END - low) * torch.sigmoid(self.latency(hidden).squeeze(-1))
        return self.classifier(hidden), delay


def norm(x):
    z = torch.as_tensor(x, dtype=torch.float32)
    return z.mean((0, 1)), z.std((0, 1), unbiased=False).clamp_min(1.0e-4)


def transformed(v, a, stats):
    return tuple(
        ((torch.as_tensor(z, dtype=torch.float32) - m) / sd).clamp(-6, 6)
        for z, (m, sd) in zip((v, a), stats)
    )


def fit(v, a, y, dt, num_classes, mode="av", epochs=16, seed=17):
    torch.manual_seed(seed)
    stats = [norm(v), norm(a)]
    x, b = transformed(v, a, stats)
    labels = torch.as_tensor(y, dtype=torch.long)
    target = torch.as_tensor(dt, dtype=torch.float32)
    net = Anticipator(num_classes, mode)
    opt = torch.optim.AdamW(net.parameters(), lr=0.002, weight_decay=0.02)
    counts = torch.bincount(labels, minlength=num_classes)
    weights = counts.sum() / (num_classes * counts.clamp(min=1))
    for _ in range(epochs):
        for idx in torch.randperm(len(labels)).split(32):
            scores, t = net(x[idx], b[idx])
            loss = nn.functional.cross_entropy(scores, labels[idx], weight=weights)
            valid = torch.isfinite(target[idx])
            if valid.any():
                loss = loss + 0.25 * nn.functional.smooth_l1_loss(
                    t[valid], target[idx][valid], beta=0.4
                )
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
    return net.eval(), stats


@torch.inference_mode()
def infer(net, stats, v, a):
    net.eval()
    logits, lat = net(*transformed(v, a, stats))
    return logits.softmax(-1).numpy(), lat.numpy()


def save(path, net, stats, task, labels, length, seed, epochs, manifest):
    torch.save(
        dict(
            weights=net.state_dict(),
            stats=stats,
            mode=net.mode,
            task=task,
            labels=list(labels),
            length=length,
            seed=seed,
            epochs=epochs,
            manifest=manifest,
        ),
        path,
    )


def restore(path):
    obj = torch.load(path, weights_only=True, map_location="cpu")
    net = Anticipator(len(obj["labels"]), obj["mode"])
    net.load_state_dict(obj["weights"])
    return net.eval(), obj["stats"], obj
