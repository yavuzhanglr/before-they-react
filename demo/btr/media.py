"""Presentation-time sampling of a strictly bounded input window."""

import os

import numpy as np

SR = 16000
BACKBONE = "MCG-NJU/videomae-base-finetuned-kinetics"
REVISION = "488eb9a0565f257b32866000305c8178965eb9f6"


class Reader:
    def __init__(self, path, opener=None):
        import av

        self.path = str(path)
        self.v = av.open(opener() if opener else self.path)
        self.stream = self.v.streams.video[0]
        self.stream.codec_context.thread_count = 2
        self.origin = (self.v.start_time or 0) / 1e6
        self.a = (
            av.open(opener() if opener else self.path) if self.v.streams.audio else None
        )

    def close(self):
        self.v.close()
        if self.a:
            self.a.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def frames(self, end, length=3.0, size=(224, 224), count=16):
        if end < length - 1e-6:
            raise ValueError("Insufficient history before the event.")
        start = max(0.0, end - length)
        t = start + (np.arange(count) + 0.25) * length / count
        s = self.stream
        self.v.seek(int((self.origin + start) / s.time_base), stream=s)
        images, stamps = [], []
        for f in self.v.decode(s):
            time = f.time - self.origin
            if time >= end - 1e-8:
                break
            if time < t[len(images)] - 1e-7:
                continue
            images.append(
                f.reformat(width=size[0], height=size[1], format="rgb24").to_ndarray()
            )
            stamps.append(time)
            if len(images) == count:
                break
        if len(images) != count or np.max(np.array(stamps) - t) > 0.15:
            raise ValueError(
                f"Missing video frames in [{start:.3f}, {end:.3f}). Use a continuous clip at 24+ FPS."
            )
        return np.stack(images), np.array(stamps)

    def waveform(self, end, length=3.0):
        if self.a is None:
            raise ValueError("No audio track. Choose Video only.")
        import av

        s = self.a.streams.audio[0]
        start = self.origin + end - length
        self.a.seek(max(0, int((start - 0.2) / s.time_base)), stream=s)
        resampler = av.AudioResampler(format="fltp", layout="mono", rate=SR)
        n = round(SR * length)
        signal = np.zeros(n, np.float32)
        valid = np.zeros(n, bool)
        for frame in self.a.decode(s):
            if frame.time >= self.origin + end + 0.03:
                break
            for f in resampler.resample(frame):
                offset = round((f.time - start) * SR)
                lo, hi = max(0, offset), min(n, offset + f.samples)
                if lo < hi:
                    signal[lo:hi] = f.to_ndarray().ravel()[lo - offset : hi - offset]
                    valid[lo:hi] = True
        if valid.mean() < 0.98:
            raise ValueError("Incomplete audio window.")
        return signal


def logmel(y):
    import torch

    spectrum = (
        torch.stft(
            torch.as_tensor(y, dtype=torch.float32),
            512,
            hop_length=160,
            win_length=400,
            window=torch.hann_window(400),
            center=False,
            return_complex=True,
        )
        .abs()
        .square()
    )
    hz = torch.linspace(0, SR / 2, 257)

    def mel(f):
        return 2595 * np.log10(1 + f / 700)

    edges = 700 * (10 ** (torch.linspace(mel(60), mel(7700), 42) / 2595) - 1)
    a, b, c = [x[:, None] for x in (edges[:-2], edges[1:-1], edges[2:])]
    filt = torch.minimum((hz - a) / (b - a), (c - hz) / (c - b)).clamp_min(0)
    energy = torch.log(filt @ spectrum + 1e-6)
    return torch.stack(
        [
            torch.cat((z.mean(1), z.std(1, unbiased=False)))
            for z in torch.tensor_split(energy, 8, dim=1)
        ]
    ).numpy()


class Encoder:
    """Frozen VideoMAE with 25 spatial tokens per temporal tubelet."""

    def __init__(self, path=None, device=None):
        import torch
        from transformers import VideoMAEModel

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        path = path or os.getenv("BTR_BACKBONE")
        opts = {"local_files_only": True} if path else {"revision": REVISION}
        self.model = (
            VideoMAEModel.from_pretrained(
                path or BACKBONE,
                use_safetensors=True,
                attn_implementation="sdpa",
                **opts,
            )
            .eval()
            .to(self.device)
        )
        mask = torch.ones(1, 8, 14, 14, dtype=torch.bool, device=self.device)
        mask[:, :, 1::3, 1::3] = False
        self.mask = mask.flatten(1)
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=self.device)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=self.device)

    def encode(self, frames):
        import torch

        with torch.inference_mode():
            px = (
                torch.as_tensor(frames, device=self.device, dtype=torch.float32) / 255.0
            )
            x = ((px - self.mean) / self.std).permute(0, 3, 1, 2).unsqueeze(0)
            hidden = self.model(x, bool_masked_pos=self.mask).last_hidden_state
            return hidden.reshape(8, 25, 768).mean(dim=1).cpu().numpy()

    def extract(self, reader, end, length=3.0, with_audio=True):
        images, pts = reader.frames(end, length)
        y = (
            logmel(reader.waveform(end, length))
            if with_audio
            else np.zeros((8, 80), np.float32)
        )
        return self.encode(images), y, pts
