"""Bounded on-demand byte ranges for the public capture. No raw footage is stored."""

import io
import re
import time
from fractions import Fraction
from urllib.request import Request, urlopen


class Blocks:
    def __init__(self, url):
        if not re.fullmatch(
            r"https://huggingface\.co/datasets/OpenMOSS-Team/GTAVI-preview/resolve/[a-f0-9]{40}/recordings/obs-001/media/part-[0-9]{3}\.mp4",
            url,
        ):
            raise ValueError("Only the original dataset is supported.")
        self.url = url
        self.blocks = {}
        self.chunk = 4 * 1024**2
        self.size = None
        self.read_block(0)

    def read_block(self, k):
        if k not in self.blocks:
            if len(self.blocks) >= 16:
                raise RuntimeError("Read limit reached. Use a local MP4.")
            lo = k * self.chunk
            hi = lo + self.chunk - 1
            if self.size is not None:
                hi = min(hi, self.size - 1)
            req = Request(
                self.url,
                headers={"Range": f"bytes={lo}-{hi}", "Accept-Encoding": "identity"},
            )
            for attempt in range(3):
                try:
                    with urlopen(req, timeout=60) as f:
                        h = re.fullmatch(
                            r"bytes (\d+)-(\d+)/(\d+)",
                            f.headers.get("Content-Range", ""),
                        )
                        if f.status != 206 or not h or int(h[1]) != lo:
                            raise OSError("Server did not return the requested range")
                        self.size = int(h[3])
                        block = f.read(self.chunk + 1)
                        if len(block) != min(self.chunk, self.size - lo):
                            raise OSError("Incorrect range length")
                    self.blocks[k] = block
                    break
                except OSError:
                    if attempt == 2:
                        raise
                    time.sleep(1 + attempt)
        return self.blocks[k]


class Source(io.RawIOBase):
    def __init__(self, store):
        self.store = store
        self.pos = 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, n, whence=0):
        dst = [0, self.pos, self.store.size][whence] + n
        if dst < 0:
            raise OSError("Negative byte offset")
        self.pos = dst
        return dst

    def read(self, n=-1):
        n = min(n if n >= 0 else self.store.size, self.store.size - self.pos)
        result = bytearray()
        while n > 0:
            k, off = divmod(self.pos, self.store.chunk)
            fragment = self.store.read_block(k)[off : off + n]
            if not fragment:
                raise OSError("Short range")
            result.extend(fragment)
            self.pos += len(fragment)
            n -= len(fragment)
        return bytes(result)


def preview(row):
    """Silent review in the local UI. This video is never used as model input."""
    import av

    blocks = Blocks(row["source"])
    event = float(row["event_s"])
    start = event - 2.8
    output = io.BytesIO()
    with (
        av.open(Source(blocks)) as src,
        av.open(output, mode="w", format="mp4") as dest,
    ):
        stream = src.streams.video[0]
        stream.codec_context.thread_count = 2
        src.seek(int(start / stream.time_base), stream=stream)
        out = dest.add_stream("libx264", rate=30)
        out.width, out.height = 960, 540
        out.pix_fmt = "yuv420p"
        out.options = {"crf": "21", "preset": "veryfast", "threads": "2"}
        count = 0
        for frame in src.decode(stream):
            if frame.time < start:
                continue
            if frame.time >= event + 3.20:
                break
            x = frame.reformat(width=960, height=540, format="yuv420p")
            x.time_base = Fraction(1, 30)
            x.pts = count
            for packet in out.encode(x):
                dest.mux(packet)
            count += 1
        if count < 175:
            raise ValueError("Incomplete video. Use offline inference.")
        for packet in out.encode():
            dest.mux(packet)
    return output.getvalue()
