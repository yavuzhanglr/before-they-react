"""Native desktop demonstration. Uses the original held-out PyTorch GRUs."""

import json
import os
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)
CLIPS = ("P015-38", "P015-43", "P015-37", "P015-30", "P043-02", "P015-12","P015-47","P015-52")
BG = "#101923"
PANEL = "#182839"
TEXT = "#f2f7fc"
MUTED = "#b5c8d8"
MINT = "#78efd3"
ORANGE = "#ffb984"


EVENTS = json.loads(Path("events.json").read_text())


def soundtrack(path, offset, duration, target):
    import av, wave
    import numpy as np

    rate = 44100
    samples = np.zeros(round(rate * duration), dtype="<i2")
    with av.open(str(path)) as c:
        if not c.streams.audio:
            return False
        start = (c.start_time or 0) / 1e6 + offset
        c.seek(max(0, int((start - 0.3) * 1e6)), backward=True)
        converter = av.AudioResampler(format="s16", layout="mono", rate=rate)
        for frame in c.decode(audio=0):
            if frame.time > start + duration + 0.05:
                break
            for block in converter.resample(frame):
                i = round((block.time - start) * rate)
                a, b = max(i, 0), min(len(samples), i + block.samples)
                if b > a:
                    samples[a:b] = block.to_ndarray().ravel()[a - i : b - i]
    with wave.open(str(target), "wb") as out:
        out.setparams((1, 2, rate, 0, "NONE", "NONE"))
        out.writeframes(samples.tobytes())
    return True


def launch():
    import threading, tempfile
    if os.name=="nt":import winsound
    else:winsound=None
    import tkinter as tk
    from tkinter import filedialog, messagebox, simpledialog, ttk

    import av
    from PIL import ImageTk

    class App:
        def __init__(self, root):
            self.audio_dir = tempfile.TemporaryDirectory()
            self.root = root
            root.title("Before They React | GTA VI")
            root.configure(bg=BG)
            root.geometry("1220x800")
            root.state("zoomed") if os.name=="nt" else root.geometry("1440x900")
            root.minsize(980, 650)
            self.tag = tk.StringVar(value=CLIPS[0])
            self.answer = None
            self.token = 0
            self.container = None
            self.iterator = None
            self.playing = False
            self.current = 0.0
            self.image = None
            self.report = json.loads(Path("results/audited/metrics.json").read_text())
            self.custom = None
            self.generation = 0
            self.answer = self.truth = self.frames = self.peaks = None
            self.revealed = False
            self.make()
            self.select()

        def label(self, parent, text="", size=12, color=TEXT, **kwargs):
            return tk.Label(
                parent,
                text=text,
                fg=color,
                bg=kwargs.pop("bg", BG),
                font=("Segoe UI", size),
                **kwargs,
            )

        def button(self, parent, text, command, primary=False):
            return tk.Button(
                parent,
                text=text,
                command=command,
                bg=MINT if primary else PANEL,
                fg=BG if primary else TEXT,
                activebackground="#93dbc9",
                activeforeground=BG,
                relief="flat",
                font=("Segoe UI", 11, "bold"),
                padx=12,
                pady=5,
                cursor="hand2",
            )

        def make(self):
            self.label(self.root, "Before They React", 19, MINT).pack(
                anchor="w", padx=22, pady=(12, 0)
            )
            top = tk.Frame(self.root, bg=BG)
            top.pack(fill="x", padx=24, pady=6)
            
            combo = ttk.Combobox(
                top,
                textvariable=self.tag,
                values=CLIPS,
                state="readonly",
                width=12,
                font=("Segoe UI", 12),
            )
            combo.pack(side="left", padx=12)
            combo.bind("<<ComboboxSelected>>", lambda _: self.select())
            self.button(top, "Open MP4…", self.choose).pack(side="left", padx=4)
            from npc_demo import launch as npc_launch
            self.button(top,"NPC motion",lambda:npc_launch(self.root),True).pack(side="left",padx=4)
            self.tests = self.button(top, "Input tests", self.explain)
            self.tests.pack(side="left", padx=4)
            self.button(top, "Review", self.review).pack(side="right", padx=5)
            self.button(top, "Dialogue results", self.metrics).pack(side="right")
            body = tk.Frame(self.root, bg=BG)
            body.pack(fill="both", expand=True, padx=24, pady=(0, 10))
            left = tk.Frame(body, bg=PANEL)
            left.pack(side="left", fill="both", expand=True)
            self.screen = tk.Label(left, bg="#080d15", text="Loading clip...", fg=MUTED)
            self.screen.pack(fill="both", expand=True, padx=8, pady=8)
            self.screen.config(width=1, height=1)
            self.clock = self.label(left, "0.00 / 6.00 s", 12, MINT, bg=PANEL)
            self.clock.pack(pady=(0, 8))
            controls = tk.Frame(left, bg=PANEL)
            controls.pack(fill="x", padx=7, pady=(0, 8))
            self.button(controls, "Play first 3 seconds", self.play_input).pack(
                side="left", padx=5
            )
            self.button(controls, "Pause", self.pause).pack(side="right", padx=5)
            right = tk.Frame(body, bg=BG, width=370)
            right.pack(side="right", fill="y", padx=(15, 0))
            right.pack_propagate(False)
            self.label(right, "New protest or warning?", 16, MINT).pack(anchor="w")
            votes = tk.Frame(right, bg=BG)
            votes.pack(fill="x", pady=4)
            self.choices = []
            for i, name in enumerate(["No line", "Response", "Skip"]):
                b = self.button(votes, name, lambda j=i: self.vote(j))
                b.config(padx=6, pady=4)
                b.pack(side="left", expand=True, fill="x", padx=2)
                self.choices.append(b)
            self.go = self.button(right, "Compare models", self.run_prediction, True)
            self.go.pack(fill="x", pady=5)
            self.pred = self.label(right, "", 11, MUTED)
            self.pred.pack(anchor="w")
            self.bars = tk.Canvas(right, bg=PANEL, highlightthickness=0, height=196)
            self.bars.pack(fill="x", pady=5)
            self.bars.bind("<Configure>", lambda _: self.draw_models())
            self.reveal = self.button(right, "Reveal outcome", self.show_outcome)
            self.reveal.pack(fill="x")
            self.outcome = self.label(
                right, "", 11, MUTED, wraplength=340, justify="left"
            )
            self.outcome.pack(anchor="w", pady=4)
            self.timeline = tk.Canvas(left, height=115, bg=BG, highlightthickness=0)
            self.timeline.pack(fill="x", padx=8, pady=4)
            self.timeline.bind("<Configure>", lambda _: self.plot())
            self.strip = tk.Canvas(
                left, height=56, bg=BG, highlightthickness=0, cursor="hand2"
            )
            self.strip.pack(fill="x", padx=8, pady=(0, 6))
            self.strip.bind("<Configure>", lambda _: self.draw_strip())
            self.strip.bind("<Button-1>", self.inspect)
            self.root.protocol("WM_DELETE_WINDOW", self.close)

        def vote(self, j):
            self.pick = j
            for i, b in enumerate(self.choices):
                b.config(bg=MINT if i == j else PANEL, fg=BG if i == j else TEXT)

        def draw_models(self):
            c = self.bars
            c.delete("all")
            w = c.winfo_width() - 14
            for i, (m, name, col) in enumerate(
                [
                    ("video", "Video", "#83baff"),
                    ("audio", "Audio", "#efb4ff"),
                    ("av", "Audio + video", MINT),
                ]
            ):
                y = 10 + i * 63
                r = (self.answer or {}).get(m)

                def label(x, h, s, color=TEXT, anchor="nw"):
                    c.create_text(
                        x,
                        h,
                        text=s,
                        fill=color,
                        anchor=anchor,
                        font=("Segoe UI", 10, "bold"),
                    )

                label(10, y, name, col)
                c.create_rectangle(10, y + 22, w, y + 30, fill="#344960", width=0)
                if r:
                    p = r["scores"]["response"]
                    label(w, y, f"{100 * p:.1f}% response", TEXT, "ne")
                    c.create_rectangle(
                        10, y + 22, 10 + (w - 10) * p, y + 30, fill=col, width=0
                    )
                    yes = r["prediction"] == "response"
                    s = (
                        f"Line after {r['delay_if_response_s']:.2f} s"
                        if yes
                        else "No line"
                    )
                    if self.truth is not None:
                        s += "   /   Correct" if self.truth == yes else "   /   Wrong"
                    label(
                        10,
                        y + 33,
                        s,
                        MUTED
                        if self.truth is None
                        else (MINT if self.truth == yes else ORANGE),
                    )
                elif self.answer:
                    label(w, y, "No audio track", MUTED, "ne")

        def draw_strip(self):
            c = self.strip
            c.delete("all")
            if self.frames is None:
                c.create_text(
                    10,
                    27,
                    anchor="w",
                    text="Compare models to inspect the 16 sampled frames",
                    fill=MUTED,
                )
                return
            from PIL import Image

            self.thumbs = []
            dx = c.winfo_width() / 16
            n = max(1, min(53, int(dx) - 2))
            for i, f in enumerate(self.frames):
                im = ImageTk.PhotoImage(Image.fromarray(f).resize((n, n)))
                self.thumbs.append(im)
                c.create_image((i + 0.5) * dx, 28, image=im)

        def inspect(self, e):
            if self.frames is None:
                return
            from PIL import Image

            w = tk.Toplevel(self.root)
            w.title("VideoMAE input • seconds from preview start")
            w.configure(bg=BG)
            w.images = []
            for i, f in enumerate(self.frames):
                im = ImageTk.PhotoImage(Image.fromarray(f).resize((140, 140)))
                w.images.append(im)
                tk.Label(
                    w,
                    image=im,
                    text=f"{i + 1:02}    {self.stamps[i]:.2f} s",
                    compound="top",
                    bg=BG,
                    fg=MINT,
                ).grid(row=i // 4, column=i % 4, padx=3)

        def plot(self):
            c = self.timeline
            c.delete("all")
            w = max(20, c.winfo_width() - 20)
            x = lambda t: 10 + w * t / 6

            def txt(t, y, s, col):
                c.create_text(
                    x(t),
                    y,
                    text=s,
                    fill=col,
                    anchor="w" if t < 3 else "e",
                    font=("Segoe UI", 9, "bold"),
                )

            c.create_rectangle(10, 26, x(3), 68, fill="#1b3446", width=0)
            txt(0, 12, "INPUT   0–3 s", MINT)
            txt(6, 12, "OUTCOME" if self.revealed else "OUTCOME HIDDEN", MUTED)
            if self.peaks is not None:
                for i, h in enumerate(self.peaks):
                    u = x(i / 100)
                    c.create_line(
                        u,
                        47 - h,
                        u,
                        48 + h,
                        fill=MINT if i < 300 else "#a8bfff",
                        width=2,
                    )
            else:
                txt(0, 46, "No waveform", MUTED)
            c.create_line(x(2.8), 22, x(2.8), 71, fill=ORANGE, width=2)
            txt(0, 81, "Action  +2.80 s", ORANGE)
            if self.answer:
                r = self.answer.get("av", self.answer["video"])
                d = r["delay_if_response_s"]
                yes = r["prediction"] == "response"
                if yes:
                    c.create_line(
                        x(2.8 + d), 24, x(2.8 + d), 69, fill="#84caff", width=3
                    )
                txt(
                    6,
                    81,
                    ("AV" if "av" in self.answer else "Video")
                    + (" forecast  +%.2f s" % d if yes else " forecast  •  no line"),
                    "#84caff",
                )
            if self.truth is not None:
                if self.truth:
                    c.create_line(
                        x(2.8 + self.delay),
                        25,
                        x(2.8 + self.delay),
                        69,
                        fill="#ffd978",
                        width=3,
                        dash=(4, 2),
                    )
                txt(
                    6,
                    101,
                    "Actual  +%.2f s" % self.delay
                    if self.truth
                    else "Actual  •  no line",
                    "#ffd978",
                )
            txt(0, 101, "Delays from action", MUTED)
            c.create_line(
                x(self.current),
                24,
                x(self.current),
                69,
                fill="white",
                width=2,
                tags="cursor",
            )

        def peaks_from(self, y):
            import numpy as np

            if y is None:
                self.peaks = None
            else:
                a = np.abs(
                    y.astype(float).reshape(
                        -1, len(y) // (600 if self.revealed else 300)
                    )
                ).max(axis=1)
                self.peaks = 19 * np.sqrt(a / max(1e-8, a.max()))
            self.plot()

        def inputs(self, tag, f, t, y):
            if tag != self.generation:
                return
            self.frames, self.stamps = f, t
            self.draw_strip()
            self.peaks_from(y)

        def close(self):
            self.pause()
            if self.container:
                self.container.close()
            self.root.destroy()

        def choose(self):
            self.pause()
            path = filedialog.askopenfilename(
                filetypes=[("Video", "*.mp4 *.mkv *.webm *.mov"), ("All files", "*.*")]
            )
            if not path:
                return
            event = simpledialog.askfloat(
                "Action time",
                "Enter the player action time in seconds from the start of the file.",
                initialvalue=2.8,
                minvalue=2.8,
            )
            if event is None:
                return
            try:
                with av.open(path) as c:
                    if not c.streams.video or (
                        c.duration and c.duration / 1e6 < event + 0.2
                    ):
                        raise ValueError("The clip must cover the entire input window.")
                self.custom = (Path(path), event)
                self.tag.set("Your video")
                self.select()
            except Exception as err:
                messagebox.showerror("Cannot open clip", str(err))
                self.tag.set(CLIPS[0])
                self.select()

        def open_clip(self):
            if self.container:
                self.container.close()
            self.container = av.open(str(self.path))
            origin = (self.container.start_time or 0) / 1e6
            self.container.seek(int((origin + self.start) * 1e6), backward=True)

            def frames(c):
                for f in c.decode(video=0):
                    if f.time - origin >= self.start - 1e-7:
                        yield f

            self.iterator = frames(self.container)
            self.origin = origin
            self.current = 0.0

        def display(self, frame):
            img = frame.to_image()
            img.thumbnail(
                (
                    max(320, self.screen.winfo_width() - 10),
                    max(60, self.screen.winfo_height() - 10),
                )
            )
            self.image = ImageTk.PhotoImage(img)
            self.screen.config(image=self.image, text="")
            self.current = frame.time - self.origin - self.start
            self.timeline.coords(
                "cursor",
                *(lambda x: (x, 24, x, 69))(
                    10 + (self.timeline.winfo_width() - 20) * self.current / 6
                ),
            )
            self.clock.config(text=f"{self.current:0.2f} / 6.00 s     Event at 2.80 s")

        def select(self):
            self.pause()
            self.generation += 1
            tag = self.tag.get()
            if tag in EVENTS:
                self.path = ROOT / "footage" / (tag + ".mp4")
                self.event = EVENTS[tag]
                self.fold = "fold_01.pt" if tag.startswith("P015") else "fold_06.pt"
            else:
                self.path, self.event = self.custom
                self.fold = None
            self.start = self.event - 2.8
            self.root.title(
                "Before They React  |  "
                + self.path.name
                + "  |  action at %.3f s" % self.event
            )
            self.answer = None
            self.go.config(state="normal")
            self.tests.config(state="disabled")
            self.reveal.config(state="disabled")
            self.truth = self.frames = self.peaks = None
            self.revealed = False
            for b in self.choices:
                b.config(state="normal")
            self.vote(None)
            self.pred.config(text="Choose the audience vote or skip.")
            self.outcome.config(text="Outcome hidden until reveal.", fg=MUTED)
            self.draw_models()
            self.draw_strip()
            self.plot()
            self.open_clip()
            self.root.update_idletasks()
            self.display(next(self.iterator))

        def move(self, delta):
            self.tag.set(
                CLIPS[
                    (
                        (
                            CLIPS.index(self.tag.get())
                            if self.tag.get() in CLIPS
                            else -delta
                        )
                        + delta
                    )
                    % len(CLIPS)
                ]
            )
            self.select()

        def pause(self):
            if winsound:winsound.PlaySound(None, 0)
            self.token += 1
            self.playing = False

        def play_input(self):
            self.select()
            self.play(3.0)

        def play(self, end):
            self.pause()
            tok = self.token
            self.playing = True
            wav = Path(self.audio_dir.name) / "preview.wav"
            try:
                if winsound and soundtrack(self.path, self.start, end, wav):
                    import numpy as np, wave

                    with wave.open(str(wav), "rb") as stream:
                        self.peaks_from(
                            np.frombuffer(
                                stream.readframes(stream.getnframes()), dtype="<i2"
                            )
                        )
                    winsound.PlaySound(
                        str(wav),
                        winsound.SND_FILENAME
                        | winsound.SND_ASYNC
                        | winsound.SND_NODEFAULT,
                    )
                else:
                    self.clock.config(text="No audio stream")
            except Exception as error:
                messagebox.showwarning("Audio unavailable", str(error))
            start_time = time.monotonic()
            base = self.current

            evidence=[]
            def step():
                if self.token != tok or not self.playing:
                    return
                try:
                    frame = next(self.iterator)
                except StopIteration:
                    self.playing = False
                    return
                if frame.time - self.origin - self.start >= end:
                    self.playing = False
                    if evidence:
                        self.display(evidence[0])
                        self.clock.config(text="Outcome frame   /   3.1 s after the action")
                    # Restore the unused cutoff frame for continuation.
                    import itertools

                    self.iterator = itertools.chain([frame], self.iterator)
                    return
                if end>3 and not evidence and frame.time-self.origin-self.start>=5.9-1e-7:
                    evidence.append(frame)
                self.display(frame)
                wait = max(
                    1,
                    round(
                        (base + (time.monotonic() - start_time) - self.current) * -1000
                        + 33
                    ),
                )
                self.root.after(wait, step)

            step()

        def run_prediction(self):
            self.pause()
            if self.pick is None:
                self.vote(2)
            for b in self.choices:
                b.config(
                    state="disabled",
                    disabledforeground=BG if b == self.choices[self.pick] else MUTED,
                )
            tag = self.generation
            path, event, fold = self.path, self.event, self.fold
            self.tests.config(state="disabled")
            self.reveal.config(state="disabled")
            self.outcome.config(text="Waiting for prediction…", fg=MUTED)

            def progress(msg):
                self.root.after(
                    0,
                    lambda: (
                        self.pred.config(text=msg) if self.generation == tag else None
                    ),
                )

            self.go.config(state="disabled")
            self.pred.config(text="Running PyTorch inference…")

            def work():
                try:
                    progress("Starting PyTorch…")
                    from direct import compare

                    def inputs(f, t, y):
                        self.root.after(0, lambda: self.inputs(tag, f, t, y))

                    result = compare(path, event, fold, progress, inputs)
                except Exception as e:
                    self.root.after(0, lambda msg=str(e): self.failure(tag, msg))
                    return
                self.root.after(0, lambda: self.show_prediction(tag, result))

            threading.Thread(target=work, daemon=True).start()

        def failure(self, tag, error):
            if self.generation == tag:
                self.go.config(state="normal")
                self.pred.config(text="Prediction failed")
                messagebox.showerror("Prediction failed", error)

        def show_prediction(self, tag, result):
            if self.generation != tag:
                return
            self.answer, seconds = result
            self.pred.config(text=f"Response scores   /   {seconds:.1f} s compute")
            self.draw_models()
            self.plot()
            self.tests.config(state="normal")
            self.reveal.config(state="normal")
            self.outcome.config(
                text="Try Input tests or reveal the outcome.\nReplay the preview to reset."
            )

        def show_outcome(self):
            if not self.answer:
                return
            self.revealed = True
            if self.fold:
                label = json.loads(Path("annotations.json").read_text())[self.tag.get()]
                self.truth = label["truth"] == "response"
                self.delay = label["delay"]
                text = (
                    f"NPC line after {self.delay:.2f} s"
                    if self.truth
                    else "No qualifying NPC line"
                )
                if self.pick != 2:
                    text += "\nAudience " + (
                        "correct" if self.pick == int(self.truth) else "incorrect"
                    )
                self.outcome.config(text=text, fg=MINT)
            else:
                self.outcome.config(text="Custom clip • verify by watching.")
            self.draw_models()
            self.pause()
            self.open_clip()
            self.plot()
            self.play(6.0)

        def review(self):
            import review, csv

            rows = review.load()
            w = tk.Toplevel(self.root)
            w.title("Threshold and encounter review")
            w.configure(bg=BG)
            self.label(w, "Audio + video   /   228 audited encounters", 17, MINT).pack(
                pady=8
            )
            self.label(
                w,
                "Predict a line when the score reaches the threshold. This only changes the review table.",
                10,
                MUTED,
            ).pack()
            cut = tk.DoubleVar(value=0.5)
            slider = tk.Scale(
                w,
                from_=0,
                to=1,
                resolution=0.01,
                orient="horizontal",
                variable=cut,
                length=650,
                bg=BG,
                fg=TEXT,
                troughcolor=PANEL,
                highlightthickness=0,
                activebackground=MINT,
            )
            slider.pack()
            stats = self.label(w, "", 12)
            stats.pack(pady=5)
            matrix = self.label(w, "", 11, MINT)
            matrix.pack()
            title = self.label(w, "", 11)
            title.pack(pady=6)
            frame = tk.Frame(w, bg=BG)
            frame.pack(fill="both", expand=True, padx=18)
            keys = (
                "Encounter",
                "Response score",
                "Predicted",
                "Annotated",
                "Clip included",
            )
            table = ttk.Treeview(frame, columns=keys, show="headings", height=10)
            scroll = ttk.Scrollbar(frame, command=table.yview)
            table.config(yscrollcommand=scroll.set)
            scroll.pack(side="right", fill="y")
            table.pack(fill="both", expand=True)
            for k in keys:
                table.column(k, width=140, anchor="center")
                table.heading(k, text=k)

            def update(*_):
                (tn, fp, fn, tp), (p, r, f, m), items = review.evaluate(rows, cut.get())
                stats.config(
                    text=f"Precision  {p:.3f}     Recall  {r:.3f}     Response F1  {f:.3f}     Macro F1  {m:.3f}"
                )
                matrix.config(
                    text=f"True negatives  {tn}     False positives  {fp}     False negatives  {fn}     True positives  {tp}"
                )
                title.config(
                    text=f"{len(items)} disagreements for review   /   strongest first"
                )
                for row in table.get_children():
                    table.delete(row)
                for _, key, score, g, y in items:
                    labels = ["No line", "Response"]
                    table.insert(
                        "",
                        "end",
                        values=(
                            key,
                            f"{score:.4f}",
                            labels[g],
                            labels[y],
                            "Yes" if key in CLIPS else "",
                        ),
                    )

            cut.trace_add("write", update)
            update()

            def export():
                path = filedialog.asksaveasfilename(
                    parent=w, defaultextension=".csv", initialfile="Review.csv"
                )
                if path:
                    try:
                        with open(path, "w", newline="") as f:
                            out = csv.writer(f)
                            out.writerow((*keys, "Threshold"))
                            for i in table.get_children():
                                out.writerow((*table.item(i, "values"), cut.get()))
                    except OSError as e:
                        messagebox.showerror("Export failed", str(e), parent=w)

            def open_selected(e):
                i = table.identify_row(e.y)
                if i:
                    key = table.item(i, "values")[0]
                    if key in CLIPS:
                        w.destroy()
                        self.tag.set(key)
                        self.select()

            table.bind("<Double-1>", open_selected)
            self.label(
                w,
                "Double-click an included clip to load it. Disagreements can reflect model or annotation errors.",
                10,
                MUTED,
            ).pack(pady=5)
            self.button(w, "Reset to 0.50", lambda: cut.set(0.5)).pack(
                side="left", padx=15, pady=8
            )
            self.button(w, "Export flagged rows", export, True).pack(
                side="right", padx=15, pady=8
            )

        def explain(self):
            if not self.answer:
                return
            import experiments, queue
            from PIL import Image

            self.pause()
            path, event, fold = self.path, self.event, self.fold
            w = tk.Toplevel(self.root)
            w.configure(bg=BG)
            w.title("Input tests | " + path.name)
            w.transient(self.root)
            w.grab_set()
            mode = "Audio + video" if "av" in self.answer else "Video only"
            self.label(w, mode + "   /   What changes this prediction?", 17, MINT).pack(
                pady=10
            )
            self.label(
                w,
                "Same trained model, one input change at a time. Scores refer to a new NPC line.",
                11,
                MUTED,
            ).pack()
            c = tk.Canvas(w, width=776, height=385, bg=PANEL, highlightthickness=0)
            c.pack(padx=16, pady=10)
            im = Image.fromarray(self.frames[8]).resize((300, 300))
            w.photo = ImageTk.PhotoImage(im)
            c.create_image(598, 186, image=w.photo)

            def text(x, y, t, col=TEXT, n=11):
                c.create_text(
                    x, y, anchor="w", text=t, font=("Segoe UI", n, "bold"), fill=col
                )

            text(16, 18, "RESPONSE SCORE", MUTED, 10)
            text(448, 18, "REGION TEST   /   FRAME 9", MUTED, 10)
            status = self.label(w, "Reading the MP4 again…", 12, MINT)
            status.pack()
            self.label(
                w,
                "Each square is masked across all 16 frames. Values show original minus masked score in percentage points.\nOrange lowers the score when hidden. Blue raises it. The map measures sensitivity, not object recognition.",
                10,
                MUTED,
                justify="left",
            ).pack(pady=10)
            q = queue.Queue()
            stop = threading.Event()

            def close():
                stop.set()
                w.destroy()

            w.protocol("WM_DELETE_WINDOW", close)
            self.button(w, "Return to demo", close).pack(pady=(0, 10))

            def run():
                try:
                    experiments.analyse(
                        path,
                        event,
                        fold,
                        lambda k, v: q.put((k, v)),
                        lambda: not stop.is_set(),
                    )
                except Exception as e:
                    q.put(("error", str(e)))

            rows = []

            def poll():
                while not q.empty():
                    k, v = q.get()
                    if k == "error":
                        status.config(text="Test failed", fg=ORANGE)
                        messagebox.showerror("Input test", v, parent=w)
                        return
                    if k == "map":
                        overlay = Image.new("RGB", im.size)
                        import PIL.ImageDraw as draw

                        d = draw.Draw(overlay)
                        for j, a in enumerate(v):
                            x, y = j % 3 * 100, j // 3 * 100
                            tint = ORANGE if a > 0 else "#4c9aff"
                            patch = im.crop((x, y, x + 100, y + 100))
                            patch = Image.blend(
                                patch,
                                Image.new("RGB", patch.size, tint),
                                min(0.8, abs(a) * 2.5),
                            )
                            overlay.paste(patch, (x, y))
                            d.rectangle((x, y, x + 99, y + 99), outline="white")
                        if len(v) < 9:
                            for j in range(len(v), 9):
                                x, y = j % 3 * 100, j // 3 * 100
                                overlay.paste(im.crop((x, y, x + 100, y + 100)), (x, y))
                        w.photo = ImageTk.PhotoImage(overlay)
                        c.create_image(598, 186, image=w.photo)
                        for j, a in enumerate(v):
                            x, y = 498 + j % 3 * 100, 86 + j // 3 * 100
                            c.create_rectangle(
                                x - 34, y - 13, x + 34, y + 13, fill=BG, width=0
                            )
                            c.create_text(
                                x,
                                y,
                                text=f"{a * 100:+.1f}",
                                fill=TEXT,
                                font=("Segoe UI", 11, "bold"),
                            )
                        status.config(
                            text=f"Testing region {len(v) + 1} of 9…"
                            if len(v) < 9
                            else "Complete   /   All nine regions tested"
                        )
                        if len(v) == 9:
                            return
                    else:
                        y = 58 + len(rows) * 60
                        rows.append(v)
                        text(16, y, k)
                        text(207, y, f"{v:.1%}", MINT)
                        if len(rows) > 1:
                            text(294, y, f"{(v - rows[0]) * 100:+.1f} pp", MUTED)
                        c.create_rectangle(16, y + 17, 402, y + 26, fill=BG, width=0)
                        c.create_rectangle(
                            16, y + 17, 16 + 386 * v, y + 26, fill=MINT, width=0
                        )
                        status.config(
                            text="Testing visual regions…"
                            if k == "Shuffled frames"
                            else "Running changed inputs…"
                        )
                w.after(75, poll)

            threading.Thread(target=run, daemon=True).start()
            poll()

        def metrics(self):
            w = tk.Toplevel(self.root)
            w.title("Evaluation results")
            w.configure(bg=BG)
            w.geometry("860x630")
            self.label(
                w, "Dialogue   /   audited labels, held-out parts", 21, MINT
            ).pack(anchor="w", padx=24, pady=6)
            metric = tk.StringVar(value="macro_f1")
            picker = ttk.Combobox(
                w,
                textvariable=metric,
                values=["macro_f1", "balanced_accuracy", "accuracy", "mae_s"],
                state="readonly",
            )
            picker.pack(anchor="w", padx=24)
            canvas = tk.Canvas(w, width=800, height=260, bg=PANEL, highlightthickness=0)
            canvas.pack(fill="x", padx=24, pady=12)
            names = {
                "majority": "Majority",
                "event": "Context only",
                "visual_lr": "Visual logistic",
                "video": "Video GRU",
                "audio": "Audio GRU",
                "av": "Audio + video",
            }
            m = self.report["metrics"]
            strict=json.loads(Path("results/strict/metrics.json").read_text())["metrics"]
            screen=tk.BooleanVar(value=False)
            def switch():
                nonlocal m
                m=strict if screen.get() else self.report["metrics"]
                draw()
                cm=m["av"]["confusion"]
                for i,k in enumerate(table.get_children()):
                    table.item(k,values=(["No line","Response"][i],*cm[i]))
                detail.config(text=caption(cm))
            tk.Checkbutton(w,text=f"Exclude prior or uncertain speech ({strict['av']['n']} of {m['av']['n']} actions)",variable=screen,command=switch,bg=BG,fg=TEXT,selectcolor=PANEL,activebackground=PANEL,activeforeground=TEXT,font=('Segoe UI',11)).place(x=285,y=54)


            def draw(_=None):
                canvas.delete("all")
                key = metric.get()
                maxv = max(q[key] for q in m.values()) * 1.1 if key == "mae_s" else 1
                for i, (k, name) in enumerate(names.items()):
                    y = 24 + 40 * i
                    canvas.create_text(
                        14, y, anchor="w", text=name, fill=TEXT, font=("Segoe UI", 11)
                    )
                    val = m[k][key]
                    canvas.create_rectangle(
                        163,
                        y - 9,
                        163 + 490 * val / maxv,
                        y + 9,
                        fill=MINT if k == "av" else "#6d90b4",
                        outline="",
                    )
                    canvas.create_text(
                        174 + 490 * val / maxv,
                        y,
                        anchor="w",
                        text=f"{val:.3f}",
                        fill=TEXT,
                        font=("Segoe UI", 10),
                    )

            picker.bind("<<ComboboxSelected>>", draw)
            draw()
            self.label(w, "Confusion matrix — Audio + video", 19, MINT).pack(
                anchor="w", padx=24
            )
            cm = m["av"]["confusion"]
            table = ttk.Treeview(
                w, columns=("actual", "negative", "positive"), show="headings", height=2
            )
            for key, label in [
                ("actual", "Actual"),
                ("negative", "Predicted no line"),
                ("positive", "Predicted response"),
            ]:
                table.heading(key, text=label)
                table.column(key, width=220, anchor="center")
            table.insert("", "end", values=("No line", *cm[0]))
            table.insert("", "end", values=("Response", *cm[1]))
            table.pack(fill="x", padx=24, pady=10)
            def caption(cm):
                return f"{cm[1][1]} true positives    •    {cm[0][1]} false alarms    •    {cm[1][0]} misses    •    {cm[0][0]} true negatives"
            detail=self.label(w,caption(cm),11,MUTED)
            detail.pack(anchor="w",padx=24)
    app = App(tk.Tk())
    app.root.mainloop()


if __name__ == "__main__":
    launch()
