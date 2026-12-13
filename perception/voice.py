"""Local speech-to-text for robot commands (push-to-talk).

Records from the Mac's microphone and transcribes on the device with Whisper:
  * mlx-whisper   (preferred on Apple Silicon: runs on the GPU through MLX)
  * faster-whisper (fallback: CPU, int8)

Setup (once, in the LeRobot environment):
    .venv/bin/pip install sounddevice mlx-whisper        # Apple Silicon
    # Linux:  sudo apt install libportaudio2 && .venv/bin/pip install sounddevice faster-whisper
macOS asks once for microphone permission for your terminal app.

Checks, in this order:
    .venv/bin/python perception/voice.py --list-devices      # which microphones exist (* = default)
    .venv/bin/python perception/voice.py --meter 5           # live level bar: speak, it must move
    .venv/bin/python perception/voice.py --save last.wav     # push-to-talk test, prints level + text
Add --mic N (number from --list-devices, or part of the name) to use another microphone.
"""

import os
import threading
import time

import numpy as np

SAMPLE_RATE = 16000
# Words Whisper should expect; this biases it towards "B2", "plate", "rightmost" etc.
VOCAB = ("Robot arm commands. Pick the rightmost red block and place it on the third plate. "
         "Put B2 on plate P1. Stack the blue cube on the yellow block. Leftmost, rightmost, front, back, "
         "first, second, third, last, red, blue, yellow, green, orange, purple, cyan, pink.")

MODELS = {  # size -> (mlx-whisper repo, faster-whisper name)
    "tiny": ("mlx-community/whisper-tiny.en-mlx", "tiny.en"),
    "base": ("mlx-community/whisper-base.en-mlx", "base.en"),
    "small": ("mlx-community/whisper-small.en-mlx", "small.en"),
    "turbo": ("mlx-community/whisper-large-v3-turbo", "large-v3-turbo"),
}


def list_input_devices():
    """Print the microphones sounddevice can see; the default input is marked with *."""
    import sounddevice as sd
    default_in = sd.default.device[0]
    print("input devices (use the number or part of the name with --mic):")
    for i, d in enumerate(sd.query_devices()):
        if d["max_input_channels"] > 0:
            mark = "*" if i == default_in else " "
            print(f"  {mark} {i:2d}  {d['name']}  ({d['max_input_channels']} ch, {d['default_samplerate']:.0f} Hz)")


def parse_mic(mic):
    """'3' -> 3, 'MacBook' -> 'MacBook', None/'' -> None (system default)."""
    if mic in (None, ""):
        return None
    try:
        return int(mic)
    except (TypeError, ValueError):
        return mic


def level_text(audio):
    if len(audio) == 0:
        return "no audio samples at all"
    peak = float(np.max(np.abs(audio)))
    rms = float(np.sqrt(np.mean(audio ** 2)))
    return f"peak {peak:.3f}, rms {rms:.4f}"


def diagnose(audio):
    """One-line hint when a recording looks wrong, else ''."""
    if len(audio) == 0:
        return "no samples recorded: the input stream did not run (wrong --mic?)"
    peak = float(np.max(np.abs(audio)))
    if peak == 0.0:
        return ("the recording is pure silence (all zeros). On macOS this almost always means the terminal app has "
                "no microphone permission: System Settings > Privacy & Security > Microphone > turn on your terminal "
                "(Terminal / iTerm / VS Code), then quit and reopen it. Or pick another input with --mic.")
    if peak < 0.01:
        return ("the recording is very quiet: probably the wrong input device (try --list-devices, then --mic N) "
                "or the input volume is low (System Settings > Sound > Input).")
    return ""


class Recorder:
    """Start/stop microphone recording; returns float32 mono audio at 16 kHz.

    Records at the device's own sample rate (many Mac inputs only do 44.1/48 kHz) and resamples to 16 kHz."""

    def __init__(self, device=None):
        try:
            import sounddevice as sd
        except ImportError as exc:
            raise RuntimeError("sounddevice is missing: .venv/bin/pip install sounddevice") from exc
        except OSError as exc:  # Linux: the PortAudio system library is missing
            raise RuntimeError("PortAudio library not found. On Ubuntu/Debian:  sudo apt install libportaudio2  "
                               f"({exc})") from exc
        self.sd, self.device = sd, parse_mic(device)
        info = sd.query_devices(self.device, "input")      # raises a clear error for a bad --mic
        self.name = info["name"]
        self.rate = int(info["default_samplerate"]) or SAMPLE_RATE
        self.chunks, self.stream, self.lock = [], None, threading.Lock()
        self.level = 0.0          # live peak of the last block, for a meter
        self.last_raw = np.zeros(0, np.float32)

    def start(self):
        self.chunks = []

        def callback(indata, frames, t, status):
            block = indata[:, 0].copy()
            with self.lock:
                self.chunks.append(block)
            self.level = float(np.max(np.abs(block))) if len(block) else 0.0
        self.stream = self.sd.InputStream(samplerate=self.rate, channels=1, dtype="float32",
                                          device=self.device, callback=callback)
        self.stream.start()

    def stop(self):
        if self.stream is None:
            return np.zeros(0, np.float32)
        self.stream.stop()
        self.stream.close()
        self.stream = None
        with self.lock:
            audio = np.concatenate(self.chunks) if self.chunks else np.zeros(0, np.float32)
        if self.rate != SAMPLE_RATE and len(audio):
            n = int(round(len(audio) * SAMPLE_RATE / self.rate))
            audio = np.interp(np.linspace(0, len(audio) - 1, n), np.arange(len(audio)), audio).astype(np.float32)
        self.last_raw = audio
        return audio

    def meter(self, seconds=5.0):
        """Show a live level bar; speak and watch it move."""
        self.start()
        t_end = time.time() + seconds
        try:
            while time.time() < t_end:
                n = int(min(self.level, 1.0) * 50)
                print(f"\r  level |{'#' * n:<50}| {self.level:.3f}", end="", flush=True)
                time.sleep(0.05)
        finally:
            audio = self.stop()
        print(f"\n  {level_text(audio)}")
        hint = diagnose(audio)
        if hint:
            print("  ! " + hint)
        return audio


def save_wav(path, audio):
    import wave
    pcm = (np.clip(audio, -1, 1) * 32767).astype(np.int16)
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SAMPLE_RATE)
        w.writeframes(pcm.tobytes())


class Transcriber:
    def __init__(self, size="small", backend="auto"):
        if size not in MODELS:
            raise ValueError(f"--whisper must be one of {list(MODELS)}")
        self.size = size
        self.backend = None
        errors = []
        from platform_util import IS_APPLE_SILICON
        if backend == "mlx" or (backend == "auto" and IS_APPLE_SILICON):
            try:
                import mlx_whisper
                self.mlx = mlx_whisper
                self.backend = "mlx-whisper"
            except ImportError as exc:
                errors.append(f"mlx-whisper: {exc}")
        if self.backend is None and backend in ("auto", "faster"):
            try:
                from faster_whisper import WhisperModel
                dev, ctype = "cpu", "int8"
                try:
                    import ctranslate2
                    if ctranslate2.get_cuda_device_count() > 0:
                        dev, ctype = "cuda", "float16"
                except Exception:
                    pass
                try:
                    self.fw = WhisperModel(MODELS[size][1], device=dev, compute_type=ctype)
                except Exception as exc:  # e.g. CUDA libraries (cuBLAS/cuDNN) missing: fall back to CPU
                    if dev == "cpu":
                        raise
                    print(f"faster-whisper on CUDA failed ({exc}); using CPU")
                    dev = "cpu"
                    self.fw = WhisperModel(MODELS[size][1], device="cpu", compute_type="int8")
                self.backend = f"faster-whisper/{dev}"
            except ImportError as exc:
                errors.append(f"faster-whisper: {exc}")
        if self.backend is None:
            raise RuntimeError("No Whisper backend installed. Run:  .venv/bin/pip install mlx-whisper "
                               "(Apple Silicon Mac)  or  faster-whisper (Linux / Intel Mac).  " + "; ".join(errors))
        self.last_seconds = 0.0

    last_raw_text = ""

    def warm_up(self):
        """First call downloads/loads the model; do it at start, not on the first command."""
        self(np.zeros(SAMPLE_RATE // 2, np.float32))

    def __call__(self, audio):
        self.last_raw_text = ""
        if len(audio) < SAMPLE_RATE * 0.3:
            return ""
        peak = float(np.max(np.abs(audio)))
        if peak == 0.0:
            return ""
        if peak < 0.5:                       # quiet mic: raise the level (Whisper copes badly with very low input)
            audio = (audio * min(0.5 / peak, 30.0)).astype(np.float32)
        t0 = time.time()
        if self.backend == "mlx-whisper":
            out = self.mlx.transcribe(audio, path_or_hf_repo=MODELS[self.size][0], language="en",
                                      initial_prompt=VOCAB, temperature=0.0, fp16=True)
            text = out.get("text", "")
        else:
            segs, _ = self.fw.transcribe(audio, language="en", initial_prompt=VOCAB, beam_size=1,
                                         vad_filter=True)
            text = " ".join(s.text for s in segs)
        self.last_seconds = time.time() - t0
        text = text.strip()
        self.last_raw_text = text
        # Whisper sometimes echoes the prompt or invents text on silence
        if text.lower().startswith("robot arm commands") or len(text) < 2:
            return ""
        return text


def main():
    import argparse
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--whisper", default="small", choices=list(MODELS))
    ap.add_argument("--backend", default="auto", choices=["auto", "mlx", "faster"])
    ap.add_argument("--list-devices", action="store_true", help="list microphones and exit")
    ap.add_argument("--mic", default=None, help="input device: number or part of the name (default: system input)")
    ap.add_argument("--meter", type=float, default=0, metavar="SEC",
                    help="only show a live mic level bar for SEC seconds (no Whisper) and exit")
    ap.add_argument("--save", default=None, help="save each recording to this .wav file (to play it back)")
    args = ap.parse_args()

    if args.list_devices:
        list_input_devices()
        return
    rec = Recorder(args.mic)
    print(f"microphone: {rec.name} ({rec.rate} Hz)")
    if args.meter:
        print(f"speak now: level meter for {args.meter:.0f} s")
        rec.meter(args.meter)
        return

    tr = Transcriber(args.whisper, args.backend)
    print(f"loading Whisper {args.whisper} ({tr.backend}) ...")
    tr.warm_up()
    while True:
        if input("\nPress Enter and speak (q + Enter to quit): ").strip().lower() == "q":
            break
        rec.start()
        input("  recording ... press Enter when done")
        audio = rec.stop()
        print(f"  recorded {len(audio) / SAMPLE_RATE:.1f} s, {level_text(audio)}")
        hint = diagnose(audio)
        if hint:
            print("  ! " + hint)
        if args.save:
            save_wav(args.save, audio)
            print(f"  saved {args.save}")
        text = tr(audio)
        print(f"  heard ({tr.last_seconds:.1f} s to transcribe): {text!r}")
        if not text and tr.last_raw_text:
            print(f"  (Whisper returned {tr.last_raw_text!r}, dropped as a prompt echo / noise)")


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    main()
