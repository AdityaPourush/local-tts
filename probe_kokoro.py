"""Throwaway probe: verify Kokoro on CPU. Delete after Phase 2."""
import time
import wave

import numpy as np
from kokoro import KPipeline

t0 = time.perf_counter()
pipeline = KPipeline(lang_code="a", repo_id="hexgrad/Kokoro-82M")
print(f"pipeline created in {time.perf_counter() - t0:.2f}s")

text = "The quick brown fox jumps over the lazy dog."
gen = pipeline(text, voice="af_heart")

chunks = []
t1 = time.perf_counter()
for i, (gs, ps, audio) in enumerate(gen):
    arr = audio.numpy().flatten()
    print(f"chunk {i}: {arr.shape[0]} samples, dtype={audio.dtype}, "
          f"min={arr.min():.3f}, max={arr.max():.3f}")
    print(f"  graphemes: {gs!r}")
    chunks.append(arr)
synth_time = time.perf_counter() - t1

full = np.concatenate(chunks)
duration = full.shape[0] / 24000
print(f"synthesized {duration:.2f}s of audio in {synth_time:.2f}s "
      f"(RTF={synth_time / duration:.2f})")

pcm = (np.clip(full, -1.0, 1.0) * 32767).astype(np.int16)
with wave.open("probe_out.wav", "wb") as w:
    w.setnchannels(1)
    w.setsampwidth(2)
    w.setframerate(24000)
    w.writeframes(pcm.tobytes())
print("wrote probe_out.wav")
