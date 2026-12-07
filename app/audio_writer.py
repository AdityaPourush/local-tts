
from pathlib import Path
from app.adapters.base import AudioResult

import numpy as np
import soundfile as sf


class AudioWriter:
    """Write audio chunks incrementally into a WAV file."""

    def __init__(
        self,
        output_path: Path,
        sample_rate: int = 24000,
        channels: int = 1,
    ):
        self.output_path = Path(output_path)
        self.sample_rate = sample_rate
        self.channels = channels
        self.file = None

    def __enter__(self):
        self.output_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        self.file = sf.SoundFile(
            str(self.output_path),
            mode="w",
            samplerate=self.sample_rate,
            channels=self.channels,
            subtype="PCM_16",
            format="WAV",
        )

        return self

    def write(self, audio: AudioResult) -> None:
        if self.file is None:
            raise RuntimeError("AudioWriter is not open.")

        if audio.sample_rate != self.sample_rate:
            raise ValueError(
                f"Sample rate mismatch: expected {self.sample_rate}, "
                f"received {audio.sample_rate}."
            )

        if audio.channels != self.channels:
            raise ValueError(
                f"Channel mismatch: expected {self.channels}, "
                f"received {audio.channels}."
            )

        waveform = np.asarray(audio.waveform, dtype=np.float32)

        if waveform.size == 0:
            return

        if self.channels == 1:
            if waveform.ndim == 2 and waveform.shape[1] == 1:
                waveform = waveform[:, 0]
            elif waveform.ndim != 1:
                raise ValueError("Expected mono audio waveform.")
        elif waveform.ndim != 2 or waveform.shape[1] != self.channels:
            raise ValueError("Audio channel count does not match.")

        self.file.write(waveform)

    def __exit__(self, exc_type, exc_value, traceback):
        if self.file is not None:
            self.file.close()
            self.file = None
