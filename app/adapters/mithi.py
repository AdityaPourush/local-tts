
import importlib
import sys
from pathlib import Path
from typing import Any

from app.adapters.base import BaseTTSModel, VoiceInfo, AudioResult


class MithiAdapter(BaseTTSModel):

    LANGUAGES = [
        "hi", "en", "bn", "gu", "kn", "ml",
        "mr", "or", "pa", "ta", "te"
    ]

    VOICES = [
        VoiceInfo(
            voice_id="satvik",
            name="Satvik",
            gender="male",
            supported_languages=LANGUAGES,
        ),
        VoiceInfo(
            voice_id="charvi",
            name="Charvi",
            gender="female",
            supported_languages=LANGUAGES,
        ),
    ]

    def __init__(
        self,
        model_dir: Path = Path("models/mithi-tiny"),
        threads: int = 4,
    ):
        super().__init__()

        self.model_dir = model_dir.resolve()
        self.threads = threads
        self.tts = None

    def load(self, device: str = "cpu") -> None:
        if self.loaded:
            return

        run_file = self.model_dir / "run.py"

        if not run_file.exists():
            raise FileNotFoundError(
                f"Mithi model not found at: {run_file}"
            )

        import torch

        torch.set_num_threads(self.threads)

        model_path = str(self.model_dir)

        if model_path not in sys.path:
            sys.path.insert(0, model_path)

        mithi_module = importlib.import_module("run")
        Mithi = mithi_module.Mithi

        self.tts = Mithi(device=device)
        self.loaded = True

    def unload(self) -> None:
        self.tts = None
        self.loaded = False

    def get_languages(self) -> list[str]:
        return self.LANGUAGES.copy()

    def get_voices(
        self, language: str | None = None
    ) -> list[VoiceInfo]:

        if language is None:
            return self.VOICES.copy()

        return [
            voice
            for voice in self.VOICES
            if language in voice.supported_languages
        ]

    def synthesize(
        self,
        text: str,
        language: str,
        voice: str,
    ) -> Any:

        if not self.loaded or self.tts is None:
            raise RuntimeError("Mithi model is not loaded.")

        if language not in self.LANGUAGES:
            raise ValueError(
                f"Unsupported language: {language}"
            )

        available_voices = {
            item.voice_id for item in self.get_voices(language)
        }

        if voice not in available_voices:
            raise ValueError(
                f"Voice '{voice}' is not available for '{language}'."
            )

        waveform = self.tts.synthesize(
            text,
            lang=language,
            voice=voice
        )

        return AudioResult(
            waveform=waveform,
            sample_rate=self.sample_rate,
            channels=1
        )

    def save(
        self,
        audio: Any,
        output_path: Path,
    ) -> None:

        if self.tts is None:
            raise RuntimeError("Mithi model is not loaded.")

        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        self.tts.save(audio, str(output_path))

    @property
    def sample_rate(self) -> int:
        return 24000
