
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


@dataclass
class AudioResult:
    waveform: np.ndarray
    sample_rate: int
    channels: int = 1



@dataclass(frozen=True)
class VoiceInfo:
    """Metadata describing a voice supported by a TTS model."""

    voice_id: str
    name: str
    gender: str
    supported_languages: list[str]


class BaseTTSModel(ABC):
    """
    Common interface that every TTS model adapter must implement.
    """

    def __init__(self):
        self.loaded = False

    @abstractmethod
    def load(self, device: str = "cpu") -> None:
        """Load the model into memory."""
        pass

    @abstractmethod
    def get_languages(self) -> list[str]:
        """Return the languages supported by this model."""
        pass

    @abstractmethod
    def get_voices(
        self, language: str | None = None
    ) -> list[VoiceInfo]:
        """Return all voices, optionally filtered by language."""
        pass

    @abstractmethod
    def synthesize(
        self,
        text: str,
        language: str,
        voice: str,
    ) -> Any:
        """Convert text into audio."""
        pass

    @abstractmethod
    def save(
        self,
        audio: Any,
        output_path: Path,
    ) -> None:
        """Save generated audio to a file."""
        pass

    def unload(self) -> None:
        """Release model resources."""
        self.loaded = False

    @property
    @abstractmethod
    def sample_rate(self) -> int:
        """Return the sample rate of generated audio."""
        pass
