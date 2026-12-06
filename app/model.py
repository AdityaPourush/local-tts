
import time
import numpy as np
import soundfile as sf
import torch

from kokoro import KPipeline


class KokoroTTS:

    SAMPLE_RATE = 24000

    def __init__(self):
        print("Loading Kokoro model...")

        self.device = "cpu"

        # Initialize the English TTS pipeline.
        self.pipeline = KPipeline(lang_code="a")

        print("Kokoro model loaded successfully!")

    def generate(self, text: str, output_path: str, voice: str = "af_heart",
                 speed: float = 1.0):

        start_time = time.perf_counter()

        audio_chunks = []

        # Generate speech chunk by chunk.
        with torch.inference_mode():
            generator = self.pipeline(
                text,
                voice=voice,
                speed=speed
            )

            for graphemes, phonemes, audio in generator:
                print(f"Processing: {graphemes}")
                print(f"Phonemes: {phonemes}")

                audio_chunks.append(
                    audio.detach().cpu().numpy()
                )

        if not audio_chunks:
            raise ValueError("No audio was generated.")

        # Combine all generated chunks into one waveform.
        final_audio = np.concatenate(audio_chunks)

        # Save the waveform as a WAV file.
        sf.write(
            output_path,
            final_audio,
            self.SAMPLE_RATE
        )

        generation_time = time.perf_counter() - start_time
        audio_duration = len(final_audio) / self.SAMPLE_RATE

        print(f"Audio saved: {output_path}")
        print(f"Audio duration: {audio_duration:.2f} seconds")
        print(f"Generation time: {generation_time:.2f} seconds")

        return {
            "output_path": output_path,
            "audio_duration": audio_duration,
            "generation_time": generation_time
        }
