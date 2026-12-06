
from pathlib import Path

from app.model import KokoroTTS


def main():
    output_dir = Path("generated")
    output_dir.mkdir(exist_ok=True)

    tts = KokoroTTS()

    text = """
    Hello! Welcome to my local text to speech application.
    This speech is being generated entirely on my computer.
    """

    result = tts.generate(
        text=text,
        output_path=str(output_dir / "hello.wav"),
        voice="af_heart",
        speed=1.0
    )

    print("\nGeneration completed!")
    print(result)


if __name__ == "__main__":
    main()
