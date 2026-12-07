
import argparse
from pathlib import Path

from app.audio_writer import AudioWriter
from app.text_processor import chunk_text

from app.registry import get_model_info, list_models
from app.model_installer import ModelInstaller
from app.model_manager import ModelManager


DEFAULT_INPUT = Path("input/input.txt")


def list_models_command(args):
    print("\nAvailable TTS models:\n")

    for model in list_models():
        status = "Installed" if model.is_installed else "Not installed"

        print(f"ID:          {model.model_id}")
        print(f"Name:        {model.name}")
        print(f"Size:        {model.size}")
        print(f"Languages:   {', '.join(model.languages)}")
        print(f"Status:      {status}")
        print("-" * 40)


def install_model_command(args):
    installer = ModelInstaller()
    installer.install_model(args.model_id)


def model_info_command(args):
    model = get_model_info(args.model_id)

    print(f"\nName:        {model.name}")
    print(f"ID:          {model.model_id}")
    print(f"Description: {model.description}")
    print(f"Size:        {model.size}")
    print(f"License:     {model.license}")
    print(f"Source:      {model.source}")
    print(f"Directory:   {model.model_dir}")
    print(f"Installed:   {model.is_installed}")
    print(f"Languages:   {', '.join(model.languages)}")


def list_voices_command(args):
    manager = ModelManager()

    # Create adapter without loading the actual TTS model
    adapter = manager.create_adapter(args.model)

    voices = adapter.get_voices(args.lang)

    if not voices:
        print("No voices found for the requested language.")
        return

    print(f"\nVoices for {args.model}:\n")

    for voice in voices:
        print(f"ID:        {voice.voice_id}")
        print(f"Name:      {voice.name}")
        print(f"Gender:    {voice.gender}")
        print(
            f"Languages: {', '.join(voice.supported_languages)}"
        )
        print("-" * 40)



def generate_command(args):
    manager = ModelManager()

    input_path = Path(args.input)

    if not input_path.is_file():
        raise FileNotFoundError(
            f"Input file not found: {input_path}"
        )

    text = input_path.read_text(encoding="utf-8")

    chunks = chunk_text(text)

    if not chunks:
        raise ValueError("Input file is empty.")

    output_path = Path(args.output)

    print(f"Loading model: {args.model}")

    model = manager.load_model(
        model_id=args.model,
        device=args.device,
    )

    try:
        print(f"Reading text from: {input_path}")
        print(f"Total sentences: {len(chunks)}")
        print(f"Using voice: {args.voice}")

        with AudioWriter(
            output_path,
            sample_rate=model.sample_rate,
        ) as writer:

            for index, sentence in enumerate(chunks, start=1):
                print(
                    f"\nGenerating sentence "
                    f"{index}/{len(chunks)}..."
                )

                audio = model.synthesize(
                    text=sentence,
                    language=args.lang,
                    voice=args.voice,
                )

                with AudioWriter(
                    output_path,
                    sample_rate=model.sample_rate,
                    channels=1,
                ) as writer:

        print("\nAudio generated successfully!")
        print(f"Output: {output_path.resolve()}")

    finally:
        manager.unload_model(args.model)



def main():
    parser = argparse.ArgumentParser(
        prog="local-tts",
        description="Local Text-to-Speech application",
    )

    subparsers = parser.add_subparsers(
        dest="command",
        required=True,
    )

    # models commands
    models_parser = subparsers.add_parser("models")

    models_subparsers = models_parser.add_subparsers(
        dest="models_command",
        required=True,
    )

    models_subparsers.add_parser("list").set_defaults(
        func=list_models_command
    )

    install_parser = models_subparsers.add_parser("install")
    install_parser.add_argument("model_id")
    install_parser.set_defaults(func=install_model_command)

    info_parser = models_subparsers.add_parser("info")
    info_parser.add_argument("model_id")
    info_parser.set_defaults(func=model_info_command)

    # voices commands
    voices_parser = subparsers.add_parser("voices")

    voices_subparsers = voices_parser.add_subparsers(
        dest="voices_command",
        required=True,
    )

    voices_list_parser = voices_subparsers.add_parser("list")
    voices_list_parser.add_argument(
        "--model",
        required=True,
        help="Model ID",
    )
    voices_list_parser.add_argument(
        "--lang",
        help="Filter voices by language",
    )
    voices_list_parser.set_defaults(func=list_voices_command)

    # generate command
    generate_parser = subparsers.add_parser("generate")

    generate_parser.add_argument(
        "--model",
        required=True,
        help="Model ID",
    )
    generate_parser.add_argument(
        "--lang",
        required=True,
        help="Language code, e.g. hi or en",
    )
    generate_parser.add_argument(
        "--voice",
        required=True,
        help="Voice ID",
    )
    generate_parser.add_argument(
        "--input",
        default=str(DEFAULT_INPUT),
        help="Input text file",
    )
    generate_parser.add_argument(
        "--output",
        default="output/speech.wav",
        help="Output audio file",
    )
    generate_parser.add_argument(
        "--device",
        default="cpu",
        help="Inference device",
    )
    generate_parser.set_defaults(func=generate_command)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
