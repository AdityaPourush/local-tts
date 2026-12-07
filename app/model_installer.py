
from huggingface_hub import snapshot_download

from app.registry import get_model_info, list_models


class ModelInstaller:
    """
    Handles downloading and installing TTS models.
    """

    def install_model(self, model_id: str) -> None:
        info = get_model_info(model_id)

        if info.is_installed:
            print(f"Model '{model_id}' is already installed.")
            return

        # Extract repository ID from Hugging Face URL
        repo_id = info.source.replace(
            "https://huggingface.co/", ""
        ).strip("/")

        print(f"Installing {info.name}...")
        print(f"Source: {info.source}")
        print(f"Destination: {info.model_dir}")

        info.model_dir.mkdir(parents=True, exist_ok=True)

        snapshot_download(
            repo_id=repo_id,
            local_dir=str(info.model_dir),
        )

        if not info.is_installed:
            raise RuntimeError(
                f"Installation incomplete for '{model_id}'. "
                "Some required files are missing."
            )

        print(f"\n{info.name} installed successfully!")

    def list_installation_status(self):
        for info in list_models():
            status = (
                "Installed" if info.is_installed
                else "Not installed"
            )

            print(f"{info.model_id}: {status}")
