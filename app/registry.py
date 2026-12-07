
import json
from dataclasses import dataclass
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
REGISTRY_PATH = PROJECT_ROOT / "models" / "registry.json"


@dataclass
class ModelInfo:
    model_id: str
    name: str
    description: str
    size: str
    license: str
    source: str
    model_dir: Path
    adapter_module: str
    adapter_class: str
    languages: list[str]
    required_files: list[str]

    @property
    def is_installed(self) -> bool:
        return (
            self.model_dir.is_dir()
            and all(
                (self.model_dir / filename).is_file()
                for filename in self.required_files
            )
        )


def load_registry() -> dict[str, ModelInfo]:
    if not REGISTRY_PATH.exists():
        raise FileNotFoundError(
            f"Model registry not found: {REGISTRY_PATH}"
        )

    with REGISTRY_PATH.open("r", encoding="utf-8") as file:
        data = json.load(file)

    models = {}

    for item in data.get("models", []):
        model_id = item["id"]

        if model_id in models:
            raise ValueError(
                f"Duplicate model ID in registry: {model_id}"
            )

        adapter = item["adapter"]

        models[model_id] = ModelInfo(
            model_id=model_id,
            name=item["name"],
            description=item["description"],
            size=item["size"],
            license=item["license"],
            source=item["source"],
            model_dir=PROJECT_ROOT / item["directory"],
            adapter_module=adapter["module"],
            adapter_class=adapter["class"],
            languages=item["languages"],
            required_files=item["required_files"],
        )

    return models


def get_model_info(model_id: str) -> ModelInfo:
    models = load_registry()

    if model_id not in models:
        raise ValueError(f"Unknown model: {model_id}")

    return models[model_id]


def list_models() -> list[ModelInfo]:
    return list(load_registry().values())
