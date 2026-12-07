
import importlib

from app.adapters.base import BaseTTSModel
from app.registry import get_model_info, list_models


class ModelManager:

    def __init__(self):
        self.loaded_models: dict[str, BaseTTSModel] = {}

    def create_adapter(self, model_id: str) -> BaseTTSModel:
        info = get_model_info(model_id)

        module = importlib.import_module(info.adapter_module)
        adapter_class = getattr(module, info.adapter_class)

        return adapter_class(model_dir=info.model_dir)

    def load_model(
        self,
        model_id: str,
        device: str = "cpu",
    ) -> BaseTTSModel:

        if model_id in self.loaded_models:
            return self.loaded_models[model_id]

        info = get_model_info(model_id)

        if not info.is_installed:
            raise FileNotFoundError(
                f"Model '{model_id}' is not installed."
            )

        adapter = self.create_adapter(model_id)
        adapter.load(device=device)

        self.loaded_models[model_id] = adapter

        return adapter

    def get_model(self, model_id: str) -> BaseTTSModel:
        if model_id not in self.loaded_models:
            raise ValueError(
                f"Model '{model_id}' is not loaded."
            )

        return self.loaded_models[model_id]

    def unload_model(self, model_id: str) -> None:
        model = self.loaded_models.pop(model_id, None)

        if model is not None:
            model.unload()

    def list_available_models(self):
        return list_models()

    def list_loaded_models(self) -> list[str]:
        return list(self.loaded_models.keys())
