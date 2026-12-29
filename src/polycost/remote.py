"""Look up ``backend/model`` names, registering them on first use."""

from __future__ import annotations

from .pricing import ModelSpec, get_model, is_registered


def resolve_model(name: str) -> ModelSpec:
    """A registered model, or one a network backend can describe.

    ``deepinfra/...``, ``gemini/...``, ``ollama/...`` and ``vertex/...`` names
    are registered with that backend's default client the first time they are
    used. Anything else must already be registered.
    """
    prefix, _, model = name.partition("/")
    if is_registered(name) or not model:
        return get_model(name)
    if prefix == "deepinfra":
        from .deepinfra import register_deepinfra_models as register
    elif prefix == "gemini":
        from .gemini import register_gemini_models as register
    elif prefix == "ollama":
        from .ollama import register_cloud_models as register
    elif prefix == "vertex":
        from .vertex import register_vertex_models as register
    else:
        return get_model(name)
    (registered,) = register([model])
    return get_model(registered)
