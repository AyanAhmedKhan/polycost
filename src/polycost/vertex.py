"""Vertex AI backend -- exact token counts using Google Cloud credentials.

Same ``countTokens`` capability as the Gemini Developer API, reached through
Vertex instead:

    POST https://{location}-aiplatform.googleapis.com/v1
         /projects/{project}/locations/{location}
         /publishers/google/models/{model}:countTokens

The difference is authentication.  Vertex uses OAuth2 bearer tokens derived
from Google Cloud credentials -- typically a service-account JSON -- rather
than an API key.

**polycost never opens that file.**  ``google-auth`` locates it from
``$GOOGLE_APPLICATION_CREDENTIALS``, signs the JWT, exchanges it for a
short-lived access token and refreshes it.  The private key stays between the
file and that library; nothing here reads, logs or copies it.

Setup::

    pip install "polycost[vertex]"
    setx GOOGLE_APPLICATION_CREDENTIALS "C:\\path\\to\\service-account.json"

Application Default Credentials work too, so ``gcloud auth
application-default login`` is a valid alternative to a key file -- and the
better option where it is available, since it involves no long-lived secret
on disk at all.
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

from .counters import CalibratedCounter

#: Vertex requires the broad cloud-platform scope for aiplatform calls.
SCOPES = ("https://www.googleapis.com/auth/cloud-platform",)

DEFAULT_LOCATION = "us-central1"
DEFAULT_CONTEXT_WINDOW = 32_768

#: Fallback context windows, used only when the API does not report one.
#: Verified against Google's model docs on 2026-08-22; override per model with
#: ``register_vertex_models(..., context_windows={...})`` if these drift.
KNOWN_CONTEXT_WINDOWS = {
    "gemini-2.5-pro": 1_048_576,
    "gemini-2.5-flash": 1_048_576,
    "gemini-2.5-flash-lite": 1_048_576,
    "gemini-2.0-flash": 1_048_576,
    "gemini-2.0-flash-lite": 1_048_576,
}


class VertexError(RuntimeError):
    """A Vertex AI request failed."""


class VertexAuthError(VertexError):
    """Credentials are missing, malformed or lack the required role."""


class VertexClient:
    """Vertex AI client for token counting.

    Args:
        project: GCP project id. Defaults to the project embedded in the
            credentials, which for a service-account file is its own project.
        location: Vertex region. Must match a region where the model is served.
        credentials: a pre-built ``google.auth`` credentials object. Left None,
            Application Default Credentials are discovered from the
            environment.
        api_host_template: override if the regional host format changes.
    """

    def __init__(
        self,
        project: str | None = None,
        location: str = DEFAULT_LOCATION,
        credentials: Any = None,
        timeout: float = 60.0,
        max_retries: int = 4,
        api_host_template: str = "https://{location}-aiplatform.googleapis.com",
    ) -> None:
        self.location = location
        self.timeout = timeout
        self.max_retries = max_retries
        self.api_host_template = api_host_template
        self._credentials = credentials
        self._project = project
        self._auth_request: Any = None

    # --- credentials ------------------------------------------------------

    def _ensure_credentials(self) -> None:
        """Resolve Application Default Credentials, once.

        Deliberately delegated to google-auth: it reads the key file, signs the
        assertion and manages refresh. polycost never sees the private key.
        """
        if self._credentials is not None and self._auth_request is not None:
            return
        try:
            import google.auth
            import google.auth.transport.requests
        except ImportError as exc:
            raise VertexAuthError(
                "Vertex AI support needs google-auth. "
                'Install: pip install "polycost[vertex]"'
            ) from exc

        if self._credentials is None:
            try:
                creds, detected_project = google.auth.default(scopes=list(SCOPES))
            except Exception as exc:
                raise VertexAuthError(
                    "Could not find Google Cloud credentials. Point "
                    "GOOGLE_APPLICATION_CREDENTIALS at your service-account "
                    "JSON, or run `gcloud auth application-default login`. "
                    f"Underlying error: {exc}"
                ) from exc
            self._credentials = creds
            if self._project is None:
                self._project = detected_project

        if self._project is None:
            raise VertexAuthError(
                "No GCP project id. Pass project= explicitly or set "
                "GOOGLE_CLOUD_PROJECT."
            )
        self._auth_request = google.auth.transport.requests.Request()

    @property
    def project(self) -> str:
        self._ensure_credentials()
        assert self._project is not None
        return self._project

    def _access_token(self) -> str:
        """A valid bearer token, refreshed by google-auth as needed."""
        self._ensure_credentials()
        creds = self._credentials
        if not creds.valid:
            try:
                creds.refresh(self._auth_request)
            except Exception as exc:
                raise VertexAuthError(
                    f"Could not obtain an access token: {exc}. Check that the "
                    "service account is enabled and the key has not been revoked."
                ) from exc
        return creds.token

    # --- transport --------------------------------------------------------

    def _endpoint(self, model: str) -> str:
        host = self.api_host_template.format(location=self.location)
        model_path = urllib.parse.quote(model)
        return (
            f"{host}/v1/projects/{self.project}/locations/{self.location}"
            f"/publishers/google/models/{model_path}:countTokens"
        )

    def _post(self, url: str, payload: dict) -> Any:
        data = json.dumps(payload).encode("utf-8")
        last: Exception | None = None

        for attempt in range(self.max_retries + 1):
            headers = {
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self._access_token()}",
            }
            req = urllib.request.Request(url, data=data, headers=headers)
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    return json.loads(resp.read().decode("utf-8"))
            except urllib.error.HTTPError as exc:
                body = exc.read().decode("utf-8", "replace")[:400]
                if exc.code == 401:
                    # Token may have expired mid-flight; one refresh and retry.
                    if attempt < self.max_retries:
                        self._credentials = None
                        last = exc
                        continue
                    raise VertexAuthError(f"Vertex rejected the token: {body}") from exc
                if exc.code == 403:
                    raise VertexAuthError(
                        "Vertex denied the request (403). The service account "
                        "likely lacks the Vertex AI User role "
                        "(roles/aiplatform.user), or the Vertex AI API is not "
                        f"enabled on this project. Response: {body}"
                    ) from exc
                if exc.code == 404:
                    raise VertexError(
                        f"Model not found at {self.location!r} (404). Not every "
                        "model is served in every region; try location='us-central1' "
                        f"or 'global'. Response: {body}"
                    ) from exc
                if exc.code == 429 and attempt < self.max_retries:
                    time.sleep(min(60, 5 * 2**attempt))
                    last = exc
                    continue
                if exc.code >= 500 and attempt < self.max_retries:
                    time.sleep(2**attempt)
                    last = exc
                    continue
                raise VertexError(f"countTokens failed ({exc.code}): {body}") from exc
            except urllib.error.URLError as exc:
                if attempt < self.max_retries:
                    time.sleep(2**attempt)
                    last = exc
                    continue
                raise VertexError(f"could not reach {url}: {exc.reason}") from exc

        raise VertexError(f"countTokens failed after {self.max_retries} retries: {last}")

    # --- token counting ---------------------------------------------------

    def count_tokens(self, model: str, text: str) -> int:
        """Exact token count for ``text`` under ``model``."""
        payload = {"contents": [{"role": "user", "parts": [{"text": text}]}]}
        resp = self._post(self._endpoint(model), payload)
        total = resp.get("totalTokens")
        if total is None:
            raise VertexError(f"{model} returned no totalTokens: {resp}")
        return int(total)


class VertexCounter(CalibratedCounter):
    """Counts tokens for one Vertex-served model."""

    def __init__(
        self,
        client: VertexClient,
        model: str,
        batch: bool = True,
        batch_size: int = 50,
    ) -> None:
        super().__init__(batch=batch, batch_size=batch_size)
        self.client = client
        self.model = model

    def _raw_count(self, text: str) -> int:
        return self.client.count_tokens(self.model, text)


def register_vertex_models(
    models: list[str],
    *,
    project: str | None = None,
    location: str = DEFAULT_LOCATION,
    context_windows: dict[str, int] | None = None,
    credentials: Any = None,
) -> list[str]:
    """Register Vertex-served models so :func:`polycost.audit` can use them.

    Args:
        models: bare model ids, e.g. ``["gemini-2.5-flash"]``.
        project: GCP project; defaults to the credentials' own project.
        location: Vertex region.
        context_windows: explicit overrides, taking precedence over
            :data:`KNOWN_CONTEXT_WINDOWS`.

    Returns:
        Registered names, each prefixed ``vertex/``.
    """
    from .pricing import ModelSpec, register_model

    client = VertexClient(project=project, location=location, credentials=credentials)
    set_default_client(client)
    overrides = context_windows or {}

    registered = []
    for model in models:
        window = (
            overrides.get(model)
            or KNOWN_CONTEXT_WINDOWS.get(model)
            or DEFAULT_CONTEXT_WINDOW
        )
        spec = ModelSpec(
            name=f"vertex/{model}",
            provider="vertex",
            context_window=window,
            tokenizer_kind="vertex",
            tokenizer_id=model,
            # Vertex pricing is tiered and region-dependent; an invented number
            # would be worse than a blank column.
            price_in=None,
            price_out=None,
        )
        register_model(spec)
        registered.append(spec.name)
    return registered


#: Client used when a spec says ``tokenizer_kind="vertex"``.
_default_client: VertexClient | None = None


def set_default_client(client: VertexClient | None) -> None:
    global _default_client
    _default_client = client


def get_default_client() -> VertexClient:
    global _default_client
    if _default_client is None:
        _default_client = VertexClient()
    return _default_client


def has_credentials() -> bool:
    """Whether Google Cloud credentials resolve, without revealing them."""
    try:
        get_default_client()._ensure_credentials()
        return True
    except VertexAuthError:
        return False
