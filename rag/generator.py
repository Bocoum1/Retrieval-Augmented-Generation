import json

import requests

from rag.config import settings


class GenerationError(RuntimeError):
    """Raised when the local generation service cannot return an answer."""


########## APPEL AU SERVEUR OLLAMA ##########

# Meme format de requete pour une reponse complete ou une reponse en flux.
def _payload(prompt: str, model: str, *, stream: bool) -> dict:
    return {
        "model": model,
        "prompt": prompt,
        "stream": stream,
        "options": {"temperature": settings.ollama_temperature},
    }


def _post_to_ollama(prompt: str, model: str, *, stream: bool):
    try:
        response = requests.post(
            settings.ollama_url,
            json=_payload(prompt, model, stream=stream),
            timeout=settings.ollama_timeout_seconds,
            stream=stream,
        )
        response.raise_for_status()
        return response
    # Transformer les erreurs reseau en messages exploitables par l'interface.
    except requests.ConnectionError as exc:
        raise GenerationError(
            "Ollama est inaccessible. Vérifie que `ollama serve` est lancé."
        ) from exc
    except requests.Timeout as exc:
        raise GenerationError("Ollama n'a pas répondu dans le délai prévu.") from exc
    except requests.RequestException as exc:
        raise GenerationError(f"Erreur retournée par Ollama : {exc}") from exc


########## REPONSE COMPLETE ##########

# Cette fonction est celle utilisee par le pipeline actuel.
def generate_answer(prompt: str, model: str | None = None) -> str:
    selected_model = model or settings.ollama_model
    response = _post_to_ollama(prompt, selected_model, stream=False)

    try:
        answer = response.json()["response"].strip()
    except (KeyError, TypeError, ValueError) as exc:
        raise GenerationError("La réponse reçue depuis Ollama est invalide.") from exc

    if not answer:
        raise GenerationError("Ollama a retourné une réponse vide.")
    return answer


########## REPONSE EN FLUX ##########

# Variante disponible, mais non branchee dans l'interface actuelle.
def stream_answer(prompt: str, model: str | None = None):
    selected_model = model or settings.ollama_model
    response = _post_to_ollama(prompt, selected_model, stream=True)

    # Chaque ligne JSON peut contenir un fragment de texte, pas forcement un mot entier.
    for line in response.iter_lines():
        if not line:
            continue
        try:
            data = json.loads(line.decode("utf-8"))
            token = data.get("response", "")
            if token:
                yield token
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise GenerationError("Flux de réponse Ollama invalide.") from exc
