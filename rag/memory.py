from rag.config import settings


def append_history(
    history: str,
    user_msg: str,
    assistant_msg: str,
    *,
    max_turns: int | None = None,
    max_chars: int | None = None,
) -> str:
    """Append one exchange while keeping only a small, bounded history."""
    turn_limit = max_turns or settings.max_history_turns
    char_limit = max_chars or settings.max_history_chars
    new_turn = f"Utilisateur: {user_msg}\nAssistant: {assistant_msg}".strip()

    turns = [turn for turn in history.split("\n\n") if turn.strip()]
    turns.append(new_turn)
    bounded = "\n\n".join(turns[-turn_limit:])

    if len(bounded) <= char_limit:
        return bounded

    return bounded[-char_limit:].lstrip()
