from rag.memory import append_history

########## LIMITES DE L'HISTORIQUE ##########

# Les anciens echanges doivent sortir du contexte quand la limite est atteinte.
def test_append_history_keeps_only_latest_turns():
    history = ""
    for index in range(4):
        history = append_history(
            history,
            f"question {index}",
            f"réponse {index}",
            max_turns=2,
            max_chars=1000,
        )

    assert "question 0" not in history
    assert "question 1" not in history
    assert "question 2" in history
    assert "question 3" in history


def test_append_history_respects_character_limit():
    history = append_history(
        "",
        "question très longue",
        "réponse très longue",
        max_turns=4,
        max_chars=20,
    )

    assert len(history) <= 20
