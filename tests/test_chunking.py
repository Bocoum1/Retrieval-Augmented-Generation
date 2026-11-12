import pytest

from rag.chunking import chunk_text

########## CONTROLES DU DECOUPAGE ##########

# Verifier que les mots restent entiers et que deux passages partagent du contexte.
def test_chunk_text_preserves_word_boundaries_and_overlap():
    chunks = chunk_text(
        "alpha beta gamma delta epsilon",
        chunk_size=16,
        overlap=5,
    )

    assert chunks[0] == "alpha beta gamma"
    expected_words = {"alpha", "beta", "gamma", "delta", "epsilon"}
    assert all(word in expected_words for chunk in chunks for word in chunk.split())
    assert set(chunks[0].split()) & set(chunks[1].split())


@pytest.mark.parametrize(
    ("chunk_size", "overlap"),
    [(0, 0), (10, -1), (10, 10), (10, 11)],
)
def test_chunk_text_rejects_invalid_parameters(chunk_size, overlap):
    with pytest.raises(ValueError):
        chunk_text("du texte", chunk_size=chunk_size, overlap=overlap)


def test_chunk_text_returns_empty_list_for_blank_text():
    assert chunk_text(" \n\t ", chunk_size=100, overlap=10) == []
