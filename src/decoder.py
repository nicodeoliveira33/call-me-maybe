import json


def load_vocab(path: str) -> dict[int, str]:
    """Load the vocabulary and map each token ID to its text.

    Args:
        path: Path to JSON vocabulary file.

    Returns:
        Dict mapping each token ID to its text, with real spaces and newlines.
    """
    id_to_text: dict[int, str] = {}
    with open(path) as f:
        vocab_data = json.load(f)
    for text, token_id in vocab_data.items():
        clean_text = text.replace("Ġ", " ").replace("Ċ", "\n")
        id_to_text[token_id] = clean_text
    return id_to_text
