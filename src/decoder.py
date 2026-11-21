import json

from llm_sdk import Small_LLM_Model

from src.models import Function

END_OF_TEXT_ID = 151643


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


def generate_text(model: Small_LLM_Model,
                  prompt: str,
                  max_new_tokens: int) -> str:
    """Continue a prompt with greedy decoding, one token at a time.

    At each step the model receives the prompt plus every token generated
    so far, and the token with the highest logit is appended. Generation
    stops when the model chooses the end-of-text token or when
    max_new_tokens tokens have been generated.

    Args:
        model: Loaded language model used to encode, score and decode.
        prompt: Text the model continues.
        max_new_tokens: Maximum number of tokens to generate.

    Returns:
        The generated continuation only, without the prompt and without
        the end-of-text token.
    """
    prompt_ids: list[int] = model.encode(prompt).tolist()[0]
    generated_ids: list[int] = []
    while len(generated_ids) < max_new_tokens:
        input_ids = prompt_ids + generated_ids
        logits = model.get_logits_from_input_ids(input_ids)
        max_logit = max(logits)
        next_id = logits.index(max_logit)
        if next_id == END_OF_TEXT_ID:
            break
        generated_ids.append(next_id)
    generated_text = model.decode(generated_ids)
    return generated_text


def create_context(functions: list[Function], prompt: str) -> str:
    """Create context with request and functions available for the prompt.

    Args:
        functions: Functions loaded from the definitions file; the name
            and description of each one are listed in the context.
        prompt: Request from user.

    Returns:
        The context text: one line per function with its name and
        description, then the user request, ending with {"name": " so
        that the model's next tokens are the name of a function.
    """
    context: str = "Functions:\n"
    for function in functions:
        context += f"- {function.name}: {function.description}\n"
    context += f"\nRequest: {prompt}\n"
    context += '{"name": "'
    return context
