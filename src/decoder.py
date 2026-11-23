import json

from llm_sdk import Small_LLM_Model

from src.models import Function, FunctionCall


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


def mask_names_logits(logits: list[float],
                      generated_text: str,
                      names: list[str],
                      vocab: dict[int, str]) -> list[float]:
    """Hide every token that cannot lead to a valid function name.

    A token is allowed when the text generated so far plus the token's
    text is still the beginning of at least one name. Token IDs that are
    not in the vocabulary are never allowed.

    Args:
        logits: Scores from the model, one per token ID.
        generated_text: Text of the name generated so far.
        names: Names of the available functions.
        vocab: Text of each token ID, from load_vocab.

    Returns:
        A new list with the same scores for allowed tokens and -inf for
        every other token. The input list is not changed.
    """
    masked_logits: list[float] = []
    for token_id, score in enumerate(logits):
        if token_id not in vocab:
            masked_logits.append(float("-inf"))
            continue
        text_candidate = generated_text + vocab[token_id]
        if not any(name.startswith(text_candidate) for name in names):
            score = float("-inf")
        masked_logits.append(score)
    return masked_logits


def generate_name(model: Small_LLM_Model,
                  context: str,
                  functions: list[Function],
                  vocab: dict[int, str]) -> str:
    """Let the model choose the function name for a request.

    Generate one token at a time: at each step, mask the logits
    so that only tokens leading to a valid name remain, and
    pick the highest score. Stop when no token is allowed or
    when the token limit (the length of the longest name) is reached.

    Args:
        model: Loaded language model used to encode and score.
        context: Context text from create_context, ending with {"name": ".
        functions: Functions loaded from the definitions file; the name
            and description of each one are listed in the context.
        vocab: Text of each token ID, from load_vocab.

    Returns:
        The name of one of the given functions. The mask guarantees that
        the generated text is always a complete, existing name.
    """
    names: list[str] = [function.name for function in functions]
    limit: int = len(max(names, key=len))
    context_ids: list[int] = model.encode(context).tolist()[0]
    generated_ids: list[int] = []
    generated_name: str = ""
    while len(generated_ids) < limit:
        input_ids = context_ids + generated_ids
        logits = model.get_logits_from_input_ids(input_ids)
        masked_logits = mask_names_logits(logits, generated_name, names, vocab)
        max_logit = max(masked_logits)
        if max_logit == float("-inf"):
            break
        next_id = masked_logits.index(max_logit)
        generated_ids.append(next_id)
        generated_name += vocab[next_id]
    return generated_name


def generate_parameters(
        model: Small_LLM_Model,
        context: str,
        function: Function,
        vocab: dict[int, str]) -> dict[str, str | float | bool]:
    """Let the model generate a value for each parameter of a function.

    For each parameter, write its key into the context, generate the value
    with the mask of its type, then add the value to the context so the
    next parameter sees it.

    Args:
        model: Loaded language model used to encode and score.
        context: Context text ending with "parameters": {, ready for the
            first key.
        function: The function chosen by the model; its parameters give
            the names and types to generate.
        vocab: Text of each token ID, from load_vocab.

    Returns:
        Maps each parameter name to its generated value, with the Python
        type that matches its JSON type.

    Raises:
        ValueError: If a parameter has a type that is not supported.
    """
    parameters: dict[str, str | float | bool] = {}
    for param, type_spec in function.parameters.items():
        if len(parameters) > 0:
            context += ", "
        context += f'"{param}": '
        if type_spec.type == "number":
            value = 0.0  # TODO: generate_number
        elif type_spec.type == "string":
            value = ""  # TODO: generate_string
        elif type_spec.type == "boolean":
            value = False  # TODO: generate_boolean
        else:
            raise ValueError(f"Unknown type: {type_spec.type} on "
                             f"parameter: {param}.")
        parameters[param] = value
        context += json.dumps(value)
    return parameters


def is_number_start(text: str) -> bool:
    """Check whether the text can be the start of a number.

    Args:
        text: Text to validate.

    Returns:
        True if the text can still become a valid number.
    """
    valid = "0123456789.-"
    all_valid = all(c in valid for c in text)
    valid_count = text.count(".") < 2
    valid_negative = "-" not in text[1:]
    return (all_valid and valid_count and valid_negative)


def mask_number_logits(logits: list[float],
                       generated_text: str,
                       vocab: dict[int, str]) -> list[float]:
    """Hide every token that cannot lead to a valid float number.

    ',' or '}' counts as end token if generated number contains
    at least 1 digit. Tokens are valid while generated number is valid.

    Args:
        logits: Scores from the model, one per token ID.
        generated_text: Text of the number generated so far.
        vocab: Text of each token ID, from load_vocab.

    Returns:
        A new list with the same scores for allowed tokens and -inf for
        every other token. The input list is not changed.
    """
    masked_logits: list[float] = []
    for token_id, score in enumerate(logits):
        if token_id not in vocab:
            masked_logits.append(float("-inf"))
            continue
        token_text = vocab[token_id]
        if token_text.startswith((",", "}")):
            allowed = any(c.isdigit() for c in generated_text)
        else:
            allowed = is_number_start(generated_text + token_text)
        if not allowed:
            score = float("-inf")
        masked_logits.append(score)
    return masked_logits


def generate_call(model: Small_LLM_Model,
                  functions: list[Function],
                  prompt: str,
                  vocab: dict[int, str]) -> FunctionCall:
    """Build the complete function call for one request.

    The model chooses the function name, then generates a value for each
    of its parameters.

    Args:
        model: Loaded language model used to encode and score.
        functions: Functions loaded from the definitions file; the name
            and description of each one are listed in the context.
        prompt: Request from user.
        vocab: Text of each token ID, from load_vocab.

    Returns:
        FunctionCall object with request, chosen name and parameter values.
    """
    context: str = create_context(functions, prompt)
    name = generate_name(model, context, functions, vocab)
    context += f'{name}", '
    context += '"parameters": {'
    function = next(f for f in functions if f.name == name)
    parameters = generate_parameters(model, context, function, vocab)
    return FunctionCall(prompt=prompt, name=name, parameters=parameters)
