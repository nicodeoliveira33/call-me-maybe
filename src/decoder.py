import json

from llm_sdk import Small_LLM_Model

from src.models import Function, FunctionCall
from src.masks import (mask_names_logits,
                       mask_number_logits,
                       is_end_token,
                       mask_string_logits,
                       is_string_end)


MAX_NUMBER_TOKENS = 32
EXAMPLE_CONTEXT = (
    "Example:\n"
    "Functions:\n"
    "- fn_count_matches(text: string, pattern: string): "
    "Count how many times a regex pattern appears in a text.\n"
    "\nRequest: Count the uppercase words in 'NASA and ESA launched it'\n"
    '{"name": "fn_count_matches", "parameters": {"text": '
    '"NASA and ESA launched it", "pattern": "[A-Z]+"}}\n\n'
)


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
        The context text: starts with a fixed example of request and answer,
        then one line per function with its name, parameters
        and description, then the user request, ending with {"name": " so
        that the model's next tokens are the name of a function.
    """
    context: str = EXAMPLE_CONTEXT
    context += "Functions:\n"
    for function in functions:
        params = ", ".join(f"{name}: {type_spec.type}"
                           for name, type_spec in function.parameters.items())
        context += f"- {function.name}({params}): {function.description}\n"
    context += f"\nRequest: {prompt}\n"
    context += '{"name": "'
    return context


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


def generate_number(model: Small_LLM_Model,
                    context: str,
                    vocab: dict[int, str]) -> float:
    """Let the model generate the numeric value of one parameter.

    Generate one token at a time, masking the logits with
    mask_number_logits and picking the highest score. Stop when the model
    chooses an end token (see is_end_token), which is not part of the
    number, or when MAX_NUMBER_TOKENS tokens have been generated.

    Args:
        model: Loaded language model used to encode and score.
        context: Context text ending with the parameter's key, e.g.
            "a": , ready for the value.
        vocab: Text of each token ID, from load_vocab.

    Returns:
        The generated number as a float. The mask guarantees that the
        text always has at least one digit, so the conversion never fails.
    """
    context_ids: list[int] = model.encode(context).tolist()[0]
    generated_ids: list[int] = []
    generated_number: str = ""
    while len(generated_ids) < MAX_NUMBER_TOKENS:
        input_ids = context_ids + generated_ids
        logits = model.get_logits_from_input_ids(input_ids)
        masked_logits = mask_number_logits(logits, generated_number, vocab)
        max_logit = max(masked_logits)
        next_id = masked_logits.index(max_logit)
        if is_end_token(vocab[next_id]):
            break
        generated_ids.append(next_id)
        generated_number += vocab[next_id]
    return float(generated_number)


def generate_string(model: Small_LLM_Model,
                    context: str,
                    vocab: dict[int, str],
                    max_string_tokens: int) -> str:
    """Let the model generate the string value of one parameter.

    Args:
        model: Loaded language model used to encode and score.
        context: Context text ending with the parameter's key, e.g.
            "s": , ready for the value.
        vocab: Text of each token ID, from load_vocab.
        max_string_tokens: Limit of generated tokens (2 x length of request).

    Returns:
        The generated value, decoded from JSON into a Python string.
    """
    new_context = context + '"'
    new_context_ids: list[int] = model.encode(new_context).tolist()[0]
    generated_ids: list[int] = []
    generated_string: str = ""
    while len(generated_ids) < max_string_tokens:
        input_ids = new_context_ids + generated_ids
        logits = model.get_logits_from_input_ids(input_ids)
        masked_logits = mask_string_logits(logits,
                                           generated_string,
                                           vocab)
        max_logit = max(masked_logits)
        next_id = masked_logits.index(max_logit)
        if is_string_end(generated_string, vocab[next_id]):
            break
        generated_ids.append(next_id)
        generated_string += vocab[next_id]
    if not is_string_end(generated_string, '"'):
        generated_string = generated_string[:-1]
    value: str = json.loads('"' + generated_string + '"')
    return value


def generate_parameters(
        model: Small_LLM_Model,
        context: str,
        function: Function,
        vocab: dict[int, str],
        max_string_tokens: int) -> dict[str, str | float | bool]:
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
        max_string_tokens: limit of generated tokens (2 x lenght of request).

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
        value: str | float | bool
        if type_spec.type == "number":
            value = generate_number(model, context, vocab)
        elif type_spec.type == "string":
            value = generate_string(model, context, vocab, max_string_tokens)
        elif type_spec.type == "boolean":
            value = False  # TODO: generate_boolean
        else:
            raise ValueError(f"Unknown type: {type_spec.type} on "
                             f"parameter: {param}.")
        parameters[param] = value
        context += json.dumps(value)
    return parameters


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
    max_string_tokens = len(prompt)
    parameters = generate_parameters(model,
                                     context,
                                     function,
                                     vocab,
                                     max_string_tokens)
    return FunctionCall(prompt=prompt, name=name, parameters=parameters)
