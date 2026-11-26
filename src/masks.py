def is_string_start(text: str) -> bool:
    """Check whether the text can be the start of a JSON string's content.

    The text is the part between the quotes. A backslash must be followed
    by a valid escape character; an unescaped quote or a real line break
    is never allowed. A backslash at the end is accepted, because the
    next token can still complete the escape.

    Args:
        text: Content of the string generated so far, without quotes.

    Returns:
        True if the text can still become valid string content.
    """
    escaped: bool = False
    valid_escapes: str = "\"\\/ntrbf"
    for c in text:
        if escaped:
            if c not in valid_escapes:
                return False
            escaped = False
        elif c == "\\":
            escaped = True
        elif c == '"' or c == "\n":
            return False
    return True


def is_string_end(generated_text: str, token_text: str) -> bool:
    """Check whether a token closes the JSON string.

    A token that starts with '"' closes a string, except when it comes after a
    backslash still waiting for its escape character.

    Args:
        generated_text: Content of the string generated so far, without quotes.
        token_text: Text of candidate token.

    Returns:
        True if token_text closes a string.
    """
    return (token_text.startswith('"')
            and not is_string_start(generated_text + '"'))


def is_end_token(text: str) -> bool:
    """Check whether a token's text ends a value.

    Args:
        text: Text of token.

    Returns:
        True if token text starts with ',' or '}'.
    """
    return text.startswith((",", "}"))


def is_integer_start(text: str) -> bool:
    """Check whether the text can be the start of an integer number.

    Args:
        text: Text to validate.

    Returns:
        True if the text can still become a valid integer number.
    """
    valid = "0123456789-"
    all_valid = all(c in valid for c in text)
    valid_negative = "-" not in text[1:]
    return (all_valid and valid_negative)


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


def mask_names_logits(logits: list[float],
                      generated_text: str,
                      names: list[str],
                      vocab: dict[int, str]) -> list[float]:
    """Hide every token that cannot lead to one of the given choices.

    A token is allowed if the generated text plus the token is still
    the start of at least one name. When the generated text is already
    a complete name, a token starting with a closing quote (") is also
    allowed, so the model can stop at a name that is the start of a
    longer one (e.g. "fn_get" and "fn_get_square_root").

    Args:
        logits: Raw scores from the model, indexed by token ID.
        generated_text: Text generated so far for this value.
        names: Valid choices the generated text must match.
        vocab: Mapping from token ID to token text.

    Returns:
        A new list of the same length as logits, with every disallowed
        token (and every ID not in the vocab) set to -inf.
    """
    masked_logits: list[float] = []
    for token_id, score in enumerate(logits):
        if token_id not in vocab:
            masked_logits.append(float("-inf"))
            continue
        token_text: str = vocab[token_id]
        text_candidate = generated_text + token_text
        allowed = (any(name.startswith(text_candidate) for name in names)
                   or (generated_text in names and token_text.startswith('"')))
        if not allowed:
            score = float("-inf")
        masked_logits.append(score)
    return masked_logits


def mask_number_logits(logits: list[float],
                       generated_text: str,
                       vocab: dict[int, str]) -> list[float]:
    """Hide every token that cannot lead to a valid float number.

    An end token (see is_end_token) finishes the number and is allowed
    only once the number has at least one digit. Any other token is
    allowed while is_number_start accepts the number generated so far
    plus the token's text.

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
        if is_end_token(token_text):
            allowed = any(c.isdigit() for c in generated_text)
        else:
            allowed = is_number_start(generated_text + token_text)
        if not allowed:
            score = float("-inf")
        masked_logits.append(score)
    return masked_logits


def mask_integer_logits(logits: list[float],
                        generated_number: str,
                        vocab: dict[int, str]) -> list[float]:
    """Hide every token that cannot lead to a valid integer number.

    An end token (see is_end_token) finishes the number and is allowed
    only once the number has at least one digit. Any other token is
    allowed while is_integer_start accepts the number generated so far
    plus the token's text.

    Args:
        logits: Scores from the model, one per token ID.
        generated_number: Text of the number generated so far.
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
        if is_end_token(token_text):
            allowed = any(c.isdigit() for c in generated_number)
        else:
            allowed = is_integer_start(generated_number + token_text)
        if not allowed:
            score = float("-inf")
        masked_logits.append(score)
    return masked_logits


def mask_string_logits(logits: list[float],
                       generated_text: str,
                       vocab: dict[int, str]) -> list[float]:
    """Hide every token that cannot lead to a valid string.

    A token that closes the string (see is_string_end) is always allowed,
    so an empty string is valid. Any other token is allowed while
    is_string_start accepts the string generated so far plus the token's
    text. Token IDs that are not in the vocabulary are never allowed.

    Args:
        logits: Scores from the model, one per token ID.
        generated_text: Text of the string generated so far, without quotes.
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
        allowed = (is_string_end(generated_text, token_text)
                   or is_string_start(generated_text + token_text))
        if not allowed:
            score = float("-inf")
        masked_logits.append(score)
    return masked_logits
