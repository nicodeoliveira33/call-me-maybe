import json

from src.models import Function, Prompt


def load_functions(file_path: str) -> list[Function]:
    """Read JSON file and return its validated functions.

    Args:
        file_path: Path to JSON file to read and validate.

    Returns:
        List of validated Function objects.

    Raises:
        ValueError: If the list has no elements or if content is not a list.
    """
    with open(file_path) as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError(f"content in {file_path} must be a list")
    functions: list[Function] = []
    for function in data:
        functions.append(Function.model_validate(function))
    if not functions:
        raise ValueError(f"no functions found in {file_path}")
    return functions


def load_prompts(file_path: str) -> list[Prompt]:
    """Read JSON file and return its validated prompts.

    Args:
        file_path: Path to JSON file to read and validate.

    Returns:
        List of validated Prompt objects.

    Raises:
        ValueError: If the list has no elements or if content is not a list.
    """
    with open(file_path) as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError(f"content in {file_path} must be a list")
    prompts: list[Prompt] = []
    for prompt in data:
        prompts.append(Prompt.model_validate(prompt))
    if not prompts:
        raise ValueError(f"no prompts found in {file_path}")
    return prompts
