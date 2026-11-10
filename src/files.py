import json

from src.models import Function, Prompt


def load_functions(file_path: str) -> list[Function]:
    """Read JSON file and return its validated functions.

    Args:
        file_path: Path to JSON file to read and validate.

    Returns:
        List of validated Function objects.
    """
    with open(file_path) as f:
        data = json.load(f)
    functions: list[Function] = []
    for function in data:
        functions.append(Function.model_validate(function))
    return functions


def load_prompts(file_path: str) -> list[Prompt]:
    """Read JSON file and return its validated prompts.

    Args:
        file_path: Path to JSON file to read and validate.

    Returns:
        List of validated Prompt objects.
    """
    with open(file_path) as f:
        data = json.load(f)
    prompts: list[Prompt] = []
    for prompt in data:
        prompts.append(Prompt.model_validate(prompt))
    return prompts
