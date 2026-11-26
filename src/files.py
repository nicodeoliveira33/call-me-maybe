import json
from pathlib import Path

from src.models import Function, Prompt, FunctionCall


def load_functions(file_path: str) -> list[Function]:
    """Read JSON file and return its validated functions.

    Args:
        file_path: Path to JSON file to read and validate.

    Returns:
        List of validated Function objects.

    Raises:
        OSError: If file doesn't exist or can't be read.
        json.JSONDecodeError: If the file has invalid JSON content.
        ValueError: If the list has no elements or if content is not a list.
        ValidationError: If an element is rejected by the pydantic model.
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
        OSError: If file doesn't exist or can't be read.
        json.JSONDecodeError: If the file has invalid JSON content.
        ValueError: If the list has no elements or if content is not a list.
        ValidationError: If an element is rejected by the pydantic model.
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


def save_calls(output_path: str, function_calls: list[FunctionCall]) -> None:
    """Write the function calls to a JSON file.

    Create the parent folder if it does not exist, then write all calls
    as one JSON array, overwriting the file if it already exists.

    Args:
        output_path: Path of the JSON file to write.
        function_calls: Function calls to save, one per processed request.

    Raises:
        OSError: If the folder cannot be created or the file cannot be
            written.
    """
    calls = [call.model_dump() for call in function_calls]
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as file:
        json.dump(calls, file, indent=2)
