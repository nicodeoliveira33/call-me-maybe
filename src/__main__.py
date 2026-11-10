import sys
import json

from pydantic import ValidationError

from src.files import load_functions, load_prompts


def main() -> None:
    """."""
    try:
        functions = load_functions("data/input/functions_definition.json")
        prompts = load_prompts("data/input/function_calling_tests.json")
    except OSError as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)
    except json.JSONDecodeError as e:
        print(f"Error: Invalid JSON text: {e}", file=sys.stderr)
        sys.exit(1)
    except ValidationError as e:
        print(f"Error: Invalid data structure: {e}", file=sys.stderr)
        sys.exit(1)
    print(functions)
    print(prompts)


if __name__ == "__main__":
    main()
