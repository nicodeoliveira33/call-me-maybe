import sys
import json
import argparse

from pydantic import ValidationError

from src.files import load_functions, load_prompts


def main() -> None:
    """Read arguments, load the inputs and output them."""
    args = parse_args()
    try:
        functions = load_functions(args.functions_definition)
        prompts = load_prompts(args.input)
    except OSError as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)
    except json.JSONDecodeError as e:
        print(f"Error: Invalid JSON text: {e}", file=sys.stderr)
        sys.exit(1)
    except ValidationError as e:
        print(f"Error: Invalid data structure: {e}", file=sys.stderr)
        sys.exit(1)
    except ValueError as e:
        print(f"Error: Invalid content in JSON file: {e}", file=sys.stderr)
        sys.exit(1)
    print(functions)
    print(prompts)


def parse_args() -> argparse.Namespace:
    """Read the command line arguments.

    Returns:
        Parsed arguments, with defaults applied.
    """
    parser = argparse.ArgumentParser(description="Translate natural language "
                                     "prompts into functions calls")
    parser.add_argument(
        "--functions_definition",
        default="data/input/functions_definition.json",
        help="functions_definition JSON file to read",
    )
    parser.add_argument(
        "--input",
        default="data/input/function_calling_tests.json",
        help="function_calling_tests JSON file to read",
    )
    parser.add_argument(
        "--output",
        default="data/output/function_calls.json",
        help="JSON file with output"
    )
    return parser.parse_args()


if __name__ == "__main__":
    main()
