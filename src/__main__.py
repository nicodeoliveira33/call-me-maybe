import sys
import json
import argparse

from pydantic import ValidationError
from llm_sdk import Small_LLM_Model

from src.decoder import load_vocab, generate_call, NO_FUNCTION_FOUND
from src.files import load_functions, load_prompts, save_calls
from src.models import FunctionCall


def main() -> None:
    """Run the whole program: read, generate and write the function calls.

    Parse the arguments, load and validate the two input files, load the
    model and its vocabulary, then generate one function call per prompt
    and save them all to the output file. A prompt that fails during
    generation is saved as function_not_found, with a warning, and the
    others continue.

    Exits with code 1 and an error message on stderr if an input file,
    the model or the output file cannot be used.
    """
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
    try:
        model = Small_LLM_Model()
        vocab = load_vocab(model.get_path_to_vocab_file())
    except OSError as e:
        print("Error: could not load the model"
              f" or vocabulary: {e}", file=sys.stderr)
        sys.exit(1)
    except (RuntimeError, MemoryError) as e:
        print("Error: not enough memory "
              f"to load the model: {e}", file=sys.stderr)
        sys.exit(1)
    except json.JSONDecodeError as e:
        print(f"Error: vocabulary file: {e}", file=sys.stderr)
        sys.exit(1)
    function_calls: list[FunctionCall] = []
    for p in prompts:
        try:
            f_call: FunctionCall = generate_call(model,
                                                 functions,
                                                 p.prompt,
                                                 vocab)
        except (ValueError, RuntimeError) as e:
            print(f"Warning: error on prompt: '{p.prompt}': {e}: "
                  "saved as function_not_found",
                  file=sys.stderr)
            function_calls.append(FunctionCall(prompt=p.prompt,
                                  name=NO_FUNCTION_FOUND,
                                  parameters={}))
            continue
        if f_call.name == NO_FUNCTION_FOUND:
            print(f"Warning: function not found for prompt: '{p.prompt}'",
                  file=sys.stderr)
        function_calls.append(f_call)
    try:
        save_calls(args.output, function_calls)
    except OSError as e:
        print(f"Error: file system: {e}", file=sys.stderr)
        sys.exit(1)


def parse_args() -> argparse.Namespace:
    """Read the command line arguments.

    Returns:
        Parsed arguments, with defaults applied.
    """
    parser = argparse.ArgumentParser(description="Translate natural language "
                                     "prompts into function calls")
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
    try:
        main()
    except KeyboardInterrupt:
        print("Error: Keyboard interrupt by user.", file=sys.stderr)
        sys.exit(130)
