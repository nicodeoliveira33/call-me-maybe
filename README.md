*This project has been created as part of the 42 curriculum by ndias-de.*

# 📞 call me maybe

> *A small model, a big vocabulary, and a mask that never lets it say anything but valid JSON.* 🧩🤖

## 🎯 Description

call me maybe is a **function calling** tool written in Python. 🐍 It reads a list of natural-language requests and a list of available functions, and for each request it asks a small language model (**Qwen/Qwen3-0.6B**) to choose the right function and fill in its arguments, with the right types.

Given `"What is the sum of 2 and 3?"`, the program does not answer `5`. It writes:

```json
{"prompt": "What is the sum of 2 and 3?", "name": "fn_add_numbers", "parameters": {"a": 2.0, "b": 3.0}}
```

A 0.6B model asked to "answer in JSON" fails often: it adds prose, forgets quotes, invents functions. This project does not rely on the model behaving. It uses **constrained decoding**: at every step, every token that would break the JSON structure or the schema is removed before the next token is chosen. The model can only choose among valid continuations, so the output is always valid JSON that matches the function definitions.

### 🗂️ Project structure

| 📄 File | 🧩 Role |
|------|------|
| `src/__main__.py` | Entry point: reads the arguments, loads the files and the model, runs the loop over the requests, turns errors into messages |
| `src/models.py` | Pydantic models: `TypeSpec`, `ReturnTypeSpec`, `Function`, `Prompt`, `FunctionCall`, and the `ParamValue` type alias |
| `src/files.py` | Reads and validates the two input files (`load_functions`, `load_prompts`) and writes the output (`save_calls`) |
| `src/decoder.py` | The generation: vocabulary, context, and one generator per value type (`generate_call`, `generate_parameters`, `generate_number`, `generate_integer`, `generate_string`, `generate_text_from_list`) |
| `src/masks.py` | The constraints: one mask per value type, and the small checks they use (`is_number_start`, `is_string_end`, ...) |
| `llm_sdk/` | The provided SDK (`Small_LLM_Model`), used only through its public methods |

The dependencies go one way only: `__main__.py` → `decoder.py` → `masks.py`. The masks know nothing about the model: they receive a list of scores and return a new one, so they can be tested without loading it. Every class is a pydantic model, so all the data is validated.

---

## 🚀 Instructions

### 🔨 Installation

[uv](https://docs.astral.sh/uv/) is required. The project uses Python 3.14 (uv downloads it if it is missing).

```bash
make install    # uv sync: creates .venv and installs numpy, pydantic, llm_sdk, flake8 and mypy
```

The first run downloads the model weights (over 1 GB) from Hugging Face.

### ▶️ Execution

```bash
uv run python -m src                       # default files in data/input/, output in data/output/
uv run python -m src \
    --functions_definition data/input/functions_definition.json \
    --input data/input/function_calling_tests.json \
    --output data/output/function_calls.json
make run                                   # same as the first line
```

| 🏷️ Argument | 🔢 Default |
|----------|------|
| `--functions_definition` | `data/input/functions_definition.json` |
| `--input` | `data/input/function_calling_tests.json` |
| `--output` | `data/output/function_calls.json` (the folder is created if needed) |

### 🛠️ Other rules

```bash
make debug          # runs the program under pdb
make clean          # removes __pycache__ and .mypy_cache
make lint           # flake8 + mypy with the required flags
make lint-strict    # flake8 + mypy --strict
```

### ⚠️ Errors and warnings

| 🧨 Situation | 💬 What happens | 🔚 Exit code |
|-----------|---------------|------|
| Missing file, directory, binary file, invalid JSON, not a list, empty list, wrong fields, unknown parameter type | `Error: ...` on stderr, before the model is loaded | `1` |
| Model or vocabulary cannot be loaded (missing file, not enough memory) | `Error: ...` on stderr | `1` |
| A request that matches no function, or an empty request | `Warning: function not found ...` on stderr; the request is saved as `function_not_found` | `0` |
| An error while generating one request | `Warning: error on prompt ...` on stderr; the request is saved as `function_not_found`, the others continue | `0` |
| The output file cannot be written | `Error: file system: ...` on stderr | `1` |
| `Ctrl+C` | `Error: Keyboard interrupt by user.` on stderr, no traceback | `130` |

---

## 🧠 Algorithm explanation

### 🔁 The generation loop

The model never writes the whole answer by itself. The program builds the JSON piece by piece and only asks the model to fill the **values**: the function name, then each argument. Each value is generated one token at a time:

1. 🔢 The context is turned into token IDs once (`model.encode`).
2. 📊 `get_logits_from_input_ids(context_ids + generated_ids)` gives one score per token of the vocabulary.
3. 🎭 The mask of the value's type sets the score of every invalid token to `-inf`.
4. 🥇 The token with the highest remaining score is chosen (greedy decoding).
5. ➕ Its ID is added to `generated_ids`, and the loop starts again, until the value is complete.

The generated IDs are added to the list of IDs; the text is never re-encoded inside the loop.

### 📖 Vocabulary

`get_path_to_vocab_file` gives a JSON file that maps each token's text to its ID. `load_vocab` reverses it (ID → text), so a mask can read the text of any candidate token. The vocabulary is **byte-level BPE**: a space is stored as `Ġ` and a line break as `Ċ`. `load_vocab` turns these two into a real space and a real line break, because they matter for JSON. Every other byte is kept as stored.

### 🧾 The context

The context is the text the model reads before the first token. It ends exactly where the function name starts:

```
Example:
Functions:
- fn_count_matches(text: string, pattern: string): Count how many times a regex pattern appears in a text.

Request: Count the uppercase words in 'NASA and ESA launched it'
{"name": "fn_count_matches", "parameters": {"text": "NASA and ESA launched it", "pattern": "[A-Z]+"}}

Functions:
- fn_add_numbers(a: number, b: number): Add two numbers together and return their sum.
- ...
- function_not_found(): Use this when none of the functions above matches the request.

Request: What is the sum of 2 and 3?
{"name": "
```

- 📝 **One invented example** shows the model the shape of an answer. It uses a function that is not in the input, so it gives no answer away.
- 📋 **Every function** is listed with its parameters and their types.
- 🚪 **`function_not_found`** is offered as one more choice, for requests that match nothing.

As the values are generated, the program adds the JSON around them to the context (`", "parameters": {"a": `, then the value, then `, "b": `...), so the model always sees a correct, growing JSON object.

### 🎭 The masks

There is one mask per value type. A token is allowed only if the text generated so far **plus** the token can still become a valid value:

| 🏷️ Type | ✅ Allowed tokens | 🏁 End of the value |
|------|-----------------|-----------------|
| function name, `boolean`, string with `enum` | tokens that keep the text the start of one of the choices | no token can continue, or a closing quote after a complete choice |
| `number` | digits, one `.`, a `-` only in first position | a token starting with `,` or `}`, allowed only after at least one digit |
| `integer` | digits, a `-` only in first position | same as `number` |
| `string` | any text without an unescaped `"` or a real line break; a `\` must be followed by a valid JSON escape (`" \ / n t r b f`) | a token starting with `"` that is not escaped |

The end token is never added to the value: for a number, `,` or `}` belongs to the JSON around it, and the program writes that part itself.

After each value, `json.dumps(value)` writes it into the context. This gives the model exactly the JSON it would see in a real answer (`2.0`, `"hello"`, `true`).

### 🔤 Strings and UTF-8

A character such as `é` is two bytes in UTF-8, and the vocabulary stores each byte as one symbol (`é` appears as `Ã©`). The mask works on the vocabulary text, where the JSON special characters (`"`, `\`) are plain ASCII, so it can check the structure. The final value comes from `model.decode(generated_ids)`, which joins the bytes and decodes them as UTF-8. Spaces at both ends are removed, unless the value is only spaces. The result is then read with `json.loads`, which turns the escapes (`\"`, `\n`) into real characters.

---

## 🧩 Design decisions

| 🧭 Decision | 💡 Reason |
|---------|---------|
| Functions, not classes, for the logic | The work is a pipeline (read → generate → write), and each step is a function with clear inputs and outputs. The classes are the data: the input and output records, validated by pydantic |
| The program writes the JSON structure; the model only writes values | The keys, quotes, commas and braces are fixed by the schema. Generating them would only add steps where the model could go wrong |
| One example in the context | A second example, added to fix the `" *"` replacement (later fixed by stripping spaces), made the overall accuracy worse. Replacing the example with one that also showed a negative number did not help either, and neither did Qwen3's chat format (see Challenges). I kept the original one, which teaches the model what a regex looks like |
| `function_not_found` as a choice | The function is always chosen by the model, never by a rule in the code; the model needs a way to say that nothing matches |
| One output object per request | Every request gets an answer. The output always has as many entries as the input, in the same order. A request with no call gets `"name": "function_not_found"` and `"parameters": {}` |
| Empty request → `function_not_found` without calling the model | It is a valid element of the list (the prompt is a string), but there is nothing to ask |
| `number` written as a float | A JSON `number` is written as a floating-point value (`2.0`, not `2`). The text is converted with `float()` and saved as a float |
| Limits: 32 tokens for a number, the request's token count for a string | A value cannot be longer than what the request contains; the limits only stop the model from looping |
| Closing quote allowed after a complete name | Without it, a name that is the start of another (`fn_get` and `fn_get_square_root`) could never be chosen: the mask would always force the longer one |
| `enum` | A parameter with an `enum` must only take one of its listed values. An `enum` of any type is accepted when reading (the file is never rejected), and a string with an `enum` is chosen from its values with the same mask as the function names |
| Unknown parameter types rejected when reading | `TypeSpec.type` is a `Literal` of the four supported types. A wrong type is reported clearly before the model is loaded, instead of failing in the middle |
| Any return type accepted | The program never uses `returns`, so it should not reject a file because of it |
| Spaces around a string value removed, unless the value is only spaces | The model sometimes adds a leading space (`" *"` for "with asterisks"): in English text, a space usually comes before a word. A value such as a single space (`" "`, e.g. "replace with spaces") is a real answer and is kept, which `isspace()` checks |
| `Ctrl+C` caught around `main()` | `KeyboardInterrupt` is not a subclass of `Exception`, so it can happen anywhere and must be caught at the top |

---

## 📈 Performance analysis

### 🎯 Accuracy

On the provided tests (`data/input/`, 11 requests):

| 📊 Measure | ✅ Result |
|---------|--------|
| Function chosen | 11 / 11 |
| Requests fully correct (name and every argument) | 11 / 11 |
| Arguments | 19 / 19 |
| Valid JSON | 100 % (guaranteed by the masks) |
| Types matching the definitions | 100 % (guaranteed by the masks) |

Before the last change, one argument was wrong: for "Replace all vowels in 'Programming is fun' with asterisks", the model wrote the replacement as `" *"` (with a space). Removing the spaces around string values (see Design decisions) fixed it.

### ⏱️ Speed

| 💻 Machine | ⏱️ Time for the 11 requests |
|---------|--------------------------|
| School computer | 1 min 41 s to 1 min 54 s |
| Personal laptop (CPU, low memory) | 4 min 04 s |

Both stay under 5 minutes.

### ⚙️ Where the time goes

- 🧠 Each token costs one call to the model over the **whole** context, which grows with every token. The context is longest at the end of a request.
- 🎭 Each mask goes over the whole vocabulary (about 150 000 tokens) in Python, once per generated token.
- 📦 The model is loaded once, and the vocabulary is read once, for all the requests.

### 🛡️ Reliability

The output is always parseable JSON with exactly the keys `prompt`, `name` and `parameters`, one object per request, whatever the model does. The masks decide the **structure**; the model only decides the **content**, inside what the structure allows.

---

## 🧗 Challenges faced

| 🧱 Challenge | 🔧 Solution |
|-----------|----------|
| My laptop froze for minutes on a run that took 28 s of CPU | Not enough memory for the model with the editor open. I added swap and ran the model over plain SSH with the editor closed |
| The context did not grow, and runs were slow | I was re-encoding the generated text at every step. Keeping a list of token IDs (`context_ids + generated_ids`) fixed both |
| `bool("false")` is `True` | A non-empty string is always truthy. The boolean is the comparison `== "true"` |
| `José` came out as `JosÃ©` | The vocabulary stores bytes, not characters. Decoding the token IDs at the end with `model.decode` gives the real UTF-8 text |
| `fn_get` could never be chosen when `fn_get_square_root` existed | The mask now also allows the closing quote after a complete name, so the model can stop there |
| An integer mask that only checked the token, not the whole number | After `5`, the token `-` passed and `int("5-")` failed. The mask now checks the number generated so far plus the token |
| JSON escapes | Telling apart a backslash followed by `n` (two characters) from a real line break (one character). I checked the characters with `list()` until the rule was clear, then wrote `is_string_start` |
| The `" *"` replacement (a space before the asterisk) | I first tried a second example in the context; overall accuracy went down, so I removed it. The fix was simpler: strip the spaces around a string value, except when the value is only spaces. This gave 11/11 on the provided tests |
| `-2.5` saved as `2.5` | I printed the 5 best tokens before and after the mask for the first token of the number. Both lists were the same (`2`, `0`, `1`, `3`, `5`): the mask allows `-`, but the model does not want it. Replacing the context example with one containing `-2.5` did not change this, and broke a regex that was correct (`([0-9]+)` became `([0-9]+)\s([0-9]+)\s([0-9]+`). I went back to the original example |
| Trying Qwen3's chat format (`<\|im_start\|>system`, `user`, `assistant`, empty `<think>` block) | The model was trained as an assistant in this format, so I tested it in two layouts (example inside the system message, then example as an earlier conversation). It fixed two edge cases (`''` stayed empty, `C:\temp` kept its backslash) but broke a regex in the provided tests: 9/11 requests fully correct instead of 10/11. I kept the plain-text context |

### ⚠️ Known limitations of the model

These come from the model's choices, not from the structure, which stays valid:

- 🔁 `Reverse the string ''` gives `"olleh"`: the model invents a value instead of closing the string at once (the mask allows the empty string).
- ➖ `-2.5` is saved as `2.5`: the mask allows the `-`, but the model prefers `2` even without any mask (measured on the scores of the first token).
- 📁 `C:\temp` becomes `C:` + tab + `emp`: the model writes `\t`, which is a valid JSON escape for a tab.

---

## 🧪 Testing strategy

All test files are in `tests/` and are run with the normal command, for example `uv run python -m src --input tests/edge_prompts.json`.

| 🔬 Test | 📄 Files | ✅ Result |
|------|------|--------|
| `make lint` | | flake8 and mypy: no issues |
| Invalid input files: broken JSON, empty file, binary file, a number, an object, an empty list, missing field, wrong field type | `tests/inputs/` (8 files) | `Error: ...` and exit code 1, no traceback |
| Unknown parameter type | `bad_type_functions.json` | Validation error before the model is loaded |
| Missing file | | `Error: ...` and exit code 1 |
| Provided tests | `data/input/` | 11/11 functions, 19/19 arguments |
| Spaces around strings | `space_prompts.json`, plus the rule checked on its own (`' *'`, `' '`, `'   '`, `'hello'`, `''`) | `" *"` becomes `"*"`; a value made only of spaces is kept |
| Booleans | `bool_functions.json`, `bool_prompts.json` | `true` / `false` |
| Integers | `int_functions.json`, `int_prompts.json` | `3` and `12`, no decimal point |
| Requests with no matching function | `no_function_prompts.json` | Saved as `function_not_found`, the others unchanged |
| Empty requests | `empty_prompts.json` | Saved as `function_not_found`, in the right position |
| Names that are the start of other names | `prefix_functions.json`, `prefix_prompts.json` | `fn_get` and `fn_get_square_root` both chosen correctly |
| `enum` values | `enum_functions.json`, `enum_prompts.json` | `v2.1` (the request only says "2.1"), `v2.0`, `turbo` |
| Edge cases: empty string, large numbers, negative decimals, accents, quotes, backslash, numbers in words, vague request | `edge_prompts.json` | No crash, valid JSON in every case |
| An error in the middle of the generation (forced with a temporary `raise`) | | Warning for each request, all saved as `function_not_found`, no traceback |
| `Ctrl+C` while loading and while generating | | Message only, exit code 130, message on stderr |
| Why a value is wrong: model or mask? | | The 5 best tokens printed before and after the mask (temporary debug print), to see whether the mask removed the model's choice |
| Regression | | After every change, the output of the provided tests compared with `diff` to the previous one |

---

## 💡 Example usage

```bash
uv run python -m src
cat data/output/function_calls.json
```

Output (extract):

```json
[
  {
    "prompt": "What is the sum of 2 and 3?",
    "name": "fn_add_numbers",
    "parameters": {
      "a": 2.0,
      "b": 3.0
    }
  },
  {
    "prompt": "Greet shrek",
    "name": "fn_greet",
    "parameters": {
      "name": "shrek"
    }
  },
  {
    "prompt": "Replace all numbers in \"Hello 34 I'm 233 years old\" with NUMBERS",
    "name": "fn_substitute_string_with_regex",
    "parameters": {
      "source_string": "Hello 34 I'm 233 years old",
      "regex": "([0-9]+)",
      "replacement": "NUMBERS"
    }
  }
]
```

With custom files, and a request that matches no function:

```bash
uv run python -m src --input tests/no_function_prompts.json --output /tmp/out.json
```

```
Warning: function not found for prompt: 'Tell me a joke'
```

```json
[
  {
    "prompt": "Tell me a joke",
    "name": "function_not_found",
    "parameters": {}
  },
  {
    "prompt": "What is the sum of 2 and 3?",
    "name": "fn_add_numbers",
    "parameters": {
      "a": 2.0,
      "b": 3.0
    }
  }
]
```

Non-ASCII characters are written as JSON escapes: `Greet José` is saved as `"Jos\u00e9"`, which any JSON reader turns back into `José`.

---

## 📚 Resources

**📖 References**

- Qwen3-0.6B model card: https://huggingface.co/Qwen/Qwen3-0.6B
- Tokenizers and byte-level BPE (Hugging Face): https://huggingface.co/docs/transformers/tokenizer_summary
- Efficient Guided Generation for Large Language Models (Willard & Louf), the idea behind constrained decoding: https://arxiv.org/abs/2307.09702
- JSON format (RFC 8259): https://www.rfc-editor.org/rfc/rfc8259
- JSON Schema, types and `enum`: https://json-schema.org/understanding-json-schema/reference
- `json` module: https://docs.python.org/3/library/json.html
- Exception hierarchy: https://docs.python.org/3/library/exceptions.html#exception-hierarchy
- `argparse`: https://docs.python.org/3/library/argparse.html
- Pydantic: https://docs.pydantic.dev/
- uv: https://docs.astral.sh/uv/
- PEP 8: https://peps.python.org/pep-0008/ and PEP 257: https://peps.python.org/pep-0257/
- mypy: https://mypy.readthedocs.io/

**🤖 Use of AI**

AI (Claude) was used as a mentor and reviewer, not as a code generator for the final solution. The code was written by me, piece by piece:

- 🧠 Explanation of concepts (tokens and logits, byte-level BPE, constrained decoding, JSON strings and escapes, pydantic models and optional fields, the exception hierarchy), with worked examples before writing code.
- 🐛 Code review after each piece: bugs and edge cases were pointed out (for example, an integer mask that only checked the token, a name that could never be chosen because it was the start of another one, or accents broken by the byte-level vocabulary), and I fixed them.
- 🧪 Testing: suggestions of test files and edge cases, and a final review of the whole project before submission.
- ✍️ Suggestions for docstring wording and commit messages, and a first draft of this README, which I reviewed and rewrote.
