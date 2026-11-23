from pydantic import BaseModel


class TypeSpec(BaseModel):
    """Type specification of parameters and returns.

    Attributes:
        type: Name of a JSON type, e.g. number or string.
    """

    type: str


class Function(BaseModel):
    """Definition of an available callable function.

    Attributes:
        name: Function name, e.g. fn_add_numbers.
        description: What the function does.
        parameters: Maps each parameter name to its type specification.
        returns: Type specification of the return value.
    """

    name: str
    description: str
    parameters: dict[str, TypeSpec]
    returns: TypeSpec


class Prompt(BaseModel):
    """Natural language request.

    Attributes:
        prompt: Text of the request.
    """

    prompt: str


class FunctionCall(BaseModel):
    """Function chosen by the model for one request, with its arguments.

    Attributes:
        prompt: The original natural-language request.
        name: Name of the function to call, e.g. fn_add_numbers.
        parameters: Maps each parameter name to its generated value.
    """

    prompt: str
    name: str
    parameters: dict[str, str | float | bool]
