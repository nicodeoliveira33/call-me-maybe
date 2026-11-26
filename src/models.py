from typing import Literal

from pydantic import BaseModel


ParamValue = str | int | float | bool


class ReturnTypeSpec(BaseModel):
    """Type specification of returns.

    Attributes:
        type: JSON type of the return value, any type accepted.
    """

    type: str


class TypeSpec(BaseModel):
    """Type specification of parameters.

    Attributes:
        type: JSON type of the value: number, integer, string or boolean.
        enum: Optional list with allowed values, only applied to type 'string'.
    """

    type: Literal["number", "string", "boolean", "integer"]
    enum: list[ParamValue] | None = None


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
    returns: ReturnTypeSpec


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
    parameters: dict[str, ParamValue]
