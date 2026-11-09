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
