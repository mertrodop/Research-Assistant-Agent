from typing import Literal
from pydantic import BaseModel, Field

class ModelConfig(BaseModel):
    model: str
    max_tokens: int = Field(gt=0)
    temperature: float | None = 0
    response_mode: Literal['json_schema','json_object'] = 'json_schema'
    extra_body: dict = Field(default_factory=dict)

