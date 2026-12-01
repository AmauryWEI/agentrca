from typing import Any, Dict, Literal

from pydantic import BaseModel, Field, model_validator
import yaml

from .strategies import AgentStrategies


# The individual tool configuration block
class DynamicToolConfig(BaseModel):
    enable: bool = True
    tool: str  # The exact name of the Python class (e.g., "SimpleGetTool")
    name: (
        str  # The function name exposed to the LLM (e.g., "get_environment_variables")
    )
    description: str  # The description exposed to the LLM
    config: Dict[str, Any]  # The specific config payload for that tool class


class SinglePassToolCallConfig(BaseModel):
    """One locally executed tool call in a SinglePass diagnosis."""

    tool: str  # Key in AgentConfig.tools
    arguments: Dict[str, Any] = Field(default_factory=dict)


class AgentConfig(BaseModel):
    """Top-level configuration for a Root Cause Analysis (RCA) agent"""

    strategy: AgentStrategies = AgentStrategies.REACT

    # LLM configuration
    model: str = "Qwen/Qwen3-30B-A3B-Thinking-2507"
    temperature: float = Field(default=0.0, ge=0.0, le=1.0)
    reasoning_effort: Literal["low", "medium", "high", "xhigh"] = Field(default="high")
    endpoint_url: str = "https://inference.rcp.epfl.ch/v1/"
    api_key: str = Field(default="RCP_API_KEY")
    request_timeout_seconds: float = Field(default=900.0, ge=1)

    # Data configuration
    dataset: Literal["PRONTO", "TEP"] = Field(default="PRONTO")
    window_size: int = Field(default=60)
    window_stride: int = Field(default=60)
    dataset_options: Dict[str, Any] = Field(default_factory=dict)

    # Agent configuration
    max_steps: int = Field(default=3, ge=1)
    system_prompt: str = (
        "You are a Root Cause Analysis expert. "
        "Before calling any tool, ALWAYS explain your reasoning in the text response. "
        "When you have found the root cause, return your final structured diagnosis."
    )
    system_prompt_file: str | None = None
    hypothesis_max_delta: int = Field(default=1, ge=1)
    single_pass_tool_calls: list[SinglePassToolCallConfig] = Field(
        default_factory=list
    )

    # Tools configuration
    tools: Dict[str, DynamicToolConfig] = Field(default_factory=dict)

    @classmethod
    def from_yaml(cls, path: str):
        with open(path, "r") as f:
            return cls(**yaml.safe_load(f))
