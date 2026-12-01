from typing import Literal
from pydantic import BaseModel, ConfigDict, Field


class FaultDiagnosis(BaseModel):
    model_config = ConfigDict(extra="forbid")

    is_faulty: bool = Field(description="Is the system currently in a fault state?")
    fault_type: str = Field(
        description="The final diagnosed fault. Must be chosen from the provided list of potential faults."
    )
    fault_severity: Literal["Mild", "Medium", "Severe"] = Field(
        description="Categorical severity based on the magnitude of the severity ratios and Z-scores seen in the tools."
    )
    evidence: str = Field(
        description="A detailed summary of the evidence, exact metrics, and reasoning that prove this diagnosis."
    )
