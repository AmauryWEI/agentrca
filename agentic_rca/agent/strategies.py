from enum import StrEnum


class AgentStrategies(StrEnum):
    """Supported strategies of agents for Root Cause Analysis"""

    REACT = "ReAct"
    FREE_FORM = "FreeForm"
    HYPOTHESIS = "Hypothesis"
    SINGLE_PASS = "SinglePass"
    DIRECT = "Direct"
