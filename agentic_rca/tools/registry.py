from .correlation import (
    CorrelationToolConfig,
    ProntoCorrelationTool,
    TepCorrelationTool,
)
from .getters import (
    SimpleGetToolConfig,
    ProntoSimpleGetTool,
    TepSimpleGetTool,
)
from .residual import (
    ResidualToolConfig,
    ProntoResidualTool,
    TepResidualTool,
)
from .statistics import (
    StatisticsToolConfig,
    ProntoStatisticsTool,
    TepStatisticsTool,
)
from .temporal import (
    TemporalSignatureToolConfig,
    TepTemporalSignatureTool,
)

# Registry mapping the YAML string to (Python Class, Pydantic Config Model)
TOOL_REGISTRY = {
    "SimpleGetTool": (ProntoSimpleGetTool, SimpleGetToolConfig),
    "StatisticsTool": (ProntoStatisticsTool, StatisticsToolConfig),
    "CorrelationTool": (ProntoCorrelationTool, CorrelationToolConfig),
    "ResidualTool": (ProntoResidualTool, ResidualToolConfig),
    "ProntoSimpleGetTool": (ProntoSimpleGetTool, SimpleGetToolConfig),
    "ProntoStatisticsTool": (ProntoStatisticsTool, StatisticsToolConfig),
    "ProntoCorrelationTool": (ProntoCorrelationTool, CorrelationToolConfig),
    "ProntoResidualTool": (ProntoResidualTool, ResidualToolConfig),
    "TepSimpleGetTool": (TepSimpleGetTool, SimpleGetToolConfig),
    "TepStatisticsTool": (TepStatisticsTool, StatisticsToolConfig),
    "TepCorrelationTool": (TepCorrelationTool, CorrelationToolConfig),
    "TepResidualTool": (TepResidualTool, ResidualToolConfig),
    "TepTemporalSignatureTool": (TepTemporalSignatureTool, TemporalSignatureToolConfig),
}
