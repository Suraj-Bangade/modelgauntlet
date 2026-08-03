"""Provider adapters."""

from .base import ProbeResult
from .openai_compatible import complete, probe

__all__ = ["ProbeResult", "complete", "probe"]
