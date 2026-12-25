"""ManiaLab 3.0 3-Stage LLM Director Agent package."""
from .analyst import analyze_song_concept, build_bar_level_summary
from .choreographer import choreograph_blueprint
from .critic import critique_and_refine
from .llm_client import (
    LLMClientError,
    LLMConfig,
    OpenAICompatibleClient,
    extract_json_object,
    load_llm_config,
    scrub_secret,
)
from .pipeline import run_agent_generation

__all__ = [
    "LLMClientError",
    "LLMConfig",
    "OpenAICompatibleClient",
    "analyze_song_concept",
    "build_bar_level_summary",
    "choreograph_blueprint",
    "critique_and_refine",
    "extract_json_object",
    "load_llm_config",
    "run_agent_generation",
    "scrub_secret",
]
