"""L4 大模型层：Provider 抽象、Prompt、缓存、图片预处理。"""

from .cache import CostTracker, ReviewOutcome, ReviewService
from .imageprep import PreparedImage, encode_prepared, prepare_path
from .prompts import PROMPT_VERSION, REVIEW_PROMPT, REVIEW_SCHEMA, build_prompt, validate_review
from .provider import (
    PROVIDER_PRESETS,
    LLMResponse,
    LLMUsage,
    OpenAICompatProvider,
    ProviderError,
    TruncatedResponse,
    encode_image_b64,
    extract_json,
    strip_thinking,
)

__all__ = [
    "CostTracker", "ReviewOutcome", "ReviewService", "PreparedImage", "encode_prepared",
    "prepare_path", "PROMPT_VERSION", "REVIEW_PROMPT", "REVIEW_SCHEMA", "build_prompt",
    "validate_review", "PROVIDER_PRESETS", "LLMResponse", "LLMUsage", "OpenAICompatProvider",
    "ProviderError", "TruncatedResponse", "encode_image_b64", "extract_json", "strip_thinking",
]
