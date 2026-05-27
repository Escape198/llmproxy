from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

Role = Literal["system", "user", "assistant", "tool"]
FinishReason = Literal["stop", "length", "content_filter", "tool_calls", "error"]


class ChatMessage(BaseModel):
    model_config = ConfigDict(extra="allow")
    role: Role
    content: str
    name: str | None = None


class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="allow")

    model: str = Field(..., description="Logical model name or 'auto'.")
    messages: Annotated[list[ChatMessage], Field(min_length=1)]
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    top_p: float | None = Field(default=None, ge=0.0, le=1.0)
    max_tokens: int | None = Field(default=None, ge=1, le=128_000)
    stream: bool = False
    stop: list[str] | str | None = None
    user: str | None = None
    metadata: dict[str, Any] | None = None

    @field_validator("stop")
    @classmethod
    def _coerce_stop(cls, v: list[str] | str | None) -> list[str] | None:
        if v is None:
            return None
        return [v] if isinstance(v, str) else v

    def fingerprint_payload(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "messages": [m.model_dump(exclude_none=True) for m in self.messages],
            "temperature": self.temperature,
            "top_p": self.top_p,
            "max_tokens": self.max_tokens,
            "stop": self.stop,
        }


class Usage(BaseModel):
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


class ChatChoice(BaseModel):
    index: int = 0
    message: ChatMessage
    finish_reason: FinishReason = "stop"


class ChatResponse(BaseModel):
    id: str = Field(default_factory=lambda: f"chatcmpl-{uuid.uuid4().hex[:24]}")
    object: Literal["chat.completion"] = "chat.completion"
    created: int = Field(default_factory=lambda: int(time.time()))
    model: str
    choices: list[ChatChoice]
    usage: Usage = Field(default_factory=Usage)
    system_fingerprint: str | None = None


class StreamChunkDelta(BaseModel):
    role: Role | None = None
    content: str | None = None


class StreamChoice(BaseModel):
    index: int = 0
    delta: StreamChunkDelta
    finish_reason: FinishReason | None = None


class StreamChunk(BaseModel):
    id: str
    object: Literal["chat.completion.chunk"] = "chat.completion.chunk"
    created: int = Field(default_factory=lambda: int(time.time()))
    model: str
    choices: list[StreamChoice]


class TaskHint(StrEnum):
    CHAT = "chat"
    CODE = "code"
    REASONING = "reasoning"
    SUMMARY = "summary"
    EMBEDDING = "embedding"
    UNKNOWN = "unknown"


@dataclass(frozen=True, slots=True)
class Cost:
    prompt_usd: float
    completion_usd: float

    @property
    def total_usd(self) -> float:
        return self.prompt_usd + self.completion_usd

    @classmethod
    def zero(cls) -> Cost:
        return cls(0.0, 0.0)


@dataclass(frozen=True, slots=True)
class ModelSpec:
    provider: str
    model: str
    prompt_usd_per_1k: float
    completion_usd_per_1k: float
    context_window: int
    quality_score: float  # 0..1, operator-assigned
    weight: float = 1.0
    tags: tuple[str, ...] = ()

    @property
    def fq_name(self) -> str:
        return f"{self.provider}/{self.model}"


@dataclass(slots=True)
class ProviderCandidate:
    spec: ModelSpec
    score: float
    reason: str = ""


@dataclass(slots=True)
class RoutingDecision:
    primary: ModelSpec
    fallbacks: list[ModelSpec] = field(default_factory=list)
    strategy: str = ""
    route_name: str = ""
    cache_hit: Literal["none", "exact", "semantic"] = "none"
    attempts: list[str] = field(default_factory=list)
    chosen: ModelSpec | None = None
    shadow_target: ModelSpec | None = None
