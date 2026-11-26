"""L4 大模型层：OpenAI 兼容协议 Provider 抽象。

设计要点：
- **统一 OpenAI 兼容协议**：界面只填 ``base_url`` + ``api_key`` + ``model`` 三项，
  即可在 MiniMax / 通义千问 / 智谱 / OpenAI / 本地 Ollama 之间切换。
- **剥离 <think> 推理块**：MiniMax-M3 默认开启深度思考，返回体里带 ``<think>...</think>``，
  必须剥离后才能解析 JSON。
- **健壮的 JSON 提取**：模型可能返回 ```json 包裹、或前后带解释文字，因此做多级兜底。
- **指数退避重试 + 限流**：默认 2 QPS，遇到 429 自动退避。
- **断网降级**：任何异常都不会中断主流程，只是不返回大模型点评。
"""

from __future__ import annotations

import base64
import json
import logging
import re
import threading
import time
from dataclasses import dataclass, field
from typing import Any

import httpx

log = logging.getLogger(__name__)

#: 点评 Prompt 版本号，参与缓存 key
PROMPT_VERSION = "review-v1"

#: 默认限流（每秒请求数）
DEFAULT_QPS = 2.0

#: <think>...</think> 推理块
_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)
#: ```json ... ``` 包裹
_CODE_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL)


class ProviderError(RuntimeError):
    """大模型调用错误（调用方应降级处理，不要中断主流程）。"""


@dataclass(slots=True)
class LLMUsage:
    """一次调用的 token 用量。"""

    prompt_tokens: int = 0
    completion_tokens: int = 0

    @property
    def total(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    def as_dict(self) -> dict[str, int]:
        return {
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total,
        }


@dataclass(slots=True)
class LLMResponse:
    """一次调用的结果。"""

    content: str
    raw: str
    usage: LLMUsage = field(default_factory=LLMUsage)
    model: str = ""
    elapsed: float = 0.0


def strip_thinking(text: str) -> str:
    """剥离 ``<think>...</think>`` 推理块（MiniMax-M3 等模型会输出）。"""
    return _THINK_RE.sub("", text).strip()


def extract_json(text: str) -> dict[str, Any] | None:
    """从模型输出中提取 JSON 对象（多级兜底）。

    依次尝试：整体解析 → 剥离 think → 去代码围栏 → **扫描所有 ``{`` 起点**。

    最后一级是关键：推理模型（如 MiniMax-M3）的思考过程里可能出现花括号，
    第一个 ``{`` 未必是 JSON 的起点。本实现对每个 ``{`` 位置都尝试做平衡括号
    扫描 + 解析，取**第一个能成功解析出对象**的结果（而不是第一个平衡的片段），
    因此不会被思考过程中的干扰括号带偏。
    """
    candidates = [text, strip_thinking(text)]
    for cand in candidates:
        cand = cand.strip()
        if not cand:
            continue
        try:
            obj = json.loads(cand)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass
        m = _CODE_FENCE_RE.search(cand)
        if m:
            try:
                obj = json.loads(m.group(1).strip())
                if isinstance(obj, dict):
                    return obj
            except json.JSONDecodeError:
                pass

    # 扫描所有 '{' 起点，逐个尝试平衡括号提取 + 解析
    best: dict[str, Any] | None = None
    for cand in candidates:
        start = cand.find("{")
        while start != -1:
            obj = _try_balanced(cand, start)
            if obj is not None:
                # 优先选择「字段最丰富」的那个（真正的顶层对象字段更多）
                if best is None or len(obj) > len(best):
                    best = obj
                if len(best) >= 4:
                    return best
            start = cand.find("{", start + 1)
    return best


def _try_balanced(text: str, start: int) -> dict[str, Any] | None:
    """从 ``start`` 处的 ``{`` 开始做平衡括号扫描并解析。"""
    depth = 0
    in_str = False
    esc = False
    for i in range(start, len(text)):
        ch = text[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                try:
                    obj = json.loads(text[start:i + 1])
                    return obj if isinstance(obj, dict) else None
                except json.JSONDecodeError:
                    return None
    return None


class RateLimiter:
    """简单令牌桶限流器（线程安全）。"""

    def __init__(self, qps: float = DEFAULT_QPS) -> None:
        self.qps = max(0.1, qps)
        self._lock = threading.Lock()
        self._next_time = 0.0

    def acquire(self) -> None:
        with self._lock:
            now = time.monotonic()
            wait = self._next_time - now
            if wait > 0:
                time.sleep(wait)
                now = time.monotonic()
            self._next_time = now + 1.0 / self.qps


class OpenAICompatProvider:
    """OpenAI 兼容协议客户端（MiniMax 等）。

    用法::

        provider = OpenAICompatProvider(base_url, api_key, model="MiniMax-M3")
        resp = provider.chat_with_image(prompt, image_b64)
    """

    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str = "MiniMax-M3",
        timeout: float = 120.0,
        max_retries: int = 3,
        qps: float = DEFAULT_QPS,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.timeout = timeout
        self.max_retries = max_retries
        self._limiter = RateLimiter(qps)
        self._client = httpx.Client(timeout=timeout)

    # -- 内部 -----------------------------------------------------------
    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

    def _post(self, payload: dict[str, Any]) -> dict[str, Any]:
        """带重试与限流的 POST。"""
        last_exc: Exception | None = None
        for attempt in range(self.max_retries):
            self._limiter.acquire()
            try:
                r = self._client.post(
                    f"{self.base_url}/chat/completions", json=payload, headers=self._headers()
                )
                if r.status_code == 429:
                    body = r.text[:600]
                    # 区分「临时限流」与「额度耗尽」：后者重试没有意义，
                    # 必须把真实原因透传给用户，否则日志里只剩一个无信息的 None。
                    quota_exhausted = (
                        "用量上限" in body
                        or "quota" in body.lower()
                        or "insufficient" in body.lower()
                        or "credit" in body.lower()
                    )
                    if quota_exhausted:
                        raise ProviderError(f"大模型额度已用尽：{body}")
                    delay = 2.0 * (2 ** attempt)
                    log.warning("大模型限流(429)，第 %d 次退避 %.1fs：%s", attempt + 1, delay, body)
                    time.sleep(delay)
                    last_exc = ProviderError(f"HTTP 429: {body}")
                    continue
                if r.status_code >= 400:
                    raise ProviderError(f"HTTP {r.status_code}: {r.text[:400]}")
                return r.json()
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                last_exc = exc
                delay = 1.5 * (2 ** attempt)
                log.warning("大模型网络异常 %s，第 %d 次退避 %.1fs", exc, attempt + 1, delay)
                time.sleep(delay)
            except ProviderError:
                raise
        raise ProviderError(f"大模型调用失败（重试 {self.max_retries} 次）：{last_exc}")

    # -- 对外 -----------------------------------------------------------
    def chat(self, messages: list[dict[str, Any]], max_tokens: int = 6000,
             temperature: float = 0.3) -> LLMResponse:
        """纯文本对话。"""
        payload = {
            "model": self.model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
        t0 = time.time()
        data = self._post(payload)
        return self._parse(data, time.time() - t0)

    def chat_with_image(
        self,
        prompt: str,
        image_b64: str,
        detail: str = "low",
        max_tokens: int = 6000,
        temperature: float = 0.3,
    ) -> LLMResponse:
        """带图片的对话（MiniMax 原生多模态）。"""
        payload = {
            "model": self.model,
            "messages": [
                {
                    "role": "system",
                    "content": "你是一位专业的摄影评审与后期指导助手。只输出 JSON，不要任何额外说明。",
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/jpeg;base64,{image_b64}",
                                "detail": detail,
                            },
                        },
                    ],
                },
            ],
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
        t0 = time.time()
        data = self._post(payload)
        return self._parse(data, time.time() - t0)

    def _parse(self, data: dict[str, Any], elapsed: float) -> LLMResponse:
        try:
            content = data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise ProviderError(f"响应结构异常：{str(data)[:300]}") from exc
        raw = content if isinstance(content, str) else json.dumps(content, ensure_ascii=False)
        usage_raw = data.get("usage") or {}
        usage = LLMUsage(
            prompt_tokens=int(usage_raw.get("prompt_tokens") or 0),
            completion_tokens=int(usage_raw.get("completion_tokens") or 0),
        )
        return LLMResponse(content=raw, raw=raw, usage=usage, model=data.get("model", self.model),
                            elapsed=elapsed)

    def health_check(self) -> dict[str, Any]:
        """检查端点与模型可用性。"""
        try:
            r = self._client.get(f"{self.base_url}/models", headers=self._headers(), timeout=20.0)
            if r.status_code >= 400:
                return {"ok": False, "error": f"HTTP {r.status_code}: {r.text[:200]}"}
            models = [m.get("id") for m in (r.json().get("data") or [])]
            return {"ok": True, "models": models, "base_url": self.base_url}
        except Exception as exc:
            return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}

    def close(self) -> None:
        self._client.close()


def encode_image_b64(data: bytes) -> str:
    """字节 → base64 字符串。"""
    return base64.b64encode(data).decode("ascii")


#: 已知的 OpenAI 兼容预设（界面下拉框）
PROVIDER_PRESETS: list[dict[str, str]] = [
    {"label": "MiniMax（国内推荐）", "base_url": "https://api.minimaxi.com/v1", "model": "MiniMax-M3"},
    {"label": "MiniMax（备用域名）", "base_url": "https://api.minimax.cn/v1", "model": "MiniMax-M3"},
    {"label": "MiniMax（海外）", "base_url": "https://api.minimax.io/v1", "model": "MiniMax-M3"},
    {"label": "通义千问 Qwen-VL", "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1", "model": "qwen-vl-max"},
    {"label": "智谱 GLM-4V", "base_url": "https://open.bigmodel.cn/api/paas/v4", "model": "glm-4v-plus"},
    {"label": "OpenAI", "base_url": "https://api.openai.com/v1", "model": "gpt-4o-mini"},
    {"label": "本地 Ollama", "base_url": "http://127.0.0.1:11434/v1", "model": "qwen2.5vl:7b"},
]
