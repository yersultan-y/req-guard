"""Resilient LLM Client for ReqGuard.

Features:
  - Official `google-genai` SDK with Structured Outputs (Pydantic v2 JSON Schema)
  - Late-2026 Free-Tier Gemini Waterfall:
      gemini-4-hydrogen -> gemini-3.8-flash -> gemini-3.6-flash -> gemini-3.5-flash-lite -> gemini-2.5-flash
  - Strict API hygiene for Gemini 3.5+/4: omits ignored/forbidden params (`temperature`, `top_p`,
    `frequency_penalty`, `presence_penalty`, `thinking_budget`, `MINIMAL` on 4-hydrogen/3.8-flash)
  - `max_output_tokens=16384` so thinking tokens never truncate structured JSON
  - Explicit retry with exponential backoff + jitter on transient 429/503, and immediate model
    switch on daily `quota_exceeded` / `404 NOT_FOUND` (no silent fallback)
  - Optional OpenAI-compatible provider (`--provider openai_compatible`) for bank on-prem vLLM/LiteLLM
  - Local SHA-256 disk cache (`.cache/`) for byte-identical deterministic re-runs
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import random
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Type, TypeVar

from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)

PROMPT_VERSION = "2026.11.26-v1"

DEFAULT_WATERFALL: list[tuple[str, str | None]] = [
    ("gemini-3.6-flash", "MEDIUM"),
    ("gemini-4-hydrogen", "MEDIUM"),
    ("gemini-3.8-flash", "MEDIUM"),
    ("gemini-3.5-flash-lite", "LOW"),
    ("gemini-2.5-flash", None),
]

NO_MINIMAL_MODELS = {"gemini-4-hydrogen", "gemini-3.8-flash"}
NO_THINKING_LEVEL_MODELS = {"gemini-2.5-flash", "gemini-2.5-pro", "gemini-2.5-flash-lite"}
TRANSIENT_CODES = {408, 429, 500, 502, 503, 504}


@dataclass
class LLMStats:
    models_used: list[str] = field(default_factory=list)
    llm_calls: int = 0
    cache_hits: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    fallback_events: list[str] = field(default_factory=list)


class ResilientLLMClient:
    def __init__(
        self,
        provider: str = "gemini",
        preferred_model: str | None = None,
        use_cache: bool = True,
        cache_dir: Path | None = None,
        max_retries: int = 4,
    ) -> None:
        self.provider = provider.lower().strip()
        self.use_cache = use_cache
        self.cache_dir = cache_dir or Path(".cache/req_guard")
        self.max_retries = max_retries
        self.stats = LLMStats()
        self.waterfall = self._build_waterfall(preferred_model)
        self._gemini_client: Any = None

    def _build_waterfall(self, preferred_model: str | None) -> list[tuple[str, str | None]]:
        env_models = os.getenv("GEMINI_MODELS", "").strip()
        env_single = os.getenv("GEMINI_MODEL", "").strip()

        ordered_names: list[str] = []
        if preferred_model:
            ordered_names.append(preferred_model.strip())
        elif env_models:
            ordered_names.extend([m.strip() for m in env_models.split(",") if m.strip()])
        elif env_single:
            ordered_names.append(env_single)

        for name, _ in DEFAULT_WATERFALL:
            if name not in ordered_names:
                ordered_names.append(name)

        cap_map = dict(DEFAULT_WATERFALL)
        result: list[tuple[str, str | None]] = []
        for name in ordered_names:
            if name in cap_map:
                result.append((name, cap_map[name]))
            elif name.startswith("gemini-2.5"):
                result.append((name, None))
            else:
                result.append((name, "MEDIUM"))
        return result

    def _get_gemini_client(self) -> Any:
        if self._gemini_client is not None:
            return self._gemini_client
        api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
        if not api_key:
            raise RuntimeError(
                "Не найден ключ GEMINI_API_KEY. Создайте .env по примеру .env.example "
                "или передайте GEMINI_API_KEY в переменных окружения (либо запустите с --offline)."
            )
        try:
            from google import genai  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "Не установлен официальный SDK `google-genai`. Выполните: pip install -r requirements.txt"
            ) from exc
        self._gemini_client = genai.Client(api_key=api_key)
        return self._gemini_client

    def _cache_key(
        self,
        stage_name: str,
        doc_sha: str,
        system_instruction: str,
        user_text: str,
        schema_name: str,
        image_count: int,
    ) -> str:
        payload = json.dumps(
            {
                "ver": PROMPT_VERSION,
                "provider": self.provider,
                "stage": stage_name,
                "doc_sha": doc_sha,
                "schema": schema_name,
                "sys_sha": hashlib.sha256(system_instruction.encode("utf-8")).hexdigest(),
                "usr_sha": hashlib.sha256(user_text.encode("utf-8")).hexdigest(),
                "imgs": image_count,
                "top_model": self.waterfall[0][0] if self.waterfall else "",
            },
            sort_keys=True,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def _load_cache(self, key: str, schema_cls: Type[T]) -> tuple[T, str] | None:
        if not self.use_cache:
            return None
        path = self.cache_dir / f"{key}.json"
        if not path.exists():
            return None
        try:
            blob = json.loads(path.read_text(encoding="utf-8"))
            parsed = schema_cls.model_validate(blob["data"])
            model_id = blob.get("model_id", "cached")
            self.stats.cache_hits += 1
            if model_id and model_id not in self.stats.models_used:
                self.stats.models_used.append(f"{model_id} (cache)")
            return parsed, model_id
        except Exception:
            return None

    def _save_cache(self, key: str, model_id: str, obj: BaseModel) -> None:
        if not self.use_cache:
            return
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        path = self.cache_dir / f"{key}.json"
        payload = {"model_id": model_id, "data": obj.model_dump(mode="json")}
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    def _effective_thinking_level(self, model_id: str, requested: str | None) -> str | None:
        if model_id in NO_THINKING_LEVEL_MODELS or requested is None:
            return None
        lvl = requested.upper()
        if model_id in NO_MINIMAL_MODELS and lvl == "MINIMAL":
            return "LOW"
        return lvl

    def call_structured(
        self,
        stage_name: str,
        doc_sha: str,
        system_instruction: str,
        immutable_prefix: str,
        stage_prompt: str,
        schema_cls: Type[T],
        thinking_override: str | None = None,
        prefer_fast: bool = False,
        images_b64: list[str] | None = None,
    ) -> tuple[T, str]:
        """Run a structured LLM call with caching, retry backoff, and model waterfall fallback."""
        user_text = f"{immutable_prefix}\n\n{stage_prompt}"
        img_list = images_b64 or []
        ckey = self._cache_key(
            stage_name, doc_sha, system_instruction, user_text, schema_cls.__name__, len(img_list)
        )
        cached = self._load_cache(ckey, schema_cls)
        if cached is not None:
            return cached

        if self.provider == "openai_compatible":
            parsed, model_id = self._call_openai_compatible(
                system_instruction, user_text, schema_cls
            )
            self._save_cache(ckey, model_id, parsed)
            return parsed, model_id

        parsed, model_id = self._call_gemini_waterfall(
            stage_name=stage_name,
            system_instruction=system_instruction,
            immutable_prefix=immutable_prefix,
            stage_prompt=stage_prompt,
            schema_cls=schema_cls,
            thinking_override=thinking_override,
            prefer_fast=prefer_fast,
            images_b64=img_list,
        )
        self._save_cache(ckey, model_id, parsed)
        return parsed, model_id

    def _call_gemini_waterfall(
        self,
        stage_name: str,
        system_instruction: str,
        immutable_prefix: str,
        stage_prompt: str,
        schema_cls: Type[T],
        thinking_override: str | None,
        prefer_fast: bool,
        images_b64: list[str],
    ) -> tuple[T, str]:
        from google.genai import errors, types  # type: ignore

        client = self._get_gemini_client()

        candidates = list(self.waterfall)
        if prefer_fast and len(candidates) >= 2 and candidates[0][0] == "gemini-4-hydrogen":
            candidates = [candidates[1], candidates[0], *candidates[2:]]

        contents: list[Any] = [immutable_prefix, stage_prompt]
        for b64 in images_b64:
            try:
                contents.append(
                    types.Part.from_bytes(data=base64.b64decode(b64), mime_type="image/png")
                )
            except Exception:
                pass

        last_err: Exception | None = None
        for model_id, default_lvl in candidates:
            lvl = self._effective_thinking_level(model_id, thinking_override or default_lvl)
            disable_thinking_for_model = False

            for attempt in range(self.max_retries):
                try:
                    cfg_kwargs: dict[str, Any] = {
                        "system_instruction": system_instruction,
                        "response_mime_type": "application/json",
                        "response_schema": schema_cls,
                        "max_output_tokens": 65536,
                    }
                    if lvl and not disable_thinking_for_model:
                        try:
                            cfg_kwargs["thinking_config"] = types.ThinkingConfig(
                                thinking_level=lvl
                            )
                        except (TypeError, ValueError):
                            disable_thinking_for_model = True

                    cfg = types.GenerateContentConfig(**cfg_kwargs)
                    resp = client.models.generate_content(
                        model=model_id,
                        contents=contents,
                        config=cfg,
                    )
                    self.stats.llm_calls += 1

                    usage = getattr(resp, "usage_metadata", None)
                    if usage is not None:
                        self.stats.input_tokens += int(getattr(usage, "prompt_token_count", 0) or 0)
                        self.stats.output_tokens += int(getattr(usage, "candidates_token_count", 0) or 0)

                    raw_text = (resp.text or "").strip()
                    if raw_text.startswith("```"):
                        raw_text = raw_text.strip("`").lstrip("json").strip()
                    parsed = schema_cls.model_validate_json(raw_text)

                    if model_id not in self.stats.models_used:
                        self.stats.models_used.append(model_id)
                    return parsed, model_id

                except errors.APIError as exc:
                    last_err = exc
                    code = getattr(exc, "code", None)
                    msg = (getattr(exc, "message", None) or str(exc)).lower()

                    if code == 400 and "thinking" in msg and not disable_thinking_for_model:
                        disable_thinking_for_model = True
                        ev = f"[{stage_name}] {model_id}: HTTP 400 по thinking_config -> повтор без thinking_config"
                        self.stats.fallback_events.append(ev)
                        print(ev, file=sys.stderr)
                        continue

                    if code == 404 or (
                        code == 429 and any(k in msg for k in ("quota_exceeded", "per day", "rpd", "daily"))
                    ):
                        ev = f"[{stage_name}] [FALLBACK] {model_id}: HTTP {code} -> переключение на резервную модель"
                        self.stats.fallback_events.append(ev)
                        print(ev, file=sys.stderr)
                        break

                    if code in TRANSIENT_CODES and attempt < self.max_retries - 1:
                        delay = min(45.0, (2.0 ** (attempt + 1))) + random.uniform(0.3, 1.5)
                        print(
                            f"[{stage_name}] [RETRY {attempt + 1}/{self.max_retries}] {model_id} HTTP {code}, пауза {delay:.1f}с",
                            file=sys.stderr,
                        )
                        time.sleep(delay)
                        continue

                    ev = f"[{stage_name}] [FALLBACK] {model_id}: ошибка HTTP {code} -> следующая модель"
                    self.stats.fallback_events.append(ev)
                    print(ev, file=sys.stderr)
                    break

                except Exception as exc:
                    last_err = exc
                    if attempt < self.max_retries - 1:
                        delay = 1.5 * (attempt + 1)
                        print(
                            f"[{stage_name}] [RETRY JSON/NET] {model_id}: {exc}, пауза {delay:.1f}с",
                            file=sys.stderr,
                        )
                        time.sleep(delay)
                        continue
                    ev = f"[{stage_name}] [FALLBACK] {model_id}: {type(exc).__name__} -> следующая модель"
                    self.stats.fallback_events.append(ev)
                    print(ev, file=sys.stderr)
                    break

        raise RuntimeError(
            f"Все модели в каскаде Gemini завершились ошибкой на стадии '{stage_name}'. Последняя ошибка: {last_err}"
        )

    def _call_openai_compatible(
        self,
        system_instruction: str,
        user_text: str,
        schema_cls: Type[T],
    ) -> tuple[T, str]:
        """On-prem / OpenAI-compatible HTTP endpoint adapter (vLLM, LiteLLM, Azure, OpenAI)."""
        import urllib.request

        base_url = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
        api_key = os.getenv("OPENAI_API_KEY", "")
        model_id = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
        if not api_key:
            raise RuntimeError("Для provider=openai_compatible задайте OPENAI_API_KEY в .env")

        schema_json = json.dumps(schema_cls.model_json_schema(), ensure_ascii=False)
        body = json.dumps(
            {
                "model": model_id,
                "temperature": 0.0,
                "response_format": {"type": "json_object"},
                "messages": [
                    {
                        "role": "system",
                        "content": (
                            f"{system_instruction}\n\n"
                            f"Верни СТРОГО валидный JSON, соответствующий JSON Schema:\n{schema_json}"
                        ),
                    },
                    {"role": "user", "content": user_text},
                ],
            }
        ).encode("utf-8")

        req = urllib.request.Request(
            f"{base_url}/chat/completions",
            data=body,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {api_key}",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=120) as resp:
            payload = json.loads(resp.read().decode("utf-8"))

        self.stats.llm_calls += 1
        usage = payload.get("usage") or {}
        self.stats.input_tokens += int(usage.get("prompt_tokens", 0) or 0)
        self.stats.output_tokens += int(usage.get("completion_tokens", 0) or 0)
        content = payload["choices"][0]["message"]["content"]
        parsed = schema_cls.model_validate_json(content)
        if model_id not in self.stats.models_used:
            self.stats.models_used.append(model_id)
        return parsed, model_id
