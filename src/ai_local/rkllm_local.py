"""Cliente LLM local en NPU Rockchip (RKLLM) con streaming y respaldo Ollama CPU."""

import asyncio
import ctypes
from pathlib import Path
import time
from typing import Any, AsyncIterator, Callable, List, Optional

from src.core.errors import DependencyUnavailableError
from src.core.logging import get_logger
from src.interfaces.ai import AIRequest, AIResponse, ILocalAIClient

logger = get_logger("ai_local.rkllm")

RKLLM_RUN_NORMAL = 0
RKLLM_RUN_WAITING = 1
RKLLM_RUN_FINISH = 2
RKLLM_RUN_ERROR = 3

RKLLM_INPUT_PROMPT = 0
RKLLM_INFER_GENERATE = 0


class _RKLLMExtendParam(ctypes.Structure):
    _fields_ = [
        ("base_domain_id", ctypes.c_int32),
        ("embed_flash", ctypes.c_int8),
        ("enabled_cpus_num", ctypes.c_int8),
        ("enabled_cpus_mask", ctypes.c_uint32),
        ("n_batch", ctypes.c_uint8),
        ("use_cross_attn", ctypes.c_int8),
        ("reserved", ctypes.c_uint8 * 104),
    ]


class _RKLLMParam(ctypes.Structure):
    _fields_ = [
        ("model_path", ctypes.c_char_p),
        ("max_context_len", ctypes.c_int32),
        ("max_new_tokens", ctypes.c_int32),
        ("top_k", ctypes.c_int32),
        ("n_keep", ctypes.c_int32),
        ("top_p", ctypes.c_float),
        ("temperature", ctypes.c_float),
        ("repeat_penalty", ctypes.c_float),
        ("frequency_penalty", ctypes.c_float),
        ("presence_penalty", ctypes.c_float),
        ("mirostat", ctypes.c_int32),
        ("mirostat_tau", ctypes.c_float),
        ("mirostat_eta", ctypes.c_float),
        ("skip_special_token", ctypes.c_bool),
        ("ignore_eos_token", ctypes.c_bool),
        ("is_async", ctypes.c_bool),
        ("extend_param", _RKLLMExtendParam),
    ]


class _RKLLMInputUnion(ctypes.Union):
    _fields_ = [
        ("prompt_input", ctypes.c_char_p),
        ("_pad", ctypes.c_uint8 * 160),
    ]


class _RKLLMInput(ctypes.Structure):
    _fields_ = [
        ("role", ctypes.c_char_p),
        ("enable_thinking", ctypes.c_bool),
        ("input_type", ctypes.c_int),
        ("input", _RKLLMInputUnion),
    ]


class _RKLLMInferParam(ctypes.Structure):
    _fields_ = [
        ("mode", ctypes.c_int),
        ("lora_params", ctypes.c_void_p),
        ("prompt_cache_params", ctypes.c_void_p),
        ("sampling_params", ctypes.c_void_p),
        ("keep_history", ctypes.c_int),
        ("max_new_tokens", ctypes.c_int32),
    ]


class _RKLLMResultLastHiddenLayer(ctypes.Structure):
    _fields_ = [
        ("hidden_states", ctypes.c_void_p),
        ("embd_size", ctypes.c_int),
        ("num_tokens", ctypes.c_int),
    ]


class _RKLLMResultLogits(ctypes.Structure):
    _fields_ = [
        ("logits", ctypes.c_void_p),
        ("vocab_size", ctypes.c_int),
        ("num_tokens", ctypes.c_int),
    ]


class _RKLLMPerfStat(ctypes.Structure):
    _fields_ = [
        ("prefill_time_ms", ctypes.c_float),
        ("prefill_tokens", ctypes.c_int),
        ("generate_time_ms", ctypes.c_float),
        ("generate_tokens", ctypes.c_int),
        ("memory_usage_mb", ctypes.c_float),
    ]


class _RKLLMResult(ctypes.Structure):
    _fields_ = [
        ("text", ctypes.c_char_p),
        ("token_id", ctypes.c_int32),
        ("last_hidden_layer", _RKLLMResultLastHiddenLayer),
        ("logits", _RKLLMResultLogits),
        ("perf", _RKLLMPerfStat),
    ]


_CALLBACK_TYPE = ctypes.CFUNCTYPE(
    ctypes.c_int, ctypes.POINTER(_RKLLMResult), ctypes.c_void_p, ctypes.c_int
)


class _RKLLMCallback(ctypes.Structure):
    _fields_ = [
        ("result_callback", _CALLBACK_TYPE),
        ("result_userdata", ctypes.c_void_p),
        ("tokenizer_callback", ctypes.c_void_p),
        ("tokenizer_userdata", ctypes.c_void_p),
        ("embed_callback", ctypes.c_void_p),
        ("embed_userdata", ctypes.c_void_p),
    ]


_STOP_TOKENS = ("<|im_end|>", "<|endoftext|>", "<|im_start|>")


def _clean_rkllm_chunk(text: str) -> str:
    for tok in _STOP_TOKENS:
        text = text.replace(tok, "")
    return text


class RkllmLocalClient:
    """Ejecuta Qwen2.5-1.5B-Instruct en NPU RK3576 vía librkllmrt.so con respaldo a Ollama."""

    def __init__(
        self,
        model_path: str | Path = Path("/home/radxa/robot/models/rkllm/Qwen2.5-1.5B-Instruct.rkllm"),
        lib_path: str | Path = Path("/home/radxa/robot/models/rkllm/librkllmrt.so"),
        fallback_client: Optional[ILocalAIClient] = None,
        max_context_len: int = 1024,
        max_new_tokens: int = 64,
    ) -> None:
        self.model_path = Path(model_path)
        self.lib_path = Path(lib_path)
        self.fallback_client = fallback_client
        self.max_context_len = max_context_len
        self.max_new_tokens = max_new_tokens

        self._lib: Optional[ctypes.CDLL] = None
        self._handle = ctypes.c_void_p()
        self._cb_struct: Optional[_RKLLMCallback] = None
        self._cb_ref: Any = None
        self._token_sink: Optional[Callable[[str], None]] = None
        self._lock = asyncio.Lock()
        self._ready = False

    def active_device(self) -> str:
        if self._ready and self._handle.value:
            return "npu"
        if self.fallback_client is not None:
            return self.fallback_client.active_device()
        return "cpu"

    async def start(self) -> None:
        if self.fallback_client is not None:
            start_fn = getattr(self.fallback_client, "start", None)
            if callable(start_fn):
                await start_fn()
        if not self._ready:
            await asyncio.to_thread(self._init_sync)

    def _init_sync(self) -> bool:
        if not self.model_path.exists() or not self.lib_path.exists():
            logger.info(f"RKLLM no disponible ({self.model_path}); usando respaldo CPU")
            return False
        try:
            lib = ctypes.CDLL(str(self.lib_path))
            lib.rkllm_createDefaultParam.restype = _RKLLMParam
            lib.rkllm_init.argtypes = [
                ctypes.POINTER(ctypes.c_void_p),
                ctypes.POINTER(_RKLLMParam),
                ctypes.POINTER(_RKLLMCallback),
            ]
            lib.rkllm_init.restype = ctypes.c_int
            lib.rkllm_run.argtypes = [
                ctypes.c_void_p,
                ctypes.POINTER(_RKLLMInput),
                ctypes.POINTER(_RKLLMInferParam),
                ctypes.c_void_p,
            ]
            lib.rkllm_run.restype = ctypes.c_int
            lib.rkllm_destroy.argtypes = [ctypes.c_void_p]
            lib.rkllm_destroy.restype = ctypes.c_int

            def _on_result(result_ptr, _userdata, state):
                if state in (RKLLM_RUN_NORMAL, RKLLM_RUN_FINISH) and result_ptr:
                    txt = result_ptr.contents.text
                    if txt and self._token_sink is not None:
                        cleaned = _clean_rkllm_chunk(txt.decode("utf-8", errors="ignore"))
                        if cleaned:
                            self._token_sink(cleaned)
                return 0

            self._cb_ref = _CALLBACK_TYPE(_on_result)
            self._cb_struct = _RKLLMCallback(result_callback=self._cb_ref)

            param = lib.rkllm_createDefaultParam()
            param.model_path = str(self.model_path).encode("utf-8")
            param.max_context_len = self.max_context_len
            param.max_new_tokens = self.max_new_tokens
            param.top_k = 20
            param.top_p = 0.85
            param.temperature = 0.4
            param.repeat_penalty = 1.1
            param.skip_special_token = True
            param.is_async = False

            ret = lib.rkllm_init(ctypes.byref(self._handle), ctypes.byref(param), ctypes.byref(self._cb_struct))
            if ret != 0:
                logger.warning(f"rkllm_init falló con código {ret}; usando respaldo CPU")
                return False

            self._lib = lib
            self._ready = True
            logger.info(f"RkllmLocalClient activo en NPU ({self.model_path.name})")
            return True
        except Exception as exc:
            logger.warning(f"No se pudo inicializar RKLLM ({exc}); usando respaldo CPU")
            return False

    async def stop(self) -> None:
        self._ready = False
        async with self._lock:
            if self._lib and self._handle.value:
                try:
                    await asyncio.to_thread(self._lib.rkllm_destroy, self._handle)
                except Exception:
                    pass
                self._handle = ctypes.c_void_p()
        if self.fallback_client is not None:
            stop_fn = getattr(self.fallback_client, "stop", None)
            if callable(stop_fn):
                await stop_fn()

    async def health(self) -> bool:
        if self._ready and self._handle.value:
            return True
        if self.fallback_client is not None:
            return await self.fallback_client.health()
        return False

    def _run_sync(self, request: AIRequest) -> int:
        assert self._lib is not None
        sys_txt = _clean_rkllm_chunk(request.system_prompt or "Responde en español de forma breve y clara.")
        prompt = (
            f"<|im_start|>system\n{sys_txt}<|im_end|>\n"
            f"<|im_start|>user\n{_clean_rkllm_chunk(request.prompt)}<|im_end|>\n"
            "<|im_start|>assistant\n"
        )
        rk_input = _RKLLMInput()
        rk_input.role = b"user"
        rk_input.enable_thinking = False
        rk_input.input_type = RKLLM_INPUT_PROMPT
        rk_input.input.prompt_input = prompt.encode("utf-8")

        infer_param = _RKLLMInferParam()
        infer_param.mode = RKLLM_INFER_GENERATE
        infer_param.keep_history = 0
        infer_param.max_new_tokens = self.max_new_tokens

        return self._lib.rkllm_run(
            self._handle,
            ctypes.byref(rk_input),
            ctypes.byref(infer_param),
            None,
        )

    async def generate(self, request: AIRequest) -> AIResponse:
        if not self._ready or not self._handle.value:
            if self.fallback_client is not None:
                return await self.fallback_client.generate(request)
            raise DependencyUnavailableError("RKLLM NPU no disponible", dependency="local_rkllm")

        async with self._lock:
            t0 = time.perf_counter()
            chunks: List[str] = []
            self._token_sink = chunks.append
            native = asyncio.create_task(asyncio.to_thread(self._run_sync, request))
            try:
                ret = await asyncio.shield(native)
            finally:
                self._token_sink = None
                if not native.done():
                    await asyncio.shield(native)
            if ret != 0:
                if self.fallback_client is not None:
                    return await self.fallback_client.generate(request)
                raise DependencyUnavailableError(f"rkllm_run error {ret}", dependency="local_rkllm")

            text = "".join(chunks).strip()
            return AIResponse(
                text=text,
                model=self.model_path.name,
                source="local",
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                used_fallback=False,
            )

    async def generate_stream(self, request: AIRequest) -> AsyncIterator[str]:
        if not self._ready or not self._handle.value:
            if self.fallback_client is not None:
                stream_fn = getattr(self.fallback_client, "generate_stream", None)
                if callable(stream_fn):
                    async for chunk in stream_fn(request):
                        yield chunk
                    return
                resp = await self.fallback_client.generate(request)
                if resp.text:
                    yield resp.text
                return
            raise DependencyUnavailableError("RKLLM NPU no disponible", dependency="local_rkllm")

        loop = asyncio.get_running_loop()
        q: asyncio.Queue[Optional[str]] = asyncio.Queue()

        async with self._lock:
            self._token_sink = lambda tok: loop.call_soon_threadsafe(q.put_nowait, tok)

            def _worker() -> int:
                try:
                    return self._run_sync(request)
                finally:
                    loop.call_soon_threadsafe(q.put_nowait, None)

            run_task = asyncio.create_task(asyncio.to_thread(_worker))
            try:
                while True:
                    item = await q.get()
                    if item is None:
                        break
                    yield item
                ret = await asyncio.shield(run_task)
                if ret != 0:
                    raise DependencyUnavailableError(f"rkllm_run error {ret}", dependency="local_rkllm")
            finally:
                self._token_sink = None
                if not run_task.done():
                    await asyncio.shield(run_task)

