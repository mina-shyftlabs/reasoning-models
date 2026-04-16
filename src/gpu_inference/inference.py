import uuid

from transformers import AutoTokenizer
from vllm import AsyncEngineArgs, AsyncLLMEngine, SamplingParams

from gpu_inference.config import settings


class InferenceEngine:
    def load(self) -> None:
        model_path = settings.model_dir or settings.model_id
        self._engine = AsyncLLMEngine.from_engine_args(AsyncEngineArgs(
            model=model_path,
            tensor_parallel_size=settings.tensor_parallel_size,
            pipeline_parallel_size=settings.pipeline_parallel_size,
            gpu_memory_utilization=settings.gpu_memory_utilization,
            max_model_len=settings.max_model_len,
            trust_remote_code=True,
            dtype="auto",
        ))
        self._tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)

    def unload(self) -> None:
        self._engine = None
        self._tokenizer = None

    async def generate(self, messages: list[dict], **kwargs) -> str:
        text = ""
        async for chunk in self.stream_generate(messages, **kwargs):
            text += chunk
        return text

    async def stream_generate(
        self,
        messages: list[dict],
        *,
        max_tokens: int | None = None,
        temperature: float | None = None,
        top_p: float | None = None,
        top_k: int | None = None,
    ):
        prompt = self._tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        sp = SamplingParams(
            max_tokens=max_tokens or settings.max_tokens,
            temperature=temperature if temperature is not None else settings.temperature,
            top_p=top_p if top_p is not None else settings.top_p,
            top_k=top_k if top_k is not None else settings.top_k,
        )
        prev_len = 0
        async for output in self._engine.generate(prompt, sp, str(uuid.uuid4())):
            text = output.outputs[0].text
            delta = text[prev_len:]
            prev_len = len(text)
            if delta:
                yield delta


