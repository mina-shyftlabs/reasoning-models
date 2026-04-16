import json
import time
import uuid

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from ray import serve

from gpu_inference.config import settings
from gpu_inference.inference import InferenceEngine

app = FastAPI(
    title="Phi-4 Inference API",
    description="OpenAI-compatible chat completions endpoint backed by vLLM + Ray Serve",
)


# ── Request / response schemas (OpenAI-compatible subset) ─────────────────────

class Message(BaseModel):
    role: str
    content: str


class ChatCompletionRequest(BaseModel):
    model: str = settings.model_id
    messages: list[Message]
    stream: bool = False
    max_tokens: int | None = None
    temperature: float | None = None
    top_p: float | None = None
    top_k: int | None = None


class Choice(BaseModel):
    index: int = 0
    message: Message
    finish_reason: str = "stop"


class ChatCompletionResponse(BaseModel):
    id: str = Field(default_factory=lambda: f"chatcmpl-{uuid.uuid4().hex}")
    object: str = "chat.completion"
    created: int = Field(default_factory=lambda: int(time.time()))
    model: str = settings.model_id
    choices: list[Choice]


# ── Helpers ───────────────────────────────────────────────────────────────────

def _sse_chunk(completion_id: str, delta: str, finish_reason: str | None = None) -> str:
    payload = {
        "id": completion_id,
        "object": "chat.completion.chunk",
        "created": int(time.time()),
        "model": settings.model_id,
        "choices": [
            {
                "index": 0,
                "delta": {"role": "assistant", "content": delta},
                "finish_reason": finish_reason,
            }
        ],
    }
    return f"data: {json.dumps(payload)}\n\n"


# ── Ray Serve deployment ──────────────────────────────────────────────────────

@serve.deployment(
    num_replicas=1,
    ray_actor_options={
        "num_gpus": settings.tensor_parallel_size * settings.pipeline_parallel_size
    },
)
@serve.ingress(app)
class InferenceDeployment:
    def __init__(self):
        self._engine = InferenceEngine()
        self._engine.load()

    async def _stream_response(self, request: ChatCompletionRequest):
        completion_id = f"chatcmpl-{uuid.uuid4().hex}"
        messages = [m.model_dump() for m in request.messages]
        async for delta in self._engine.stream_generate(
            messages,
            max_tokens=request.max_tokens,
            temperature=request.temperature,
            top_p=request.top_p,
            top_k=request.top_k,
        ):
            yield _sse_chunk(completion_id, delta)
        yield _sse_chunk(completion_id, "", finish_reason="stop")
        yield "data: [DONE]\n\n"

    @app.get("/health")
    def health(self) -> dict:
        return {"status": "ok", "model": settings.model_id}

    @app.post("/v1/chat/completions")
    async def chat_completions(self, request: ChatCompletionRequest):
        if not request.messages:
            raise HTTPException(status_code=422, detail="messages must not be empty")

        if request.stream:
            return StreamingResponse(
                self._stream_response(request),
                media_type="text/event-stream",
                headers={"X-Accel-Buffering": "no"},
            )

        messages = [m.model_dump() for m in request.messages]
        text = await self._engine.generate(
            messages,
            max_tokens=request.max_tokens,
            temperature=request.temperature,
            top_p=request.top_p,
            top_k=request.top_k,
        )
        return ChatCompletionResponse(
            choices=[Choice(message=Message(role="assistant", content=text))]
        )


deployment = InferenceDeployment.bind()
