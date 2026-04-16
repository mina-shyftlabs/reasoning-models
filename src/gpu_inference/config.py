from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    # Model
    model_id: str = "microsoft/phi-4"
    # Local path to pre-downloaded weights; falls back to HF download if empty
    model_dir: str = ""

    # vLLM parallelism
    tensor_parallel_size: int = 1
    pipeline_parallel_size: int = 1

    # vLLM memory
    gpu_memory_utilization: float = 0.90
    max_model_len: int = 16384

    # Generation defaults
    max_tokens: int = 4096
    temperature: float = 0.6
    top_p: float = 0.95
    top_k: int = 20

    class Config:
        env_file = ".env"


settings = Settings()
