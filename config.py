"""Central settings, loaded from .env. Import `settings` everywhere instead of reading os.environ."""
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=ROOT / ".env", extra="ignore")

    database_url: str = "postgresql://rag:rag@localhost:5432/ntrs"

    gemini_api_key: str = ""
    # Free-tier defaults (Gemini models are capped at 20 requests/day/model on a free key; Gemma is not).
    gemini_gen_model: str = "gemma-4-26b-a4b-it"            # answers
    gemini_fast_model: str = "gemma-4-26b-a4b-it"           # in-pipeline citation verification
    gemini_judge_model: str = "gemma-4-31b-it"              # eval only: drafting, critique, judging
    gemini_gen_fallbacks: str = "gemma-4-31b-it"            # comma-separated
    gemini_fast_fallbacks: str = "gemma-4-31b-it"
    gemini_judge_fallbacks: str = ""
    gemini_prices: str = ""                                 # "model=in/out,..." USD per 1M tokens
    gemini_embed_model: str = "gemini-embedding-001"

    embed_backend: str = "local"
    embed_model: str = "BAAI/bge-large-en-v1.5"
    embed_dim: int = 1024
    rerank_model: str = "BAAI/bge-reranker-large"

    ntrs_query: str = "propulsion"
    ntrs_min_year: int = 2018
    data_dir: Path = ROOT / "data"

    @property
    def pdf_dir(self) -> Path:
        return self.data_dir / "pdfs"

    @property
    def parsed_dir(self) -> Path:
        return self.data_dir / "parsed"

    @property
    def metadata_path(self) -> Path:
        return self.data_dir / "metadata.jsonl"


settings = Settings()
