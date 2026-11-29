from pathlib import Path

from typing import Literal
from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_prefix="KA_", extra="ignore")

    log_level: str = "INFO"
    log_json: bool = False
    catalog_path: Path = Path("data/catalog")
    neo4j_uri: str = "bolt://localhost:7687"
    neo4j_user: str = "neo4j"
    neo4j_password: SecretStr = SecretStr("change-me")
    techdocs_path: Path = Path("data/techdocs")
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_dimensions: int = 384
    model_cache: Path = Path("data/models")
    catalog_source: Literal["file", "api"] = "file"
    backstage_url: str = "http://localhost:7007"
    backstage_token: SecretStr = SecretStr("")
    


settings = Settings()