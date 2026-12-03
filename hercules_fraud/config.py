from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="HERCULES_", env_file=".env", extra="ignore")

    csv_path: Path = Path(r"D:\OneDrive - Software Shop Ltd\Desktop\order_data_qg.csv")
    database_url: str = f"sqlite:///{(ROOT / 'data' / 'hercules.db').as_posix()}"
    redis_url: str = "redis://localhost:6379/0"
    model_path: Path = ROOT / "models" / "artifacts" / "model.joblib"
    shadow_mode: bool = True
    threshold_flag: float = 0.55
    threshold_block: float = 0.90
    block_enabled: bool = False
    flag_rate_target: float = 0.02
    valid_fraction: float = 0.20


settings = Settings()

for _p in (ROOT / "data", ROOT / "models" / "artifacts"):
    _p.mkdir(parents=True, exist_ok=True)
