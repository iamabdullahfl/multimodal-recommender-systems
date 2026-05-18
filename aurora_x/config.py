from dataclasses import dataclass, field


@dataclass
class DataConfig:
    n_users: int = 200
    n_items: int = 1000
    n_interactions: int = 5000
    img_h: int = 224
    img_w: int = 224
    text_max_len: int = 64
    val_frac: float = 0.1
    test_frac: float = 0.1
    seed: int = 42


@dataclass
class ModelConfig:
    text_encoder: str = "bert-base-uncased"
    freeze_text: bool = True
    freeze_vision: bool = True
    fusion_hidden: int = 512
    embed_dim: int = 256
    dropout: float = 0.2


@dataclass
class TrainConfig:
    epochs: int = 20
    batch_size: int = 128
    lr: float = 3e-4
    bpr_margin: float = 1.0
    n_negatives: int = 4
    eval_every: int = 5
    checkpoint_dir: str = "checkpoints"
    device: str = "cpu"


@dataclass
class FAISSConfig:
    index_type: str = "Flat"
    metric: str = "IP"
    nprobe: int = 16


@dataclass
class ServerConfig:
    host: str = "0.0.0.0"
    port: int = 5000
    top_k: int = 10


@dataclass
class AuroraConfig:
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    faiss: FAISSConfig = field(default_factory=FAISSConfig)
    server: ServerConfig = field(default_factory=ServerConfig)


def get_config() -> AuroraConfig:
    return AuroraConfig()
