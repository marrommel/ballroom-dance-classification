from dataclasses import dataclass, field


@dataclass
class Config:
    # --- Architecture & General Setup ---
    model_name: str = "mobilenetv4_conv_small.e2400_r224_in1k"
    pretrained_weights: str = "./assets/mobilenetv4_conv_small_e2400_r224_in1k.safetensors"
    attention_fusion_layers: int = 2
    reduced_dim = 256
    rand_id: int = 97

    # --- Training Configuration ---
    max_fold: int = 3
    k_folds: int = 5
    epochs: int = 100
    early_stop_patience: int = 15
    batch_size: int = 32

    # --- Optimization & Learning Rates ---
    lr_backbone: float = 1e-5
    lr_feature_reduction: float = 5e-4
    lr_head: float = 5e-4
    weight_decay: float = 5e-2
    lr_scheduler_mode: str = "min"
    lr_patience: int = 5
    lr_factor: float = 0.5
    freeze_backbone_until_epoch: int = 5

    # --- Regularization & Augmentations ---
    backbone_drop_path_rate: float = 0.2
    head_dropout_rate: float = 0.3
    label_smoothing: float = 0.05
    time_shift_enabled = True
    spec_augment_enabled = True
    random_gain_enabled: bool = True
    random_eq_enabled: bool = False
    train_data_augmentation: bool = True
    train_data_mixup: bool = False
    mixup_rate: float = 0.25
    clip_weights: bool = False
    modality_dropout_rate: float = 0.0

    # --- Additional Data & Inference Settings ---
    spec_types: list[str] = field(default_factory=lambda: ["mel", "cqt", "temp"])
    data_base_dir = "./assets/image_embeddings"
    dance_classes: list[str] = field(
        default_factory=lambda: [
            "DiscoFox",
            "ChaChaCha",
            "Rumba",
            "Jive",
            "Quickstep",
            "Tango",
            "VienneseWaltz",
            "Waltz",
        ]
    )
    z_score_normalization_enabled = False
    chunk_duration: int = 10
    min_chunk_duration: int = 3
    inference_duration: int = 20
    inference_offset: int = 0
    inference_model_weights = "best_3_10_sec_attention_model.pt"