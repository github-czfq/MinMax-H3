from __future__ import annotations

from dataclasses import dataclass


PINNED_WANGP_COMMIT = "82d70aba1fba90f4abb3f410146594ac8aa28e60"
WANGP_REPOSITORY = "https://github.com/deepbeepmeep/Wan2GP"
MODEL_REPOSITORY = "DeepBeepMeep/MiniMax-H3"
MODEL_REPOSITORY_REVISION = "fec7846aef352e58a1cfb699455e3d104281e68b"


@dataclass(frozen=True)
class TensorSignature:
    key: str
    dtype: str
    shape: tuple[int, ...]


@dataclass(frozen=True)
class ModelSpec:
    key: str
    role: str
    canonical_path: str
    size: int
    sha256: str
    aliases: tuple[str, ...] = ()
    alternate_artifacts: tuple[tuple[int, str], ...] = ()
    required_tensor_keys: tuple[str, ...] = ()
    required_tensor_signatures: tuple[TensorSignature, ...] = ()

    @property
    def canonical_name(self) -> str:
        return self.canonical_path.replace("\\", "/").split("/")[-1]

    @property
    def accepted_sizes(self) -> tuple[int, ...]:
        return (self.size, *(size for size, _ in self.alternate_artifacts))

    def accepted_hashes_for_size(self, size: int) -> tuple[str, ...]:
        hashes = [self.sha256] if size == self.size else []
        hashes.extend(digest for artifact_size, digest in self.alternate_artifacts if artifact_size == size)
        return tuple(hashes)


@dataclass(frozen=True)
class AuxiliarySpec:
    key: str
    canonical_path: str
    size: int
    sha256: str


MODEL_SPECS = (
    ModelSpec(
        key="fl2va_pruned_int8",
        role="fl2va_dit",
        canonical_path="MiniMax-H3-FL2VA-pruned_rank8_int8_convrot.safetensors",
        size=21057674787,
        sha256="30ff400f974b11a1ef13d216c5d9f6439a9c10322a3988b0374a39672ce286f0",
        aliases=("minimax_h3_fl2va_pruned_int8_convrot.safetensors",),
        alternate_artifacts=((
            20970379616,
            "e889202c41dafb67b10d67b97f0d8541508036a6090af23425a5c2615d03c47a",
        ),),
        required_tensor_keys=("adaln_t_table",),
        required_tensor_signatures=(TensorSignature("adaln_t_table", "F32", (1025, 8)),),
    ),
    ModelSpec(
        key="ref2va_pruned_int8",
        role="ref2va_dit",
        canonical_path="MiniMax-H3-Ref2VA-pruned_rank8_int8_convrot.safetensors",
        size=21057674788,
        sha256="e09db861c48d13560222948b4e38082bc21b1b7d4ddcaed9c865bf9c3233898c",
        aliases=("minimax_h3_ref2va_pruned_int8_convrot.safetensors",),
        alternate_artifacts=((
            20970379616,
            "9255f52b6677845ad238f20dfaafa94727053694127ab7f255c048f0f9365779",
        ),),
        required_tensor_keys=("adaln_t_table",),
        required_tensor_signatures=(TensorSignature("adaln_t_table", "F32", (1025, 8)),),
    ),
    ModelSpec(
        key="fl2va_full_int8",
        role="fl2va_dit_full",
        canonical_path="MiniMax-H3-FL2VA_int8_convrot.safetensors",
        size=34038903007,
        sha256="83a36b67776962f44087f2f7c12d95791393f3cce1ef898efc90405216e7b0c0",
        aliases=("minimax_h3_fl2va_int8_convrot.safetensors",),
        alternate_artifacts=((
            34038892334,
            "7ad4c73e6e378b822ffd1629f27f632d3787d95f5e468e3af958f98c58df96a5",
        ),),
    ),
    ModelSpec(
        key="ref2va_full_int8",
        role="ref2va_dit_full",
        canonical_path="MiniMax-H3-Ref2VA_int8_convrot.safetensors",
        size=34038903008,
        sha256="d9ba725b2920bb5ffb4ab8e2514f77264df59a5f05513613513f6fb5d9d6f749",
        aliases=("minimax_h3_ref2va_int8_convrot.safetensors",),
        alternate_artifacts=((
            34038894550,
            "9eef934046a0671bc8a5daf87100705e1478419c574cfde70c50fbe6885f76a9",
        ),),
    ),
    ModelSpec(
        key="qwen_nvfp4",
        role="text_encoder",
        canonical_path="Qwen3-VL-32B-Instruct/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
        size=15687142551,
        sha256="35a88d51044231fe332301d7a62aa81e3f2cba62febeb446e2c1e3e0ef76f2c6",
        aliases=("qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",),
    ),
    ModelSpec(
        key="video_vae",
        role="video_vae",
        canonical_path="MiniMax-H3-video_vae_fp16.safetensors",
        size=5207806512,
        sha256="455010492bb59a9cc7b8f1ee23905b22a10079f89490adbf820a1728efcaea6b",
        aliases=("minimax_h3_video_vae_fp16.safetensors",),
        alternate_artifacts=((
            5207808496,
            "7c1f131492e7eddacaac9069a61b81bdd39de5cc96561e677c5eab1cdce5e522",
        ),),
        required_tensor_signatures=(
            TensorSignature("post_quant_conv.weight", "F16", (24, 24, 1, 1, 1)),
            TensorSignature("quant_conv.weight", "F16", (48, 48, 1, 1, 1)),
        ),
    ),
    ModelSpec(
        key="audio_vae",
        role="audio_vae",
        canonical_path="MiniMax-H3-audio_vae_fp32.safetensors",
        size=605429308,
        sha256="37dddc2f3e6d5d5139d823d5ea283bbf304dadcb885b1ccda818aa13dade5ea2",
        aliases=("minimax_h3_audio_vae_fp32.safetensors",),
        alternate_artifacts=((
            605254808,
            "8e505d95dd1561d47abd43d4238fd40d9bb1ae9e147ed0a4cba778d76ae4db48",
        ),),
        required_tensor_signatures=(
            TensorSignature("mean_proj.weight", "F32", (32, 32, 1)),
            TensorSignature("logs_proj.weight", "F32", (32, 32, 1)),
        ),
    ),
)


TEXT_ENCODER_AUXILIARY = (
    AuxiliarySpec(
        "qwen_config",
        "Qwen3-VL-32B-Instruct/config.json",
        1474,
        "d2dd0c60d01b9e195d9447c52da61c7302d28828524914c044d9c6e1b81d0427",
    ),
    AuxiliarySpec(
        "qwen_tokenizer",
        "Qwen3-VL-32B-Instruct/tokenizer.json",
        7032403,
        "a5d85b6dcc535e6b93115a9ef287e6132fdbf30270da6218194ba742261173c7",
    ),
    AuxiliarySpec(
        "qwen_tokenizer_config",
        "Qwen3-VL-32B-Instruct/tokenizer_config.json",
        11004,
        "0a05d1d0c5b7205132d3815dbb5c3e9912c926a00e0bbf32f67f7afaaa200542",
    ),
    AuxiliarySpec(
        "qwen_preprocessor_config",
        "Qwen3-VL-32B-Instruct/preprocessor_config.json",
        390,
        "27225450ac9c6529872ee1924fcb0962ff5634834f817040f444118116f4e516",
    ),
    AuxiliarySpec(
        "qwen_vocab",
        "Qwen3-VL-32B-Instruct/vocab.json",
        2776833,
        "ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910",
    ),
)


SPEC_BY_KEY = {spec.key: spec for spec in MODEL_SPECS}


def required_model_keys(reference_mode: bool, full_model: bool = False) -> tuple[str, ...]:
    if reference_mode:
        dit = "ref2va_full_int8" if full_model else "ref2va_pruned_int8"
    else:
        dit = "fl2va_full_int8" if full_model else "fl2va_pruned_int8"
    return dit, "qwen_nvfp4", "video_vae", "audio_vae"
