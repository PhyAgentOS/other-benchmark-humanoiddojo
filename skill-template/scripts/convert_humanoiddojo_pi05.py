#!/usr/bin/env python3
"""Self-contained converter: HumanoidDojo OpenPI Orbax Pi0.5 -> LeRobot 0.7 PI05Policy.

Converts official `HumanoidLab/apartment_pi05` (and any future HumanoidDojo OpenPI
Orbax OCDBT checkpoint such as office/retail/industry) into an immutable local
LeRobot 0.7 `PI05Policy` bundle directly loadable by unmodified `lerobot_infer >= 1.3.4`.

Requires only `jax` (CPU), `orbax-checkpoint`, `numpy`, `torch`, and `safetensors`
(no external `openpi` repository checkout or `transformers_replace` patch required).

Contract alignment with `HumanoidDojo-Benchmark/portable/evaluation/adapters/pi05.py`
and `g1_sonic_policy.py`:
- `Pi0Config(pi05=True, action_dim=80, action_horizon=16, max_token_len=256)`
- `observation.state`: 43-D `pi05_43` joint state (`QUANTILES` `q01/q99` normalization)
- `action`: 78-D `sonic64+hands14` (`QUANTILES` `q01/q99` unnormalization, `use_relative_actions=False`)
- `observation.images.ego_view` + 2 masked synthetic cameras (`empty_cameras=2`)
- `pi05_prepare_state_tokenizer_processor_step` (`discrete_state_input=True`, `max_state_dim=80`)
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path
from typing import Any

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import jax
import numpy as np
import orbax.checkpoint as ocp
import torch
from safetensors.torch import save_file

IMAGE_RESOLUTION = [224, 224]
MAX_STATE_DIM = 80
MAX_ACTION_DIM = 80
STATE_DIM = 43
ACTION_DIM = 78
TOKENIZER_NAME = "google/paligemma-3b-pt-224"
TOKENIZER_FILES = (
    "tokenizer_config.json",
    "tokenizer.json",
    "tokenizer.model",
    "special_tokens_map.json",
)
ACTION_FEATURE_NAMES = [
    *(f"motion_token_{i}" for i in range(64)),
    *(
        f"{side}_hand_{part}_joint"
        for side in ("left", "right")
        for part in ("thumb_0", "thumb_1", "thumb_2", "index_0", "index_1", "middle_0", "middle_1")
    ),
]


def _flatten_dict(tree: dict[str, Any], prefix: tuple[str, ...] = ()) -> dict[tuple[str, ...], Any]:
    out: dict[tuple[str, ...], Any] = {}
    for k, v in tree.items():
        kp = (*prefix, str(k))
        if isinstance(v, dict) and v:
            out.update(_flatten_dict(v, kp))
        else:
            out[kp] = v
    return out


def _unflatten_dict(flat: dict[tuple[str, ...], Any]) -> dict[str, Any]:
    root: dict[str, Any] = {}
    for kp, v in flat.items():
        cur = root
        for part in kp[:-1]:
            cur = cur.setdefault(part, {})
        cur[kp[-1]] = v
    return root


def restore_orbax_params(params_dir: Path) -> dict[str, Any]:
    params_dir = params_dir.resolve()
    with ocp.PyTreeCheckpointer() as ckptr:
        metadata = ckptr.metadata(params_dir)
        has_params_wrapper = "params" in metadata
        item = {"params": metadata["params"]} if has_params_wrapper else metadata
        restore_args = jax.tree.map(
            lambda _: ocp.ArrayRestoreArgs(sharding=None, restore_type=np.ndarray, dtype=np.float32),
            item,
        )
        restored = ckptr.restore(
            params_dir,
            ocp.args.PyTreeRestore(item=item, restore_args=restore_args),
        )
        params = restored["params"] if has_params_wrapper else restored

    while isinstance(params, dict) and "params" in params and "PaliGemma" not in params:
        params = params["params"]

    flat = _flatten_dict(params)
    if flat and all(kp[-1] == "value" for kp in flat):
        flat = {kp[:-1]: np.asarray(v, dtype=np.float32) for kp, v in flat.items()}
    else:
        flat = {kp: np.asarray(v, dtype=np.float32) for kp, v in flat.items()}
    return _unflatten_dict(flat)


def _slice_paligemma_and_expert(params: dict[str, Any]) -> dict[str, torch.Tensor]:
    pg_flat = {"/".join(kp): v for kp, v in _flatten_dict(params["PaliGemma"]).items()}
    out: dict[str, torch.Tensor] = {}

    # 1) SigLIP vision tower (27 layers, hidden_size=1152)
    v_hidden = 1152
    v_layers = 27
    out["paligemma_with_expert.paligemma.model.vision_tower.embeddings.patch_embedding.weight"] = (
        torch.from_numpy(pg_flat.pop("img/embedding/kernel").transpose(3, 2, 0, 1))
    )
    out["paligemma_with_expert.paligemma.model.vision_tower.embeddings.patch_embedding.bias"] = (
        torch.from_numpy(pg_flat.pop("img/embedding/bias"))
    )
    out["paligemma_with_expert.paligemma.model.vision_tower.embeddings.position_embedding.weight"] = (
        torch.from_numpy(pg_flat.pop("img/pos_embedding").reshape(-1, v_hidden))
    )

    ln0_s = pg_flat.pop("img/Transformer/encoderblock/LayerNorm_0/scale")
    ln0_b = pg_flat.pop("img/Transformer/encoderblock/LayerNorm_0/bias")
    ln1_s = pg_flat.pop("img/Transformer/encoderblock/LayerNorm_1/scale")
    ln1_b = pg_flat.pop("img/Transformer/encoderblock/LayerNorm_1/bias")
    mlp0_k = pg_flat.pop("img/Transformer/encoderblock/MlpBlock_0/Dense_0/kernel")
    mlp0_b = pg_flat.pop("img/Transformer/encoderblock/MlpBlock_0/Dense_0/bias")
    mlp1_k = pg_flat.pop("img/Transformer/encoderblock/MlpBlock_0/Dense_1/kernel")
    mlp1_b = pg_flat.pop("img/Transformer/encoderblock/MlpBlock_0/Dense_1/bias")
    att_k_k = pg_flat.pop("img/Transformer/encoderblock/MultiHeadDotProductAttention_0/key/kernel")
    att_k_b = pg_flat.pop("img/Transformer/encoderblock/MultiHeadDotProductAttention_0/key/bias")
    att_v_k = pg_flat.pop("img/Transformer/encoderblock/MultiHeadDotProductAttention_0/value/kernel")
    att_v_b = pg_flat.pop("img/Transformer/encoderblock/MultiHeadDotProductAttention_0/value/bias")
    att_q_k = pg_flat.pop("img/Transformer/encoderblock/MultiHeadDotProductAttention_0/query/kernel")
    att_q_b = pg_flat.pop("img/Transformer/encoderblock/MultiHeadDotProductAttention_0/query/bias")
    att_o_k = pg_flat.pop("img/Transformer/encoderblock/MultiHeadDotProductAttention_0/out/kernel")
    att_o_b = pg_flat.pop("img/Transformer/encoderblock/MultiHeadDotProductAttention_0/out/bias")

    for i in range(v_layers):
        p = f"paligemma_with_expert.paligemma.model.vision_tower.encoder.layers.{i}"
        out[f"{p}.layer_norm1.weight"] = torch.from_numpy(ln0_s[i].transpose())
        out[f"{p}.layer_norm1.bias"] = torch.from_numpy(ln0_b[i])
        out[f"{p}.layer_norm2.weight"] = torch.from_numpy(ln1_s[i].transpose())
        out[f"{p}.layer_norm2.bias"] = torch.from_numpy(ln1_b[i])
        out[f"{p}.mlp.fc1.weight"] = torch.from_numpy(mlp0_k[i].transpose())
        out[f"{p}.mlp.fc1.bias"] = torch.from_numpy(mlp0_b[i])
        out[f"{p}.mlp.fc2.weight"] = torch.from_numpy(mlp1_k[i].transpose())
        out[f"{p}.mlp.fc2.bias"] = torch.from_numpy(mlp1_b[i])
        out[f"{p}.self_attn.k_proj.weight"] = torch.from_numpy(att_k_k[i].reshape(-1, v_hidden).transpose())
        out[f"{p}.self_attn.k_proj.bias"] = torch.from_numpy(att_k_b[i].reshape(-1))
        out[f"{p}.self_attn.v_proj.weight"] = torch.from_numpy(att_v_k[i].reshape(-1, v_hidden).transpose())
        out[f"{p}.self_attn.v_proj.bias"] = torch.from_numpy(att_v_b[i].reshape(-1))
        out[f"{p}.self_attn.q_proj.weight"] = torch.from_numpy(att_q_k[i].reshape(-1, v_hidden).transpose())
        out[f"{p}.self_attn.q_proj.bias"] = torch.from_numpy(att_q_b[i].reshape(-1))
        out[f"{p}.self_attn.out_proj.weight"] = torch.from_numpy(att_o_k[i].reshape(-1, v_hidden).transpose())
        out[f"{p}.self_attn.out_proj.bias"] = torch.from_numpy(att_o_b[i].reshape(-1))

    out["paligemma_with_expert.paligemma.model.vision_tower.post_layernorm.weight"] = (
        torch.from_numpy(pg_flat.pop("img/Transformer/encoder_norm/scale").transpose())
    )
    out["paligemma_with_expert.paligemma.model.vision_tower.post_layernorm.bias"] = (
        torch.from_numpy(pg_flat.pop("img/Transformer/encoder_norm/bias"))
    )
    out["paligemma_with_expert.paligemma.model.multi_modal_projector.linear.weight"] = (
        torch.from_numpy(pg_flat.pop("img/head/kernel").transpose())
    )
    out["paligemma_with_expert.paligemma.model.multi_modal_projector.linear.bias"] = (
        torch.from_numpy(pg_flat.pop("img/head/bias"))
    )

    # 2) Gemma 2B language backbone (18 layers, hidden=2048, heads=8, head_dim=256)
    t_hidden, t_layers, t_heads, t_head_dim = 2048, 18, 8, 256
    embed_w = torch.from_numpy(pg_flat.pop("llm/embedder/input_embedding"))
    out["paligemma_with_expert.paligemma.model.language_model.embed_tokens.weight"] = embed_w
    out["paligemma_with_expert.paligemma.lm_head.weight"] = embed_w.clone()

    llm_o = pg_flat.pop("llm/layers/attn/attn_vec_einsum/w")
    llm_kv = pg_flat.pop("llm/layers/attn/kv_einsum/w")
    llm_q = pg_flat.pop("llm/layers/attn/q_einsum/w")
    llm_gate = pg_flat.pop("llm/layers/mlp/gating_einsum")
    llm_lin = pg_flat.pop("llm/layers/mlp/linear")
    llm_ln1 = pg_flat.pop("llm/layers/pre_attention_norm/scale")
    llm_ln2 = pg_flat.pop("llm/layers/pre_ffw_norm/scale")

    for i in range(t_layers):
        p = f"paligemma_with_expert.paligemma.model.language_model.layers.{i}"
        out[f"{p}.self_attn.q_proj.weight"] = torch.from_numpy(
            llm_q[i].transpose(0, 2, 1).reshape(t_heads * t_head_dim, t_hidden)
        )
        out[f"{p}.self_attn.k_proj.weight"] = torch.from_numpy(llm_kv[i, 0, 0].transpose())
        out[f"{p}.self_attn.v_proj.weight"] = torch.from_numpy(llm_kv[i, 1, 0].transpose())
        out[f"{p}.self_attn.o_proj.weight"] = torch.from_numpy(
            llm_o[i].transpose(2, 0, 1).reshape(t_heads * t_head_dim, t_hidden)
        )
        out[f"{p}.mlp.gate_proj.weight"] = torch.from_numpy(llm_gate[i, 0].transpose())
        out[f"{p}.mlp.up_proj.weight"] = torch.from_numpy(llm_gate[i, 1].transpose())
        out[f"{p}.mlp.down_proj.weight"] = torch.from_numpy(llm_lin[i].transpose())
        out[f"{p}.input_layernorm.weight"] = torch.from_numpy(llm_ln1[i])
        out[f"{p}.post_attention_layernorm.weight"] = torch.from_numpy(llm_ln2[i])

    out["paligemma_with_expert.paligemma.model.language_model.norm.weight"] = torch.from_numpy(
        pg_flat.pop("llm/final_norm/scale")
    )

    # 3) Gemma 300M action expert (18 layers, hidden=1024, heads=8, head_dim=256, Pi0.5 AdaRMS)
    e_hidden, e_layers, e_heads, e_head_dim = 1024, 18, 8, 256
    exp_o = pg_flat.pop("llm/layers/attn/attn_vec_einsum_1/w")
    exp_kv = pg_flat.pop("llm/layers/attn/kv_einsum_1/w")
    exp_q = pg_flat.pop("llm/layers/attn/q_einsum_1/w")
    exp_gate = pg_flat.pop("llm/layers/mlp_1/gating_einsum")
    exp_lin = pg_flat.pop("llm/layers/mlp_1/linear")

    is_pi05_adarms = "llm/layers/pre_attention_norm_1/Dense_0/kernel" in pg_flat
    if not is_pi05_adarms:
        raise ValueError("Expected Pi0.5 AdaRMS Dense_0 layers in action expert; got Pi0 non-AdaRMS checkpoint")

    exp_ln1_b = pg_flat.pop("llm/layers/pre_attention_norm_1/Dense_0/bias")
    exp_ln1_k = pg_flat.pop("llm/layers/pre_attention_norm_1/Dense_0/kernel")
    exp_ln2_b = pg_flat.pop("llm/layers/pre_ffw_norm_1/Dense_0/bias")
    exp_ln2_k = pg_flat.pop("llm/layers/pre_ffw_norm_1/Dense_0/kernel")

    for i in range(e_layers):
        p = f"paligemma_with_expert.gemma_expert.model.layers.{i}"
        out[f"{p}.self_attn.q_proj.weight"] = torch.from_numpy(
            exp_q[i].transpose(0, 2, 1).reshape(e_heads * e_head_dim, e_hidden)
        )
        out[f"{p}.self_attn.k_proj.weight"] = torch.from_numpy(exp_kv[i, 0, 0].transpose())
        out[f"{p}.self_attn.v_proj.weight"] = torch.from_numpy(exp_kv[i, 1, 0].transpose())
        out[f"{p}.self_attn.o_proj.weight"] = torch.from_numpy(
            exp_o[i].reshape(e_heads * e_head_dim, e_hidden).transpose(1, 0)
        )
        out[f"{p}.mlp.gate_proj.weight"] = torch.from_numpy(exp_gate[i, 0].transpose())
        out[f"{p}.mlp.up_proj.weight"] = torch.from_numpy(exp_gate[i, 1].transpose())
        out[f"{p}.mlp.down_proj.weight"] = torch.from_numpy(exp_lin[i].transpose())
        out[f"{p}.input_layernorm.dense.bias"] = torch.from_numpy(exp_ln1_b[i])
        out[f"{p}.input_layernorm.dense.weight"] = torch.from_numpy(exp_ln1_k[i].transpose())
        out[f"{p}.post_attention_layernorm.dense.bias"] = torch.from_numpy(exp_ln2_b[i])
        out[f"{p}.post_attention_layernorm.dense.weight"] = torch.from_numpy(exp_ln2_k[i].transpose())

    out["paligemma_with_expert.gemma_expert.model.norm.dense.bias"] = torch.from_numpy(
        pg_flat.pop("llm/final_norm_1/Dense_0/bias")
    )
    out["paligemma_with_expert.gemma_expert.model.norm.dense.weight"] = torch.from_numpy(
        pg_flat.pop("llm/final_norm_1/Dense_0/kernel").transpose()
    )

    if pg_flat:
        raise RuntimeError(f"Unconsumed PaliGemma/Expert Orbax keys: {sorted(pg_flat)}")

    # 4) Action & flow-time projections (80-D action expert projections!)
    for key in ("action_in_proj", "action_out_proj", "time_mlp_in", "time_mlp_out"):
        out[f"{key}.weight"] = torch.from_numpy(params[key]["kernel"].transpose())
        out[f"{key}.bias"] = torch.from_numpy(params[key]["bias"])

    return out


def convert_checkpoint(
    *,
    orbax_ckpt_dir: Path,
    dst_dir: Path,
    tokenizer_dir: Path,
    precision: str = "bfloat16",
    action_horizon: int = 16,
    n_action_steps: int = 10,
) -> None:
    params_dir = orbax_ckpt_dir / "params" if (orbax_ckpt_dir / "params").is_dir() else orbax_ckpt_dir
    search_root = params_dir.parent
    norm_candidates = sorted(search_root.rglob("norm_stats.json"))
    if not norm_candidates:
        raise FileNotFoundError(f"norm_stats.json not found under {search_root}")
    norm_path = norm_candidates[0]
    raw_norm = json.loads(norm_path.read_text(encoding="utf-8"))
    norm_stats = raw_norm.get("norm_stats", raw_norm)

    for key, expected_w in (("state", STATE_DIM), ("actions", ACTION_DIM)):
        if key not in norm_stats:
            raise KeyError(f"Missing {key!r} in {norm_path}")
        q01 = np.asarray(norm_stats[key]["q01"], dtype=np.float32)
        q99 = np.asarray(norm_stats[key]["q99"], dtype=np.float32)
        if q01.shape != (expected_w,) or q99.shape != (expected_w,):
            raise ValueError(f"{key} quantile shape mismatch: got {q01.shape}, expected ({expected_w},)")

    print(f"[convert_humanoiddojo_pi05] Restoring Orbax OCDBT params from {params_dir}...", flush=True)
    params = restore_orbax_params(params_dir)
    tensors = _slice_paligemma_and_expert(params)

    assert tuple(tensors["action_in_proj.weight"].shape) == (1024, MAX_ACTION_DIM), (
        f"Unexpected action_in_proj.weight shape: {tensors['action_in_proj.weight'].shape}"
    )
    assert tuple(tensors["action_out_proj.weight"].shape) == (MAX_ACTION_DIM, 1024), (
        f"Unexpected action_out_proj.weight shape: {tensors['action_out_proj.weight'].shape}"
    )

    fp32_selectors = (
        "vision_tower",
        "multi_modal_projector",
        "input_layernorm",
        "post_attention_layernorm",
        "model.norm",
        "action_in_proj",
        "action_out_proj",
        "time_mlp_in",
        "time_mlp_out",
    )
    target_dtype = torch.bfloat16 if precision == "bfloat16" else torch.float32
    lerobot_tensors: dict[str, torch.Tensor] = {}
    for k, v in tensors.items():
        keep_fp32 = precision == "float32" or any(sel in k for sel in fp32_selectors)
        dt = torch.float32 if keep_fp32 else target_dtype
        lerobot_tensors[f"model.{k}"] = v.to(dtype=dt).contiguous()
    expert_lm_key = "model.paligemma_with_expert.gemma_expert.lm_head.weight"
    if expert_lm_key not in lerobot_tensors:
        lerobot_tensors[expert_lm_key] = torch.zeros((257152, 1024), dtype=target_dtype)

    dst_dir.mkdir(parents=True, exist_ok=True)
    save_file(lerobot_tensors, str(dst_dir / "model.safetensors"), metadata={"format": "pt"})

    input_features = {
        "observation.images.ego_view": {"type": "VISUAL", "shape": [3, 480, 640]},
        "observation.images.empty_camera_0": {"type": "VISUAL", "shape": [3, 480, 640]},
        "observation.images.empty_camera_1": {"type": "VISUAL", "shape": [3, 480, 640]},
        "observation.state": {"type": "STATE", "shape": [STATE_DIM]},
    }
    output_features = {
        "action": {"type": "ACTION", "shape": [ACTION_DIM]},
    }

    config = {
        "type": "pi05",
        "n_obs_steps": 1,
        "input_features": input_features,
        "output_features": output_features,
        "device": "cuda",
        "use_amp": True,
        "use_peft": False,
        "push_to_hub": False,
        "repo_id": None,
        "private": None,
        "tags": None,
        "license": "apache-2.0",
        "pretrained_path": None,
        "pretrained_revision": None,
        "paligemma_variant": "gemma_2b",
        "action_expert_variant": "gemma_300m",
        "dtype": precision,
        "chunk_size": int(action_horizon),
        "n_action_steps": int(n_action_steps),
        "max_state_dim": MAX_STATE_DIM,
        "max_action_dim": MAX_ACTION_DIM,
        "num_inference_steps": 10,
        "time_sampling_beta_alpha": 1.5,
        "time_sampling_beta_beta": 1.0,
        "time_sampling_scale": 0.999,
        "time_sampling_offset": 0.001,
        "min_period": 0.004,
        "max_period": 4.0,
        "use_relative_actions": False,
        "relative_exclude_joints": [],
        "action_feature_names": ACTION_FEATURE_NAMES,
        "rtc_config": None,
        "image_resolution": IMAGE_RESOLUTION,
        "empty_cameras": 2,
        "tokenizer_max_length": 256,
        "normalization_mapping": {
            "VISUAL": "IDENTITY",
            "STATE": "QUANTILES",
            "ACTION": "QUANTILES",
        },
        "gradient_checkpointing": False,
        "compile_model": False,
        "compile_mode": "default",
        "freeze_vision_encoder": False,
        "train_expert_only": False,
    }
    (dst_dir / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")

    def _t(vals: Any, width: int, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        return torch.tensor(np.asarray(vals)[:width], dtype=dtype)

    pre_stats: dict[str, torch.Tensor] = {}
    for feat, block, width in (
        ("observation.state", norm_stats["state"], STATE_DIM),
        ("action", norm_stats["actions"], ACTION_DIM),
    ):
        pre_stats[f"{feat}.mean"] = _t(block["mean"], width)
        pre_stats[f"{feat}.std"] = _t(block["std"], width)
        pre_stats[f"{feat}.q01"] = _t(block["q01"], width)
        pre_stats[f"{feat}.q99"] = _t(block["q99"], width)
        pre_stats[f"{feat}.min"] = _t(block["q01"], width)
        pre_stats[f"{feat}.max"] = _t(block["q99"], width)
        pre_stats[f"{feat}.count"] = torch.tensor([1], dtype=torch.int64)

    for cam in ("ego_view", "empty_camera_0", "empty_camera_1"):
        feat = f"observation.images.{cam}"
        pre_stats[f"{feat}.mean"] = torch.zeros(3, 1, 1)
        pre_stats[f"{feat}.std"] = torch.ones(3, 1, 1)
        pre_stats[f"{feat}.min"] = torch.zeros(3, 1, 1)
        pre_stats[f"{feat}.max"] = torch.ones(3, 1, 1)
        pre_stats[f"{feat}.count"] = torch.ones(1, 1, 1, dtype=torch.int64)

    post_stats = {k: v for k, v in pre_stats.items() if k.startswith("action.")}
    save_file(pre_stats, str(dst_dir / "policy_preprocessor_step_3_normalizer_processor.safetensors"))
    save_file(post_stats, str(dst_dir / "policy_postprocessor_step_0_unnormalizer_processor.safetensors"))

    features_all = {**input_features, **output_features}
    preprocessor = {
        "name": "policy_preprocessor",
        "steps": [
            {"registry_name": "rename_observations_processor", "config": {"rename_map": {}}},
            {"registry_name": "to_batch_processor", "config": {}},
            {
                "registry_name": "relative_actions_processor",
                "config": {
                    "enabled": False,
                    "exclude_joints": [],
                    "action_names": ACTION_FEATURE_NAMES,
                },
            },
            {
                "registry_name": "normalizer_processor",
                "config": {
                    "eps": 1e-08,
                    "features": features_all,
                    "norm_map": config["normalization_mapping"],
                },
                "state_file": "policy_preprocessor_step_3_normalizer_processor.safetensors",
            },
            {
                "registry_name": "pi05_prepare_state_tokenizer_processor_step",
                "config": {
                    "max_state_dim": MAX_STATE_DIM,
                    "task_key": "task",
                    "include_state_in_prompt": True,
                },
            },
            {
                "registry_name": "tokenizer_processor",
                "config": {
                    "max_length": config["tokenizer_max_length"],
                    "task_key": "task",
                    "padding_side": "right",
                    "padding": "max_length",
                    "truncation": True,
                    "tokenizer_name": TOKENIZER_NAME,
                },
            },
            {"registry_name": "device_processor", "config": {"device": "cuda", "float_dtype": None}},
        ],
    }
    postprocessor = {
        "name": "policy_postprocessor",
        "steps": [
            {
                "registry_name": "unnormalizer_processor",
                "config": {
                    "eps": 1e-08,
                    "features": {"action": output_features["action"]},
                    "norm_map": config["normalization_mapping"],
                },
                "state_file": "policy_postprocessor_step_0_unnormalizer_processor.safetensors",
            },
            {"registry_name": "absolute_actions_processor", "config": {"enabled": False}},
            {"registry_name": "device_processor", "config": {"device": "cpu", "float_dtype": None}},
        ],
    }
    (dst_dir / "policy_preprocessor.json").write_text(json.dumps(preprocessor, indent=2) + "\n", encoding="utf-8")
    (dst_dir / "policy_postprocessor.json").write_text(json.dumps(postprocessor, indent=2) + "\n", encoding="utf-8")

    for fname in TOKENIZER_FILES:
        src_f = tokenizer_dir / fname
        dst_f = dst_dir / fname
        if src_f.is_file() and src_f.resolve() != dst_f.resolve():
            shutil.copy2(src_f, dst_f)
    if (dst_dir / "tokenizer.model").is_file() and not (dst_dir / "spiece.model").exists():
        shutil.copy2(dst_dir / "tokenizer.model", dst_dir / "spiece.model")

    shutil.copy2(norm_path, dst_dir / "source_norm_stats.json")
    print(
        f"[convert_humanoiddojo_pi05] DONE: {len(lerobot_tensors)} tensors, "
        f"state={STATE_DIM}D -> action={ACTION_DIM}D ({precision}) -> {dst_dir}",
        flush=True,
    )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--orbax-dir", type=Path, required=True, help="Path to checkpoints/40000 (or params/)")
    ap.add_argument("--dst", type=Path, required=True, help="Output LeRobot 0.7 Pi0.5 directory")
    ap.add_argument("--tokenizer", type=Path, required=True, help="Local PaliGemma tokenizer directory")
    ap.add_argument("--precision", default="bfloat16", choices=("bfloat16", "float32"))
    ap.add_argument("--action-horizon", type=int, default=16)
    ap.add_argument("--n-action-steps", type=int, default=10)
    args = ap.parse_args()

    convert_checkpoint(
        orbax_ckpt_dir=args.orbax_dir.expanduser().resolve(),
        dst_dir=args.dst.expanduser().resolve(),
        tokenizer_dir=args.tokenizer.expanduser().resolve(),
        precision=args.precision,
        action_horizon=args.action_horizon,
        n_action_steps=args.n_action_steps,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
