"""
Stage2 推理入口（纯算法逻辑，无IO）

职责：
- 加载 UNet 模型
- 对切片进行光照校正
- 返回内存结果
"""

import time
import torch
import numpy as np
from pathlib import Path
from typing import Optional, Dict, Any
from ..core.types import Stage2Result
from ..core.config import Stage2Config
from ..core.logger import get_logger
from .models.dual_stream_unet import RefGuidedUNet
from .reference_selection import (
    ReferenceSelectionError,
    apply_reference_sanity_check,
    build_ref_stack_9ch,
    geometry_gate_no_template,
    resolve_centers_and_blank,
    select_reference_indices_geometry,
)
from .output_decode import decode_stage2_output

logger = get_logger("stage2_correction.inference")


def _build_skipped_result(
    chip_id: str,
    chamber_slices: np.ndarray,
    processing_time: float,
    skipped_reason: str,
    gate_info: Dict[str, Any],
    stage1_metadata: Dict[str, Any],
    blank_index: Optional[int] = None,
) -> Stage2Result:
    ref_indices: Optional[list[int]] = None
    if blank_index is not None and 0 <= int(blank_index) < int(chamber_slices.shape[0]):
        ref_indices = [int(blank_index), int(blank_index), int(blank_index)]
    return Stage2Result(
        chip_id=chip_id,
        corrected_slices=np.asarray(chamber_slices).copy(),
        correction_params={
            "reference_mode": "stack",
            "reference_policy": "skipped",
            "blank_index": (None if blank_index is None else int(blank_index)),
            "reference_indices": ref_indices,
            "reference_confident": False,
            "reference_confidence_level": "fallback",
            "skipped": True,
            "skipped_reason": str(skipped_reason),
            "gate_pass": bool(gate_info.get("gate_pass", False)),
            "gate_reason": str(gate_info.get("gate_reason", "unknown")),
            "gate_reasons": gate_info.get("gate_reasons", []),
            "chip_center_px": gate_info.get("chip_center_px"),
            "c_used": gate_info.get("chip_center_px"),
            "perp_thr_used": float("nan"),
            "slice_order": stage1_metadata.get("slice_order", "unknown"),
        },
        metrics={
            "stage2_skipped": 1.0,
            "reference_confident": 0.0,
            "gate_pass": 0.0,
        },
        processing_time=float(processing_time),
    )


def infer_stage2(
    chip_id: str,
    chamber_slices: np.ndarray,
    config: Stage2Config,
    model: Optional[RefGuidedUNet] = None,
    stage1_metadata: Optional[Dict[str, Any]] = None,
    stage1_run_dir: Optional[Path] = None,
) -> Stage2Result:
    """
    Stage2 推理入口
    
    流程：
    1. 加载模型（如果未提供，且要求权重存在）
    2. 基于 blank + 几何先验自动选择 reference_indices
    3. 构建 ref_stack (H,W,9) 并逐腔室推理
    4. 返回内存结果（包含 reference 元数据）
    
    :param chip_id: 芯片ID
    :param chamber_slices: 切片数组 (12, H, W, 3) uint8
    :param config: Stage2 配置
    :param model: RefGuidedUNet 实例（批处理时复用）
    :param stage1_metadata: stage1_metadata.json 内容（用于 blank/centers）
    :param stage1_run_dir: Stage1 目录（用于加载 debug_geometry_alignment.json）
    :return: Stage2Result（内存对象）
    """
    start_time = time.time()
    stage1_metadata = stage1_metadata or {}

    # ==================== 加载模型 ====================
    device = torch.device(config.model.device)
    
    if model is None:
        logger.info(f"[{chip_id}] Initializing UNet model...")
        model = RefGuidedUNet(
            signal_channels=config.model.signal_channels,
            ref_channels=config.model.reference_channels,
            out_channels=config.model.out_channels,
            features=config.model.features
        ).to(device)
        
        # 加载权重（硬失败）
        if not config.weights_path:
            raise FileNotFoundError(
                f"[{chip_id}] Stage2 weights_path is required but missing"
            )
        weights_path = Path(config.weights_path)
        if not weights_path.exists():
            raise FileNotFoundError(
                f"[{chip_id}] Stage2 weights file not found: {weights_path}"
            )
        model.load_state_dict(torch.load(weights_path, map_location=device))
        logger.info(f"[{chip_id}] Loaded weights from {weights_path}")
        
        model.eval()
    
    # ==================== 数据准备 ====================
    # 检查输入
    if chamber_slices.shape[0] < 12:
        raise ValueError(f"Chip {chip_id}: Expected 12 slices, got {chamber_slices.shape[0]}")

    if str(config.reference_mode).strip().lower() != "stack":
        raise ValueError(
            f"[{chip_id}] Unsupported reference_mode='{config.reference_mode}'. "
            f"Only 'stack' is allowed."
        )

    run_dir = Path(stage1_run_dir) if stage1_run_dir is not None else Path(".")

    # ==================== Geometry Gate（轻量，无模板） ====================
    resolved_centers: Optional[np.ndarray] = None
    resolved_blank_idx: Optional[int] = None
    resolved_debug: Dict[str, Any] = {}
    gate_info: Dict[str, Any] = {"gate_pass": True, "gate_reason": "disabled"}
    if bool(getattr(config, "geometry_gate_enable", True)):
        try:
            resolved_centers, resolved_blank_idx, resolved_debug = resolve_centers_and_blank(
                stage1_run_dir=run_dir,
                stage1_meta=stage1_metadata,
            )
            gate_info = geometry_gate_no_template(
                centers=resolved_centers,
                pitch_px=getattr(config, "ref_pitch_px", None),
                outlier_k_mad=float(getattr(config, "gate_outlier_k_mad", 5.0)),
                max_radius_ratio=float(getattr(config, "gate_max_radius_ratio", 2.5)),
                radial_cluster_balance_tol=int(getattr(config, "gate_radial_cluster_balance_tol", 2)),
                min_cluster_sep_ratio=float(getattr(config, "gate_min_cluster_sep_ratio", 0.12)),
            )
        except Exception as exc:
            gate_info = {
                "gate_pass": False,
                "gate_reason": f"gate_unresolved:{exc}",
                "gate_reasons": ["gate_unresolved"],
            }

        if (not bool(gate_info.get("gate_pass", False))) and (not bool(getattr(config, "geometry_gate_allow_suspect", False))):
            skipped_reason = f"geometry_gate_failed:{gate_info.get('gate_reason', 'unknown')}"
            logger.warning(f"[{chip_id}] Stage2 skipped: {skipped_reason}")
            return _build_skipped_result(
                chip_id=chip_id,
                chamber_slices=chamber_slices,
                processing_time=(time.time() - start_time),
                skipped_reason=skipped_reason,
                gate_info=gate_info,
                stage1_metadata=stage1_metadata,
                blank_index=resolved_blank_idx,
            )

    # ==================== Reference 自动选择 ====================
    ref_policy = str(config.reference_policy).strip().lower()
    if ref_policy == "fixed_indices":
        if not config.reference_chambers or len(config.reference_chambers) != 3:
            raise ValueError(
                f"[{chip_id}] reference_policy=fixed_indices requires 3 reference_chambers"
            )
        selection = {
            "blank_index": int(config.reference_chambers[0]),
            "reference_indices": [int(x) for x in config.reference_chambers[:3]],
            "reference_confident": True,
            "reference_confidence_level": "confident",
            "reason": "fixed_indices",
            "pitch_px": float("nan"),
            "perp_thr_px": float("nan"),
            "candidate_count": 0,
            "chip_center_px": gate_info.get("chip_center_px"),
        }
        selection = apply_reference_sanity_check(
            chamber_slices=chamber_slices,
            selection=selection,
            ring_inner_ratio=config.ref_ring_inner_ratio,
            ring_outer_ratio=config.ref_ring_outer_ratio,
            intensity_margin=config.ref_intensity_margin,
            weak_delta_tol=float(getattr(config, "ref_weak_delta_tol", 0.03)),
            fallback_on_fail=False,
        )
        ref_stack = build_ref_stack_9ch(chamber_slices, selection["reference_indices"])
        selection_debug = {
            "centers_source": "fixed_indices",
            "blank_source": "fixed_indices",
            "gate": gate_info,
        }
    elif ref_policy == "blank_plus_inner2_geometry":
        try:
            if resolved_centers is None or resolved_blank_idx is None:
                centers, blank_idx, selection_debug = resolve_centers_and_blank(
                    stage1_run_dir=run_dir,
                    stage1_meta=stage1_metadata,
                )
            else:
                centers, blank_idx = resolved_centers, int(resolved_blank_idx)
                selection_debug = dict(resolved_debug)
            selection = select_reference_indices_geometry(
                centers=centers,
                blank_index=blank_idx,
                pitch_px=config.ref_pitch_px,
                perp_thr_ratio=config.ref_perp_thr_ratio,
            )
            if selection["reason"] == "ok":
                selection = apply_reference_sanity_check(
                    chamber_slices=chamber_slices,
                    selection=selection,
                    ring_inner_ratio=config.ref_ring_inner_ratio,
                    ring_outer_ratio=config.ref_ring_outer_ratio,
                    intensity_margin=config.ref_intensity_margin,
                    weak_delta_tol=float(getattr(config, "ref_weak_delta_tol", 0.03)),
                    fallback_on_fail=False,
                )
            else:
                # unresolved geometry: blank-only fallback (shape remains 9ch)
                selection["reference_indices"] = [int(selection["blank_index"])] * 3
                selection["reference_confident"] = False
                selection["reference_confidence_level"] = "fallback"
                selection["reason"] = "geometry_unresolved_blank_only"
                selection["intensity_stats"] = None
            ref_stack = build_ref_stack_9ch(chamber_slices, selection["reference_indices"])
            selection_debug["gate"] = gate_info
        except ReferenceSelectionError as exc:
            if bool(config.fail_on_reference_unresolved):
                raise
            # fallback: derive blank from metadata then blank-only
            fallback_blank = stage1_metadata.get("blank_index")
            if fallback_blank is None:
                fallback_blank = stage1_metadata.get("blank_id_pred")
            if fallback_blank is None:
                qm = stage1_metadata.get("quality_metrics", {}) if isinstance(stage1_metadata.get("quality_metrics"), dict) else {}
                fallback_blank = qm.get("blank_index", qm.get("blank_id_pred"))
            if fallback_blank is None:
                raise
            blank_idx = int(fallback_blank)
            selection_debug = {"centers_source": "unresolved", "blank_source": "metadata_fallback"}
            selection = {
                "blank_index": blank_idx,
                "reference_indices": [blank_idx, blank_idx, blank_idx],
                "reference_confident": False,
                "reference_confidence_level": "fallback",
                "reason": f"reference_unresolved_blank_only:{exc}",
                "pitch_px": float("nan"),
                "perp_thr_px": float("nan"),
                "candidate_count": 0,
                "intensity_stats": None,
                "chip_center_px": gate_info.get("chip_center_px"),
            }
            ref_stack = build_ref_stack_9ch(chamber_slices, selection["reference_indices"])
            selection_debug["gate"] = gate_info
    else:
        raise ValueError(
            f"[{chip_id}] Unsupported reference_policy='{config.reference_policy}'. "
            "Allowed: blank_plus_inner2_geometry | fixed_indices"
        )

    # BGR×3 → RGB×3: model was trained in RGB space (channel 0=R, 1=G, 2=B)
    ref_stack = np.concatenate([
        ref_stack[:, :, 2::-1],    # blank: BGR→RGB
        ref_stack[:, :, 5:2:-1],   # ref2:  BGR→RGB
        ref_stack[:, :, 8:5:-1],   # ref1:  BGR→RGB
    ], axis=2)
    # (H,W,9) -> (1,9,H,W)
    ref_tensor = torch.from_numpy(ref_stack).permute(2, 0, 1).float().unsqueeze(0).to(device)
    logger.info(
        f"[{chip_id}] reference policy={config.reference_policy} mode={config.reference_mode} "
        f"gate_pass={gate_info.get('gate_pass', True)} "
        f"ref_in shape={tuple(ref_stack.shape)} model_in_channels="
        f"{int(config.model.signal_channels + config.model.reference_channels)}"
    )
    
    # ==================== 推理 ====================
    corrected_slices = []
    
    logger.info(f"[{chip_id}] Correcting {len(chamber_slices)} slices...")
    
    with torch.no_grad():
        first_decode_stats: Optional[Dict[str, Any]] = None
        for i, slice_img in enumerate(chamber_slices):
            # BGR→RGB, then to tensor (model expects RGB: ch0=R, ch1=G, ch2=B)
            slice_rgb = slice_img[:, :, ::-1].copy()
            signal_tensor = torch.from_numpy(slice_rgb).permute(2, 0, 1).float() / 255.0
            signal_tensor = signal_tensor.unsqueeze(0).to(device)  # (1, 3, H, W)
            
            # 推理
            raw_output = model(signal_tensor, ref_tensor)  # (1, 3, H, W)
            output, _, decode_dbg = decode_stage2_output(
                raw_out=raw_output,
                signal_in=signal_tensor,
                mode=str(getattr(config, "model_output_mode", "direct")),
                check_sigmoid=True,
                context=f"stage2_infer/{chip_id}",
            )
            if first_decode_stats is None:
                first_decode_stats = decode_dbg
                logger.info(
                    f"[{chip_id}] output_decode mode={getattr(config, 'model_output_mode', 'direct')} "
                    f"raw[min,max]=[{float(decode_dbg['raw']['min']):.6f}, {float(decode_dbg['raw']['max']):.6f}]"
                )
            
            # 转换回 uint8 (H, W, 3)，RGB→BGR 保持与输入一致（cv2 兼容）
            output_np = output.squeeze(0).cpu().permute(1, 2, 0).numpy()
            output_np = (output_np * 255).clip(0, 255).astype(np.uint8)
            output_np = output_np[:, :, ::-1].copy()  # RGB→BGR
            
            corrected_slices.append(output_np)
    
    corrected_slices = np.array(corrected_slices)  # (12, H, W, 3)
    
    # ==================== 计算耗时 ====================
    processing_time = time.time() - start_time
    
    # ==================== 返回内存结果 ====================
    result = Stage2Result(
        chip_id=chip_id,
        corrected_slices=corrected_slices,
        correction_params={
            "reference_mode": str(config.reference_mode),
            "reference_policy": str(config.reference_policy),
            "blank_index": int(selection["blank_index"]),
            "reference_indices": [int(x) for x in selection["reference_indices"]],
            "reference_confident": bool(selection.get("reference_confident", False)),
            "reference_confidence_level": str(selection.get("reference_confidence_level", "fallback")),
            "reason": str(selection.get("reason", "unknown")),
            "selection_debug": selection_debug,
            "intensity_stats": selection.get("intensity_stats"),
            "gate_pass": bool(gate_info.get("gate_pass", True)),
            "gate_reason": str(gate_info.get("gate_reason", "ok")),
            "gate_reasons": gate_info.get("gate_reasons", []),
            "c_used": selection.get("chip_center_px", gate_info.get("chip_center_px")),
            "perp_thr_used": float(selection.get("perp_thr_px", float("nan"))),
            "slice_order": stage1_metadata.get("slice_order", "unknown"),
            "model_output_mode": str(getattr(config, "model_output_mode", "direct")),
            "output_decode_debug_first_slice": first_decode_stats,
            "skipped": False,
        },
        metrics={
            "reference_candidate_count": float(selection.get("candidate_count", 0.0)),
            "reference_pitch_px": float(selection.get("pitch_px", float("nan"))),
            "reference_perp_thr_px": float(selection.get("perp_thr_px", float("nan"))),
            "reference_confident": float(1.0 if selection.get("reference_confident", False) else 0.0),
            "reference_confidence_level_confident": float(
                1.0 if str(selection.get("reference_confidence_level", "fallback")) == "confident" else 0.0
            ),
            "reference_confidence_level_weak": float(
                1.0 if str(selection.get("reference_confidence_level", "fallback")) == "weak" else 0.0
            ),
            "reference_confidence_level_fallback": float(
                1.0 if str(selection.get("reference_confidence_level", "fallback")) == "fallback" else 0.0
            ),
            "gate_pass": float(1.0 if gate_info.get("gate_pass", True) else 0.0),
        },
        processing_time=processing_time
    )
    
    logger.info(f"[{chip_id}] Stage2 inference complete in {processing_time:.2f}s")
    return result
