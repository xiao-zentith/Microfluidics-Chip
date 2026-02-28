"""
UNet 训练器
继承自 v1.0 的 unet/model/train.py

功能：
- 训练循环（train_one_epoch）
- 验证（evaluate）
- 可视化（visualize_results）
- 指标计算（calculate_psnr）
"""

import torch
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from tqdm import tqdm
import random
from typing import Any, Callable, Dict, Tuple, Optional
from ..core.logger import get_logger
from .roi_utils import roi_psnr_torch
from .output_decode import decode_stage2_output

logger = get_logger("stage2_correction.trainer")

LOSS_COMPONENT_KEYS = (
    "mse",
    "cos",
    "pseudoratio",
    "logratio",
    "rgmean",
    "delta",
    "ccm_reg",
    "ratio_valid_fraction",
    "logratio_valid_fraction",
    "rgmean_valid_fraction",
)


def _empty_loss_components() -> Dict[str, float]:
    return {k: 0.0 for k in LOSS_COMPONENT_KEYS}


def _parse_loss_output(
    loss_output,
    pred: torch.Tensor,
    target: torch.Tensor,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """
    Backward-compatible loss output parser.

    Supported formats:
    1) (total, component_dict)
    2) (total, mse, cos)  # legacy ROIWeightedLoss
    3) total_tensor
    """
    device = pred.device
    dtype = pred.dtype

    def _to_tensor(x, default: float = 0.0) -> torch.Tensor:
        if isinstance(x, torch.Tensor):
            return x
        return torch.tensor(float(default if x is None else x), device=device, dtype=dtype)

    comp = {k: torch.tensor(0.0, device=device, dtype=dtype) for k in LOSS_COMPONENT_KEYS}

    if isinstance(loss_output, tuple):
        if len(loss_output) >= 2 and isinstance(loss_output[1], dict):
            total = _to_tensor(loss_output[0])
            src = loss_output[1]
            for k in LOSS_COMPONENT_KEYS:
                comp[k] = _to_tensor(src.get(k, 0.0))
            if "mse" not in src:
                comp["mse"] = total.detach()
            return total, comp

        if len(loss_output) >= 3:
            total = _to_tensor(loss_output[0])
            comp["mse"] = _to_tensor(loss_output[1])
            comp["cos"] = _to_tensor(loss_output[2])
            return total, comp

        if len(loss_output) == 1:
            total = _to_tensor(loss_output[0])
            comp["mse"] = total.detach()
            return total, comp

    if isinstance(loss_output, torch.Tensor):
        total = loss_output
        comp["mse"] = total.detach()
        return total, comp

    total = _to_tensor(loss_output, default=0.0)
    comp["mse"] = total.detach()
    return total, comp


# ==================== 工具函数 ====================

def calculate_psnr(img1: torch.Tensor, img2: torch.Tensor) -> torch.Tensor:
    """
    计算 PSNR (dB)
    
    :param img1: 预测图像 (B, 3, H, W)
    :param img2: 目标图像 (B, 3, H, W)
    :return: PSNR 值（dB）
    """
    mse = torch.mean((img1 - img2) ** 2)
    if mse == 0:
        return torch.tensor(100.0)
    return 20 * torch.log10(1.0 / torch.sqrt(mse))


def calculate_psnr_batch(img1: torch.Tensor, img2: torch.Tensor) -> torch.Tensor:
    """
    计算逐样本 PSNR，输入/输出:
    - img1/img2: (B, C, H, W)
    - return: (B,)
    """
    if img1.ndim != 4 or img2.ndim != 4:
        raise ValueError(f"PSNR batch expects BCHW tensors, got {img1.shape}, {img2.shape}")
    if img1.shape != img2.shape:
        raise ValueError(f"PSNR batch shape mismatch: {img1.shape} vs {img2.shape}")

    mse = torch.mean((img1 - img2) ** 2, dim=(1, 2, 3))
    mse_safe = torch.clamp(mse, min=1e-12)
    psnr = 20.0 * torch.log10(1.0 / torch.sqrt(mse_safe))
    psnr = torch.where(mse <= 1e-12, torch.full_like(psnr, 100.0), psnr)
    return psnr


def _forward_stage2_output(
    model: torch.nn.Module,
    signal: torch.Tensor,
    ref: torch.Tensor,
    *,
    model_output_mode: str,
    context: str,
) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, Any], Optional[Dict[str, torch.Tensor]]]:
    """
    Unified forward path for UNet/CCM families.
    - UNet branch: model returns raw tensor -> decode_stage2_output
    - CCM-like branch: model returns (pred, aux)
      If aux contains "delta_small", use it as delta for lambda_delta routing.
    """
    model_out = model(signal, ref)
    aux: Optional[Dict[str, torch.Tensor]] = None

    if isinstance(model_out, tuple):
        if len(model_out) < 1:
            raise ValueError("Model tuple output must contain at least prediction tensor.")
        pred = model_out[0]
        if not isinstance(pred, torch.Tensor):
            raise ValueError(f"Model tuple output[0] must be tensor, got {type(pred)}")
        pred = torch.clamp(pred, 0.0, 1.0)
        if len(model_out) >= 2 and isinstance(model_out[1], dict):
            aux = model_out[1]
        delta = pred - signal
        if isinstance(aux, dict) and isinstance(aux.get("delta_small"), torch.Tensor):
            d_small = aux.get("delta_small")
            if d_small is not None:
                if d_small.ndim != 4 or d_small.shape != pred.shape:
                    raise ValueError(
                        f"aux['delta_small'] must be BCHW and match pred shape, got {tuple(d_small.shape)} vs {tuple(pred.shape)}"
                    )
                delta = d_small
        dbg = {
            "mode": "tuple_model",
            "raw": {
                "min": float(pred.min().item()),
                "max": float(pred.max().item()),
                "mean": float(pred.mean().item()),
            },
            "pred": {
                "min": float(pred.min().item()),
                "max": float(pred.max().item()),
                "mean": float(pred.mean().item()),
            },
            "delta_abs_mean": float(torch.mean(torch.abs(delta)).item()),
            "delta_l2_mean": float(torch.mean(delta * delta).item()),
        }
        return pred, delta, dbg, aux

    if not isinstance(model_out, torch.Tensor):
        raise ValueError(f"Unsupported model output type: {type(model_out)}")
    pred, delta, dbg = decode_stage2_output(
        raw_out=model_out,
        signal_in=signal,
        mode=str(model_output_mode),
        check_sigmoid=True,
        context=context,
    )
    return pred, delta, dbg, aux


# ==================== 训练引擎 ====================

def train_one_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    criterion: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    epoch: int,
    model_output_mode: str = "direct",
) -> Tuple[float, float, float, Dict[str, float]]:
    """
    训练一个 epoch
    
    :param model: 模型
    :param loader: 数据加载器
    :param criterion: 损失函数
    :param optimizer: 优化器
    :param device: 设备
    :param epoch: 当前 epoch
    :return: (avg_total_loss, avg_pixel_loss, avg_cos_loss, avg_components)
    """
    model.train()
    running_loss = 0.0
    running_comp = _empty_loss_components()
    
    loop = tqdm(loader, desc=f"Epoch {epoch} [Train]")
    
    first_batch = True
    for signal, ref, gt in loop:
        signal, ref, gt = signal.to(device), ref.to(device), gt.to(device)
        
        optimizer.zero_grad()
        output, delta, decode_dbg, aux = _forward_stage2_output(
            model=model,
            signal=signal,
            ref=ref,
            model_output_mode=str(model_output_mode),
            context=f"train/epoch_{int(epoch)}",
        )
        if first_batch:
            logger.info(
                "[train][epoch=%d] output_decode mode=%s raw[min,max]=[%.6f, %.6f]",
                int(epoch),
                str(model_output_mode),
                float(decode_dbg["raw"]["min"]),
                float(decode_dbg["raw"]["max"]),
            )
            first_batch = False
        
        # 计算损失（兼容 legacy/composite 输出）
        loss_out = criterion(output, gt, delta=delta, aux=aux)
        loss, comp = _parse_loss_output(loss_out, pred=output, target=gt)
        
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item()
        for k in LOSS_COMPONENT_KEYS:
            running_comp[k] += float(comp[k].item())
        
        loop.set_postfix(
            loss=f"{loss.item():.4f}",
            mse=f"{float(comp['mse'].item()):.4f}",
            ratio=f"{float(comp['pseudoratio'].item()):.4f}",
            delta=f"{float(comp['delta'].item()):.4f}",
            ccm=f"{float(comp['ccm_reg'].item()):.4f}",
        )
    
    count = len(loader)
    avg_comp = {k: (running_comp[k] / count) for k in LOSS_COMPONENT_KEYS}
    return (
        running_loss / count,
        avg_comp["mse"],
        avg_comp["cos"],
        avg_comp,
    )


def evaluate(
    model: torch.nn.Module,
    loader: DataLoader,
    criterion: torch.nn.Module,
    device: torch.device,
    roi_radius: int = 20,
    model_output_mode: str = "direct",
) -> Tuple[float, float, float, Dict[str, float]]:
    """
    验证模型
    
    :param model: 模型
    :param loader: 验证数据加载器
    :param criterion: 损失函数
    :param device: 设备
    :return: (avg_loss, avg_psnr_full, avg_psnr_roi, avg_components)
    """
    model.eval()
    val_loss = 0.0
    val_psnr_full_sum = 0.0
    val_psnr_roi_sum = 0.0
    val_comp_sum = _empty_loss_components()
    n_samples = 0
    
    with torch.no_grad():
        first_batch = True
        for signal, ref, gt in loader:
            signal, ref, gt = signal.to(device), ref.to(device), gt.to(device)
            output, delta, decode_dbg, aux = _forward_stage2_output(
                model=model,
                signal=signal,
                ref=ref,
                model_output_mode=str(model_output_mode),
                context="eval",
            )
            if first_batch:
                logger.info(
                    "[eval] output_decode mode=%s raw[min,max]=[%.6f, %.6f]",
                    str(model_output_mode),
                    float(decode_dbg["raw"]["min"]),
                    float(decode_dbg["raw"]["max"]),
                )
                first_batch = False
            loss_out = criterion(output, gt, delta=delta, aux=aux)
            loss, comp = _parse_loss_output(loss_out, pred=output, target=gt)
            
            val_loss += loss.item()
            for k in LOSS_COMPONENT_KEYS:
                val_comp_sum[k] += float(comp[k].item())
            psnr_full_batch = calculate_psnr_batch(output, gt)
            psnr_roi_batch = roi_psnr_torch(
                pred=output,
                target=gt,
                roi_radius=int(roi_radius),
                eps=1e-12,
                max_val=1.0,
            )
            val_psnr_full_sum += float(psnr_full_batch.sum().item())
            val_psnr_roi_sum += float(psnr_roi_batch.sum().item())
            n_samples += int(output.shape[0])

    if n_samples <= 0:
        return float("nan"), float("nan"), float("nan"), _empty_loss_components()
    avg_comp = {k: (val_comp_sum[k] / len(loader)) for k in LOSS_COMPONENT_KEYS}
    return (
        val_loss / len(loader),
        val_psnr_full_sum / float(n_samples),
        val_psnr_roi_sum / float(n_samples),
        avg_comp,
    )


# ==================== 结果可视化 ====================

def visualize_results(
    model: torch.nn.Module,
    dataset,
    device: torch.device,
    epoch: int,
    save_dir: Path,
    model_output_mode: str = "direct",
):
    """
    结果可视化（论文级展示）
    
    展示：
    1. Input (Dirty)
    2. Ours Output
    3. Ground Truth
    4. Error Before
    5. Error After
    
    :param model: 模型
    :param dataset: 数据集
    :param device: 设备
    :param epoch: 当前 epoch
    :param save_dir: 保存目录
    """
    model.eval()
    
    # 随机取样
    idx = random.randint(0, len(dataset) - 1)
    signal, ref, gt = dataset[idx]
    
    # 推理
    signal_in = signal.unsqueeze(0).to(device)
    ref_in = ref.unsqueeze(0).to(device)
    
    with torch.no_grad():
        output, _, decode_dbg, _ = _forward_stage2_output(
            model=model,
            signal=signal_in,
            ref=ref_in,
            model_output_mode=str(model_output_mode),
            context=f"visualize/epoch_{int(epoch)}",
        )
    logger.info(
        "[visualize][epoch=%d] output_decode mode=%s raw[min,max]=[%.6f, %.6f]",
        int(epoch),
        str(model_output_mode),
        float(decode_dbg["raw"]["min"]),
        float(decode_dbg["raw"]["max"]),
    )
    
    # 辅助函数: Tensor -> Numpy Image (H, W, 3)
    def to_img(t: torch.Tensor) -> np.ndarray:
        return t.squeeze(0).cpu().permute(1, 2, 0).numpy()
    
    img_in = to_img(signal_in)
    img_out = to_img(output)
    img_gt = to_img(gt)
    
    # 计算差异图（RGB 距离）
    diff_before = np.sqrt(np.sum((img_in - img_gt)**2, axis=2))
    diff_after = np.sqrt(np.sum((img_out - img_gt)**2, axis=2))
    
    # 绘图
    fig, axes = plt.subplots(1, 5, figsize=(20, 4))
    
    axes[0].imshow(img_in)
    axes[0].set_title("Input (Dirty)")
    axes[0].axis('off')
    
    axes[1].imshow(img_out)
    axes[1].set_title("Ours Output")
    axes[1].axis('off')
    
    axes[2].imshow(img_gt)
    axes[2].set_title("Ground Truth")
    axes[2].axis('off')
    
    # 差异热力图
    axes[3].imshow(diff_before, cmap='jet', vmin=0, vmax=0.5)
    axes[3].set_title("Error Before")
    axes[3].axis('off')
    
    im = axes[4].imshow(diff_after, cmap='jet', vmin=0, vmax=0.5)
    axes[4].set_title("Error After (Ours)")
    axes[4].axis('off')
    
    plt.colorbar(im, ax=axes[4], fraction=0.046, pad=0.04)
    
    save_path = save_dir / f"epoch_{epoch}_vis.png"
    plt.savefig(save_path, bbox_inches='tight')
    plt.close()
    
    logger.info(f"Visualization saved: {save_path}")


# ==================== 训练曲线可视化 ====================

def plot_training_curves(history: dict, save_dir: Path):
    """
    绘制训练曲线
    
    展示：
    - Loss曲线（Train vs Val）
    - PSNR曲线（Val）
    - Learning Rate变化
    
    :param history: 训练历史字典
    :param save_dir: 保存目录
    """
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    n_epochs = len(history['train_loss'])
    epochs = range(1, n_epochs + 1)
    
    # 1. Training Loss
    axes[0, 0].plot(epochs, history['train_loss'], 'b-', label='Train Loss', linewidth=2)
    axes[0, 0].plot(epochs, history['val_loss'], 'r-', label='Val Loss', linewidth=2)
    axes[0, 0].set_xlabel('Epoch', fontsize=12)
    axes[0, 0].set_ylabel('Loss', fontsize=12)
    axes[0, 0].set_title('Training & Validation Loss', fontsize=14, fontweight='bold')
    axes[0, 0].legend(fontsize=10)
    axes[0, 0].grid(True, alpha=0.3)
    
    # 2. Validation PSNR (Full + ROI)
    val_psnr_full = history.get('val_psnr_full', history.get('val_psnr', []))
    val_psnr_roi = history.get('val_psnr_roi', val_psnr_full)
    axes[0, 1].plot(epochs, val_psnr_full, 'g-', linewidth=2, label='Val PSNR(full)')
    axes[0, 1].plot(epochs, val_psnr_roi, 'm-', linewidth=2, label='Val PSNR(ROI)')
    axes[0, 1].set_xlabel('Epoch', fontsize=12)
    axes[0, 1].set_ylabel('PSNR (dB)', fontsize=12)
    axes[0, 1].set_title('Validation PSNR', fontsize=14, fontweight='bold')
    axes[0, 1].grid(True, alpha=0.3)
    axes[0, 1].legend(fontsize=10)
    
    # 标记最佳点（以 ROI-PSNR 为准）
    best_idx = int(np.argmax(val_psnr_roi))
    best_psnr = float(val_psnr_roi[best_idx])
    axes[0, 1].scatter([best_idx + 1], [best_psnr], color='red', s=100, zorder=5)
    axes[0, 1].annotate(
        f'Best: {best_psnr:.2f} dB\n(Epoch {best_idx + 1})',
        xy=(best_idx + 1, best_psnr),
        xytext=(10, 10),
        textcoords='offset points',
        fontsize=10,
        bbox=dict(boxstyle='round,pad=0.5', fc='yellow', alpha=0.7),
        arrowprops=dict(arrowstyle='->', connectionstyle='arc3,rad=0')
    )
    
    # 3. Loss Components (Train)
    axes[1, 0].plot(epochs, history.get('train_pixel_loss', []), 'b-', label='MSE', linewidth=2)
    axes[1, 0].plot(epochs, history.get('train_cos_loss', []), 'r-', label='Cosine', linewidth=2)
    train_ratio = history.get('train_loss_pseudoratio', [])
    train_logratio = history.get('train_loss_logratio', [])
    train_delta = history.get('train_loss_delta', [])
    train_ccm = history.get('train_loss_ccm_reg', [])
    if len(train_ratio) == n_epochs:
        axes[1, 0].plot(range(1, len(train_ratio) + 1), train_ratio, 'g-', label='PseudoRatio', linewidth=1.5)
    if len(train_logratio) == n_epochs:
        axes[1, 0].plot(range(1, len(train_logratio) + 1), train_logratio, 'm-', label='LogRatio', linewidth=1.5)
    if len(train_delta) == n_epochs:
        axes[1, 0].plot(range(1, len(train_delta) + 1), train_delta, 'c-', label='Delta', linewidth=1.5)
    if len(train_ccm) == n_epochs:
        axes[1, 0].plot(range(1, len(train_ccm) + 1), train_ccm, 'k-', label='CCM-Reg', linewidth=1.5)
    axes[1, 0].set_xlabel('Epoch', fontsize=12)
    axes[1, 0].set_ylabel('Loss', fontsize=12)
    axes[1, 0].set_title('Training Loss Components', fontsize=14, fontweight='bold')
    axes[1, 0].legend(fontsize=10)
    axes[1, 0].grid(True, alpha=0.3)
    
    # 4. Learning Rate
    if 'learning_rate' in history:
        axes[1, 1].plot(epochs, history['learning_rate'], 'purple', linewidth=2)
        axes[1, 1].set_xlabel('Epoch', fontsize=12)
        axes[1, 1].set_ylabel('Learning Rate', fontsize=12)
        axes[1, 1].set_title('Learning Rate Schedule', fontsize=14, fontweight='bold')
        axes[1, 1].set_yscale('log')
        axes[1, 1].grid(True, alpha=0.3)
    else:
        axes[1, 1].text(0.5, 0.5, 'No LR history', 
                        ha='center', va='center', fontsize=14)
        axes[1, 1].axis('off')
    
    plt.tight_layout()
    save_path = save_dir / "training_curves.png"
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    logger.info(f"Training curves saved: {save_path}")


# ==================== 完整训练流程 ====================

def train_model(
    model: torch.nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    criterion: torch.nn.Module,
    device: torch.device,
    epochs: int = 100,
    lr: float = 1e-4,
    save_dir: Path = Path("runs/stage2_training"),
    visualize_every: int = 5,
    on_epoch_end: Optional[Callable[[Dict[str, Any]], None]] = None,
    on_train_end: Optional[Callable[[Dict[str, Any]], None]] = None,
    early_stop: bool = True,
    early_stop_patience: int = 30,
    early_stop_min_delta: float = 0.01,
    early_stop_min_epochs: int = 40,
    model_output_mode: str = "direct",
) -> dict:
    """
    完整训练流程
    
    :param model: 模型
    :param train_loader: 训练数据加载器
    :param val_loader: 验证数据加载器
    :param criterion: 损失函数
    :param device: 设备
    :param epochs: 训练轮数
    :param lr: 学习率
    :param save_dir: 保存目录
    :param visualize_every: 每隔多少 epoch 可视化一次
    :return: 训练历史（best_psnr, best_epoch等）
    """
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='max', factor=0.5, patience=10
    )
    
    # 训练历史记录
    history = {
        'train_loss': [],
        'train_pixel_loss': [],
        'train_cos_loss': [],
        'train_loss_pseudoratio': [],
        'train_loss_logratio': [],
        'train_loss_rgmean': [],
        'train_loss_delta': [],
        'train_loss_ccm_reg': [],
        'train_ratio_valid_fraction': [],
        'train_logratio_valid_fraction': [],
        'train_rgmean_valid_fraction': [],
        'val_loss': [],
        'val_loss_mse': [],
        'val_loss_cos': [],
        'val_loss_pseudoratio': [],
        'val_loss_logratio': [],
        'val_loss_rgmean': [],
        'val_loss_delta': [],
        'val_loss_ccm_reg': [],
        'val_ratio_valid_fraction': [],
        'val_logratio_valid_fraction': [],
        'val_rgmean_valid_fraction': [],
        'val_psnr': [],  # backward-compatible alias (full PSNR)
        'val_psnr_full': [],
        'val_psnr_roi': [],
        'learning_rate': [],
        'scheduler_metric': [],
        'scheduler_bad_epochs': [],
        'scheduler_patience': [],
        'lr_before_step': [],
        'lr_after_step': [],
        'lr_changed': [],
    }
    
    best_roi_psnr = 0.0
    best_psnr_full_at_best = 0.0
    best_epoch = 0
    no_improve_epochs = 0
    early_stop_triggered = False
    
    logger.info(f"Starting training for {epochs} epochs")
    logger.info(f"Saving to: {save_dir}")
    
    final_epoch = 0
    stop_epoch = 0
    stop_reason = "normal"
    pending_error: Optional[BaseException] = None
    final_model_path = save_dir / "final_model.pth"

    try:
        for epoch in range(1, epochs + 1):
            # Train
            t_loss, t_pix, t_cos, t_comp = train_one_epoch(
                model, train_loader, criterion, optimizer, device, epoch, model_output_mode=str(model_output_mode)
            )

            # Validation
            v_loss, v_psnr_full, v_psnr_roi, v_comp = evaluate(
                model=model,
                loader=val_loader,
                criterion=criterion,
                device=device,
                roi_radius=int(getattr(criterion, "roi_radius", 20)),
                model_output_mode=str(model_output_mode),
            )

            # 记录历史
            history['train_loss'].append(t_loss)
            history['train_pixel_loss'].append(t_pix)
            history['train_cos_loss'].append(t_cos)
            history['train_loss_pseudoratio'].append(float(t_comp['pseudoratio']))
            history['train_loss_logratio'].append(float(t_comp['logratio']))
            history['train_loss_rgmean'].append(float(t_comp['rgmean']))
            history['train_loss_delta'].append(float(t_comp['delta']))
            history['train_loss_ccm_reg'].append(float(t_comp['ccm_reg']))
            history['train_ratio_valid_fraction'].append(float(t_comp['ratio_valid_fraction']))
            history['train_logratio_valid_fraction'].append(float(t_comp['logratio_valid_fraction']))
            history['train_rgmean_valid_fraction'].append(float(t_comp['rgmean_valid_fraction']))
            history['val_loss'].append(v_loss)
            history['val_loss_mse'].append(float(v_comp['mse']))
            history['val_loss_cos'].append(float(v_comp['cos']))
            history['val_loss_pseudoratio'].append(float(v_comp['pseudoratio']))
            history['val_loss_logratio'].append(float(v_comp['logratio']))
            history['val_loss_rgmean'].append(float(v_comp['rgmean']))
            history['val_loss_delta'].append(float(v_comp['delta']))
            history['val_loss_ccm_reg'].append(float(v_comp['ccm_reg']))
            history['val_ratio_valid_fraction'].append(float(v_comp['ratio_valid_fraction']))
            history['val_logratio_valid_fraction'].append(float(v_comp['logratio_valid_fraction']))
            history['val_rgmean_valid_fraction'].append(float(v_comp['rgmean_valid_fraction']))
            history['val_psnr'].append(v_psnr_full)
            history['val_psnr_full'].append(v_psnr_full)
            history['val_psnr_roi'].append(v_psnr_roi)
            history['learning_rate'].append(optimizer.param_groups[0]['lr'])

            # Save Best (ROI-PSNR priority)
            improved = bool(v_psnr_roi > (best_roi_psnr + float(early_stop_min_delta)))
            if improved:
                best_roi_psnr = v_psnr_roi
                best_psnr_full_at_best = v_psnr_full
                best_epoch = epoch
                no_improve_epochs = 0
                model_path = save_dir / "best_model.pth"
                torch.save(model.state_dict(), model_path)
                torch.save(model.state_dict(), save_dir / "best.pth")
                logger.info(
                    "*** Best Model Saved (ROI-PSNR: %.2f dB, Full-PSNR: %.2f dB) ***",
                    best_roi_psnr,
                    best_psnr_full_at_best,
                )
            else:
                no_improve_epochs += 1

            # Visualize
            if epoch % visualize_every == 0:
                visualize_results(
                    model, val_loader.dataset, device, epoch, save_dir, model_output_mode=str(model_output_mode)
                )

            # Update LR (monitor ROI-PSNR) and log scheduler explainability info.
            scheduler_metric = float(v_psnr_roi)
            lr_before = float(optimizer.param_groups[0]['lr'])
            scheduler.step(scheduler_metric)
            lr_after = float(optimizer.param_groups[0]['lr'])
            lr_changed = bool(abs(lr_after - lr_before) > 1e-15)
            bad_epochs = int(getattr(scheduler, "num_bad_epochs", -1))
            patience = int(getattr(scheduler, "patience", -1))
            history['scheduler_metric'].append(scheduler_metric)
            history['scheduler_bad_epochs'].append(bad_epochs)
            history['scheduler_patience'].append(patience)
            history['lr_before_step'].append(lr_before)
            history['lr_after_step'].append(lr_after)
            history['lr_changed'].append(int(lr_changed))

            # Log
            logger.info(
                "Epoch %d/%d - Train Loss: %.4f | Train comp[mse/cos/ratio/logratio]=%.4f/%.4f/%.4f/%.4f | "
                "Train comp[rgmean/delta/ccm]=%.4f/%.4f/%.4f | Train valid[r/l/rgm]=%.3f/%.3f/%.3f | "
                "Val Loss: %.4f | Val comp[mse/cos/ratio/logratio]=%.4f/%.4f/%.4f/%.4f | "
                "Val comp[rgmean/delta/ccm]=%.4f/%.4f/%.4f | Val valid[r/l/rgm]=%.3f/%.3f/%.3f | "
                "Val PSNR(full): %.2f dB | Val PSNR(ROI): %.2f dB | "
                "Scheduler metric: %.2f | Scheduler bad_epochs/patience: %d/%d | "
                "Best ROI-PSNR so far: %.2f dB | LR before/after: %.2e -> %.2e | LR changed: %s",
                epoch,
                epochs,
                t_loss,
                float(t_comp["mse"]),
                float(t_comp["cos"]),
                float(t_comp["pseudoratio"]),
                float(t_comp["logratio"]),
                float(t_comp["rgmean"]),
                float(t_comp["delta"]),
                float(t_comp["ccm_reg"]),
                float(t_comp["ratio_valid_fraction"]),
                float(t_comp["logratio_valid_fraction"]),
                float(t_comp["rgmean_valid_fraction"]),
                v_loss,
                float(v_comp["mse"]),
                float(v_comp["cos"]),
                float(v_comp["pseudoratio"]),
                float(v_comp["logratio"]),
                float(v_comp["rgmean"]),
                float(v_comp["delta"]),
                float(v_comp["ccm_reg"]),
                float(v_comp["ratio_valid_fraction"]),
                float(v_comp["logratio_valid_fraction"]),
                float(v_comp["rgmean_valid_fraction"]),
                v_psnr_full,
                v_psnr_roi,
                scheduler_metric,
                bad_epochs,
                patience,
                best_roi_psnr,
                lr_before,
                lr_after,
                "yes" if lr_changed else "no",
            )

            final_epoch = int(epoch)
            stop_epoch = int(epoch)
            if on_epoch_end is not None:
                on_epoch_end(
                    {
                        "epoch": int(epoch),
                        "epochs": int(epochs),
                        "model": model,
                        "optimizer": optimizer,
                        "scheduler": scheduler,
                        "device": str(device),
                        "save_dir": str(save_dir),
                        "history_snapshot": history,
                        "val_psnr_full": float(v_psnr_full),
                        "val_psnr_roi": float(v_psnr_roi),
                        "best_epoch": int(best_epoch),
                        "best_psnr_roi": float(best_roi_psnr),
                        "best_ckpt_path": str((save_dir / "best_model.pth").resolve()) if (save_dir / "best_model.pth").exists() else None,
                    }
                )

            # Early stopping on ROI-PSNR plateau
            if (
                bool(early_stop)
                and int(epoch) >= int(max(1, early_stop_min_epochs))
                and int(no_improve_epochs) >= int(max(1, early_stop_patience))
            ):
                early_stop_triggered = True
                stop_reason = "early_stop"
                stop_epoch = int(epoch)
                final_epoch = int(epoch)
                torch.save(model.state_dict(), final_model_path)
                logger.info(
                    "Early stop triggered at epoch %d (no_improve=%d, patience=%d, min_delta=%.6f).",
                    int(epoch),
                    int(no_improve_epochs),
                    int(early_stop_patience),
                    float(early_stop_min_delta),
                )
                break
    except KeyboardInterrupt:
        stop_reason = "keyboard_interrupt"
        logger.warning("Training interrupted by keyboard interrupt.")
    except Exception as exc:
        stop_reason = "exception"
        pending_error = exc
        logger.exception("Training aborted by exception: %s", exc)
    finally:
        if final_epoch > 0 and not final_model_path.exists():
            torch.save(model.state_dict(), final_model_path)
        if on_train_end is not None:
            on_train_end(
                {
                    "epoch_final": int(final_epoch),
                    "epoch_best": int(best_epoch),
                    "best_ckpt_path": str((save_dir / "best_model.pth").resolve()) if (save_dir / "best_model.pth").exists() else None,
                    "history_snapshot": history,
                    "stop_reason": str(stop_reason),
                    "stop_epoch": int(stop_epoch),
                    "early_stop_triggered": bool(early_stop_triggered),
                    "model": model,
                    "optimizer": optimizer,
                    "scheduler": scheduler,
                    "device": str(device),
                    "save_dir": str(save_dir),
                }
            )

    # 训练结束后绘制曲线
    logger.info("=" * 60)
    logger.info("Training complete! Generating training curves...")
    if len(history.get("train_loss", [])) > 0:
        plot_training_curves(history, save_dir)
    else:
        logger.warning("No history entries. Skip plotting training curves.")

    logger.info(
        "Best ROI-PSNR: %.2f dB (Full-PSNR@best=%.2f dB) at epoch %d",
        best_roi_psnr,
        best_psnr_full_at_best,
        best_epoch,
    )
    logger.info(f"All results saved to: {save_dir}")
    logger.info("=" * 60)

    if pending_error is not None:
        raise pending_error

    return {
        'best_psnr': best_roi_psnr,  # backward-compatible key
        'best_psnr_roi': best_roi_psnr,
        'best_psnr_full_at_best': best_psnr_full_at_best,
        'best_epoch': best_epoch,
        'final_epoch': int(final_epoch),
        'stop_epoch': int(stop_epoch),
        'stop_reason': str(stop_reason),
        'early_stop_triggered': bool(early_stop_triggered),
        'history': history
    }
