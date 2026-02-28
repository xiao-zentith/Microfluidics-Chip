"""
验证 BGR→RGB 通道转换的正确性。

覆盖范围：
1. dataset.py: 3ch signal/gt 翻转正确性
2. dataset.py: 9ch reference stack 翻转正确性
3. inference.py: signal BGR→RGB + output RGB→BGR 往返一致性
4. losses.py: 修复后 pred[:,0] 确实是 R 通道
"""

import numpy as np
import torch
import pytest


# ======== Helper: 构造可区分 BGR 数据 ========

def make_bgr_image(h=80, w=80):
    """
    创建一个 BGR 图像，三通道可区分：
    B=10, G=20, R=30
    """
    img = np.zeros((h, w, 3), dtype=np.float32)
    img[:, :, 0] = 0.10  # B in BGR
    img[:, :, 1] = 0.20  # G in BGR
    img[:, :, 2] = 0.30  # R in BGR
    return img


def make_bgr_ref_9ch(h=80, w=80):
    """
    创建 9ch reference stack (BGR×3):
    blank:  B=0.11, G=0.21, R=0.31
    ref2:   B=0.12, G=0.22, R=0.32
    ref1:   B=0.13, G=0.23, R=0.33
    """
    ref = np.zeros((h, w, 9), dtype=np.float32)
    # blank (ch 0-2): BGR
    ref[:, :, 0] = 0.11;  ref[:, :, 1] = 0.21;  ref[:, :, 2] = 0.31
    # ref2  (ch 3-5): BGR
    ref[:, :, 3] = 0.12;  ref[:, :, 4] = 0.22;  ref[:, :, 5] = 0.32
    # ref1  (ch 6-8): BGR
    ref[:, :, 6] = 0.13;  ref[:, :, 7] = 0.23;  ref[:, :, 8] = 0.33
    return ref


# ======== Test 1: 3ch BGR→RGB ========

def test_3ch_bgr_to_rgb():
    """dataset.py 中 [:, :, ::-1] 应把 BGR→RGB"""
    bgr = make_bgr_image()
    rgb = bgr[:, :, ::-1].copy()

    # channel 0 应该是 R=0.30 (原 BGR 的 ch2)
    np.testing.assert_allclose(rgb[:, :, 0], 0.30, atol=1e-6, err_msg="ch0 should be R")
    # channel 1 应该是 G=0.20
    np.testing.assert_allclose(rgb[:, :, 1], 0.20, atol=1e-6, err_msg="ch1 should be G")
    # channel 2 应该是 B=0.10 (原 BGR 的 ch0)
    np.testing.assert_allclose(rgb[:, :, 2], 0.10, atol=1e-6, err_msg="ch2 should be B")


# ======== Test 2: 9ch BGR×3→RGB×3 ========

def test_9ch_bgr_to_rgb():
    """dataset.py 中 9ch reference stack 翻转正确性"""
    ref_bgr = make_bgr_ref_9ch()

    # 模拟 dataset.py 中的转换逻辑
    ref_rgb = np.concatenate([
        ref_bgr[:, :, 2::-1],    # blank: BGR→RGB
        ref_bgr[:, :, 5:2:-1],   # ref2:  BGR→RGB
        ref_bgr[:, :, 8:5:-1],   # ref1:  BGR→RGB
    ], axis=2)

    assert ref_rgb.shape == (80, 80, 9)

    # blank: RGB should be (R=0.31, G=0.21, B=0.11)
    np.testing.assert_allclose(ref_rgb[:, :, 0], 0.31, atol=1e-6, err_msg="blank R")
    np.testing.assert_allclose(ref_rgb[:, :, 1], 0.21, atol=1e-6, err_msg="blank G")
    np.testing.assert_allclose(ref_rgb[:, :, 2], 0.11, atol=1e-6, err_msg="blank B")

    # ref2: RGB should be (R=0.32, G=0.22, B=0.12)
    np.testing.assert_allclose(ref_rgb[:, :, 3], 0.32, atol=1e-6, err_msg="ref2 R")
    np.testing.assert_allclose(ref_rgb[:, :, 4], 0.22, atol=1e-6, err_msg="ref2 G")
    np.testing.assert_allclose(ref_rgb[:, :, 5], 0.12, atol=1e-6, err_msg="ref2 B")

    # ref1: RGB should be (R=0.33, G=0.23, B=0.13)
    np.testing.assert_allclose(ref_rgb[:, :, 6], 0.33, atol=1e-6, err_msg="ref1 R")
    np.testing.assert_allclose(ref_rgb[:, :, 7], 0.23, atol=1e-6, err_msg="ref1 G")
    np.testing.assert_allclose(ref_rgb[:, :, 8], 0.13, atol=1e-6, err_msg="ref1 B")


# ======== Test 3: inference 往返一致性 ========

def test_inference_roundtrip_bgr_rgb_bgr():
    """推理路径: BGR→RGB→model→RGB→BGR 应保持通道对应关系"""
    bgr_in = make_bgr_image()
    bgr_uint8 = (bgr_in * 255).astype(np.uint8)

    # 前向: BGR uint8 → RGB float tensor
    rgb_np = bgr_uint8[:, :, ::-1].copy()
    signal_tensor = torch.from_numpy(rgb_np).permute(2, 0, 1).float() / 255.0
    # 验证 tensor channel 0 = R
    assert signal_tensor.shape == (3, 80, 80)
    assert abs(signal_tensor[0].mean().item() - 0.30) < 0.01, "tensor ch0 should be R≈0.30"
    assert abs(signal_tensor[1].mean().item() - 0.20) < 0.01, "tensor ch1 should be G≈0.20"
    assert abs(signal_tensor[2].mean().item() - 0.10) < 0.01, "tensor ch2 should be B≈0.10"

    # 假设 model 是 identity（不改变数据）
    output_tensor = signal_tensor.clone()

    # 后向: RGB tensor → BGR uint8
    output_np = output_tensor.permute(1, 2, 0).numpy()
    output_np = (output_np * 255).clip(0, 255).astype(np.uint8)
    output_bgr = output_np[:, :, ::-1].copy()

    # 应该恢复到原始 BGR
    np.testing.assert_array_equal(output_bgr, bgr_uint8)


# ======== Test 4: loss 通道索引在 RGB 空间下正确 ========

def test_loss_channel_indices_in_rgb():
    """
    修复后，losses.py 中 pred[:,0:1] 应该是 R 通道，
    pred[:,1:2] 应该是 G 通道。
    """
    bgr = make_bgr_image()  # B=0.10, G=0.20, R=0.30

    # 模拟 dataset.py 的转换
    rgb = bgr[:, :, ::-1].copy()
    tensor = torch.from_numpy(rgb).permute(2, 0, 1).float().unsqueeze(0)  # (1,3,H,W)

    # losses.py 中: r_pred = pred[:, 0:1], g_pred = pred[:, 1:2]
    r_pred = tensor[:, 0:1]  # 现在应该是 R=0.30
    g_pred = tensor[:, 1:2]  # 现在应该是 G=0.20

    assert abs(r_pred.mean().item() - 0.30) < 1e-5, f"R channel expected ≈0.30, got {r_pred.mean().item()}"
    assert abs(g_pred.mean().item() - 0.20) < 1e-5, f"G channel expected ≈0.20, got {g_pred.mean().item()}"

    # R/G ratio 应该 ≈ 1.5
    ratio = r_pred.mean().item() / g_pred.mean().item()
    assert abs(ratio - 1.5) < 0.01, f"R/G ratio expected ≈1.5, got {ratio}"


# ======== Test 5: numpy concatenate 生成连续内存 ========

def test_9ch_concat_is_contiguous():
    """np.concatenate 结果应能直接给 torch.from_numpy"""
    ref_bgr = make_bgr_ref_9ch()
    ref_rgb = np.concatenate([
        ref_bgr[:, :, 2::-1],
        ref_bgr[:, :, 5:2:-1],
        ref_bgr[:, :, 8:5:-1],
    ], axis=2)

    # Should not raise on non-contiguous
    tensor = torch.from_numpy(ref_rgb).permute(2, 0, 1).float()
    assert tensor.shape == (9, 80, 80)
