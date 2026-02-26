import numpy as np

from microfluidics_chip.stage2_correction.reference_selection import (
    apply_reference_sanity_check,
    build_ref_stack_9ch,
    geometry_gate_no_template,
    select_reference_indices_geometry,
)


def _make_cross_centers() -> np.ndarray:
    center = np.array([100.0, 100.0], dtype=np.float32)
    dirs = [
        np.array([0.0, -1.0], dtype=np.float32),
        np.array([1.0, 0.0], dtype=np.float32),
        np.array([0.0, 1.0], dtype=np.float32),
        np.array([-1.0, 0.0], dtype=np.float32),
    ]
    points = []
    for d in dirs:
        for r in (1.0, 2.0, 3.0):
            points.append(center + d * (20.0 * r))
    return np.asarray(points, dtype=np.float32)


def test_select_reference_indices_geometry_on_shuffled_detection_order():
    pts = _make_cross_centers()

    # right arm radial1/2/3 indices in canonical order: 3,4,5
    # make detection-order permutation
    perm = [8, 5, 2, 11, 0, 4, 7, 1, 6, 10, 9, 3]
    pts_perm = pts[perm]

    blank_canonical = 5  # right arm outermost
    blank_idx = perm.index(blank_canonical)

    sel = select_reference_indices_geometry(
        centers=pts_perm,
        blank_index=blank_idx,
        pitch_px=None,
        perp_thr_ratio=0.35,
    )

    refs = sel["reference_indices"]
    assert refs[0] == blank_idx

    near_blank_expected = perm.index(4)   # right arm middle
    near_center_expected = perm.index(3)  # right arm inner
    assert refs[1] == near_blank_expected
    assert refs[2] == near_center_expected
    assert sel["reason"] == "ok"


def test_sanity_check_fallback_blank_only_when_reference_not_brighter():
    # slices: blank/ref2/ref1 all dark -> sanity should downgrade to weak (no fallback)
    slices = np.zeros((12, 80, 80, 3), dtype=np.uint8)
    slices[0] = 10
    slices[1] = 10
    slices[2] = 10

    sel = {
        "blank_index": 0,
        "reference_indices": [0, 1, 2],
        "reason": "ok",
        "candidate_count": 2,
        "pitch_px": 20.0,
        "perp_thr_px": 7.0,
    }

    out = apply_reference_sanity_check(
        chamber_slices=slices,
        selection=sel,
        ring_inner_ratio=0.25,
        ring_outer_ratio=0.48,
        intensity_margin=0.01,
        weak_delta_tol=0.05,
        fallback_on_fail=False,
    )

    assert out["reference_confident"] is False
    assert out["reference_confidence_level"] == "weak"
    assert out["reference_indices"] == [0, 1, 2]
    assert "sanity_weak" in out["reason"]


def test_select_reference_indices_geometry_robust_to_outlier_center():
    pts = _make_cross_centers()
    perm = [8, 5, 2, 11, 0, 4, 7, 1, 6, 10, 9, 3]
    pts_perm = pts[perm].copy()

    # Inject one far outlier not on blank arm; robust center should still select correct arm.
    pts_perm[0] = np.array([900.0, -700.0], dtype=np.float32)
    blank_idx = perm.index(5)

    sel = select_reference_indices_geometry(
        centers=pts_perm,
        blank_index=blank_idx,
        pitch_px=None,
        perp_thr_ratio=0.35,
        center_mode="median",
    )
    assert sel["reason"] == "ok"
    assert sel["reference_indices"][0] == blank_idx
    assert sel["reference_indices"][1] == perm.index(4)
    assert sel["reference_indices"][2] == perm.index(3)


def test_geometry_gate_no_template_blocks_outlier():
    pts = _make_cross_centers()
    pts[0] = np.array([800.0, 800.0], dtype=np.float32)
    gate = geometry_gate_no_template(
        centers=pts,
        outlier_k_mad=4.0,
        max_radius_ratio=2.0,
    )
    assert gate["gate_pass"] is False
    assert "outlier_centers" in gate["gate_reason"]


def test_build_ref_stack_9ch_shape():
    slices = np.random.randint(0, 255, (12, 80, 80, 3), dtype=np.uint8)
    ref = build_ref_stack_9ch(slices, [2, 1, 0])
    assert ref.shape == (80, 80, 9)
    assert ref.dtype == np.float32
    assert 0.0 <= float(ref.min()) <= float(ref.max()) <= 1.0
