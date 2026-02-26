# Minimal Pipeline
1. `stage1-lite`: YOLO detect -> strict `n_det==12` -> direct crop 12 slices -> write `stage1_metadata.json` contract.
2. `stage1-lite` command: `microfluidics-chip stage1-lite <raw.jpg> -o runs/stage1_lite --config configs/default.yaml`.
3. Batch command: `microfluidics-chip stage1-lite-batch <raw_root> -o runs/stage1_lite --order-policy confidence_desc`.
4. Metadata contract keys: `slice_order=detection_order`, `slice_crop_bboxes_px[12]`, `slice_centers_px[12]`, `blank_index`, `detections`.
5. Skip contract: if `n_det!=12` or BLANK unresolved, `stage1_status=skip` + `skip_reason` (no topology/template repair).
6. `stage2`: `microfluidics-chip stage2 runs/stage1_lite/<sample_id> -o runs/stage2 --config configs/default.yaml`.
7. Stage2 keeps fixed channels: `signal(3) + ref_stack(9) = total 12`.
8. Reference policy stays geometry-driven: `blank + same-arm inner2`, with train/infer consistent `reference_mode=stack`.
9. Build strict training data: `python scripts/build_stage2_npz_from_stage1_lite.py --raw-root <raw_root> --output-npz data/stage2_train.npz`.
10. Alignment audit: `python scripts/debug_alignment_check.py runs/stage1_lite/<sample_id>` and inspect `overlay.png` + report JSON/CSV.
