# legacy_stage1_archive

This folder stores deprecated Stage1 complex post-processing code (template/topology/warp/pitch/fill/cross legacy paths).
Mainline CLI does not call this code anymore.

Archived code snapshot includes:
- `stage1_complex_pipeline.py`
- `stage1_detection/` copies of topology/warp/adaptive related modules

Compatibility import:
- `microfluidics_chip.pipelines.stage1` is now a deprecated wrapper that re-exports from this archive.
