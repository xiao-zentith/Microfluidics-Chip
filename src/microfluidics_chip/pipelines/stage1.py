"""Deprecated Stage1 compatibility wrapper.

Complex Stage1 topology/template/warp pipeline has been moved to:
`microfluidics_chip.legacy_stage1_archive.stage1_complex_pipeline`.
Mainline CLI no longer exposes those commands.
"""

from __future__ import annotations

import warnings

warnings.warn(
    "microfluidics_chip.pipelines.stage1 is deprecated and moved to "
    "microfluidics_chip.legacy_stage1_archive.stage1_complex_pipeline. "
    "Use stage1-lite mainline commands instead.",
    DeprecationWarning,
    stacklevel=2,
)

from ..legacy_stage1_archive.stage1_complex_pipeline import *  # noqa: F401,F403
