#!/usr/bin/env python3
"""FluCast: Root runner for Phase 1 Data Pipeline."""

import sys
from src.pipeline import run_phase_1_pipeline

if __name__ == "__main__":
    force = "--force" in sys.argv
    run_phase_1_pipeline(force_download=force)
