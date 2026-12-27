"""Shared CSMAR/CNRDS Data & Semantic Decoupling Pipeline for Track E (`E1`) and Track C (`C1-1`)."""

from __future__ import annotations

import importlib

_step01 = importlib.import_module("src.data_pipeline.01_extract_first_reported_financials")
_step02 = importlib.import_module("src.data_pipeline.02_align_audit_governance_cpa")
_step03 = importlib.import_module("src.data_pipeline.03_build_point_in_time_labels")
_step04 = importlib.import_module("src.data_pipeline.04_segment_mda_kam_crid")

run_step01_financials = _step01.run_step01_financials
run_step02_audit_governance = _step02.run_step02_audit_governance
compute_supply_side_ivs_and_spillover = _step02.compute_supply_side_ivs_and_spillover
run_step03_labels = _step03.run_step03_labels
apply_point_in_time_mask = _step03.apply_point_in_time_mask
unpack_affected_fiscal_years = _step03.unpack_affected_fiscal_years
run_step04_text_segmentation = _step04.run_step04_text_segmentation
segment_mda_text = _step04.segment_mda_text
classify_kam_topic_12 = _step04.classify_kam_topic_12
classify_crid_inquiry_6 = _step04.classify_crid_inquiry_6

__all__ = [
    "run_step01_financials",
    "run_step02_audit_governance",
    "compute_supply_side_ivs_and_spillover",
    "run_step03_labels",
    "apply_point_in_time_mask",
    "unpack_affected_fiscal_years",
    "run_step04_text_segmentation",
    "segment_mda_text",
    "classify_kam_topic_12",
    "classify_crid_inquiry_6",
]
