"""Frame-aligned acoustic feature extractors (Log-Mel, MFCC, LPCC, PLP)."""

from speech_kws.features.classical import extract_lpcc, extract_plp
from speech_kws.features.mel import extract_log_mel
from speech_kws.features.mfcc import extract_mfcc_39

__all__ = [
    "extract_log_mel",
    "extract_lpcc",
    "extract_mfcc_39",
    "extract_plp",
]
