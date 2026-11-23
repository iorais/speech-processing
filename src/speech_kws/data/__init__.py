"""Dataset download, speaker-disjoint manifests, RAM cache, and noise mixing."""

from speech_kws.data.constants import (
    CLASSES_12,
    CLASSES_35,
    CLIP_SAMPLES,
    CORE_10_WORDS,
    DEMAND_PACKS,
    MINIMAL_PAIRS,
    SAMPLE_RATE,
    SNR_LEVELS_DB,
    TEST_INDOMAIN_NOISE_FILES,
    TRAIN_NOISE_FILES,
)
from speech_kws.data.datasets import Balanced12ClassSampler, GSCWaveformDataset
from speech_kws.data.download import download_demand, download_gsc_v2
from speech_kws.data.manifests import (
    LABEL_TO_IDX_12,
    LABEL_TO_IDX_35,
    assert_speaker_disjoint,
    build_eval_noise_schedule,
    build_gsc_manifest,
    build_noise_manifest,
    build_speaker_probe_split,
    build_test_silence_slices,
    parse_gsc_filename,
    save_all_manifests,
)
from speech_kws.data.noise import (
    extract_noise_slice,
    load_noise_bank,
    mix_at_snr,
    random_time_shift,
)
from speech_kws.data.ram_cache import (
    build_or_load_split_cache,
    load_wav_int16_fixed,
)

__all__ = [
    "Balanced12ClassSampler",
    "CLASSES_12",
    "CLASSES_35",
    "CLIP_SAMPLES",
    "CORE_10_WORDS",
    "DEMAND_PACKS",
    "GSCWaveformDataset",
    "LABEL_TO_IDX_12",
    "LABEL_TO_IDX_35",
    "MINIMAL_PAIRS",
    "SAMPLE_RATE",
    "SNR_LEVELS_DB",
    "TEST_INDOMAIN_NOISE_FILES",
    "TRAIN_NOISE_FILES",
    "assert_speaker_disjoint",
    "build_eval_noise_schedule",
    "build_gsc_manifest",
    "build_noise_manifest",
    "build_or_load_split_cache",
    "build_speaker_probe_split",
    "build_test_silence_slices",
    "download_demand",
    "download_gsc_v2",
    "extract_noise_slice",
    "load_noise_bank",
    "load_wav_int16_fixed",
    "mix_at_snr",
    "parse_gsc_filename",
    "random_time_shift",
    "save_all_manifests",
]
