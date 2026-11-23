"""Project-wide dataset, audio, and protocol constants."""

from __future__ import annotations

SAMPLE_RATE = 16_000
CLIP_SAMPLES = 16_000

CORE_10_WORDS: tuple[str, ...] = (
    "yes",
    "no",
    "up",
    "down",
    "left",
    "right",
    "on",
    "off",
    "stop",
    "go",
)

CLASSES_12: tuple[str, ...] = (*CORE_10_WORDS, "unknown", "silence")

CLASSES_35: tuple[str, ...] = (
    "backward",
    "bed",
    "bird",
    "cat",
    "dog",
    "down",
    "eight",
    "five",
    "follow",
    "forward",
    "four",
    "go",
    "happy",
    "house",
    "learn",
    "left",
    "marvin",
    "nine",
    "no",
    "off",
    "on",
    "one",
    "right",
    "seven",
    "sheila",
    "six",
    "stop",
    "three",
    "tree",
    "two",
    "up",
    "visual",
    "wow",
    "yes",
    "zero",
)

MINIMAL_PAIRS: tuple[tuple[str, str], ...] = (
    ("tree", "three"),
    ("no", "go"),
    ("on", "off"),
    ("four", "five"),
    ("bed", "bird"),
)

TRAIN_NOISE_FILES: tuple[str, ...] = (
    "white_noise.wav",
    "pink_noise.wav",
    "exercise_bike.wav",
    "dude_miaowing.wav",
)

TEST_INDOMAIN_NOISE_FILES: tuple[str, ...] = (
    "running_tap.wav",
    "doing_the_dishes.wav",
)

DEMAND_PACKS: dict[str, str] = {
    "straffic": "STRAFFIC_16k.zip",
    "pcafeter": "PCAFETER_16k.zip",
}

SNR_LEVELS_DB: tuple[int, ...] = (20, 10, 5, 0, -5)

GSC_V2_URL = "https://storage.googleapis.com/download.tensorflow.org/data/speech_commands_v0.02.tar.gz"
DEMAND_ZENODO_BASE = "https://zenodo.org/records/1227121/files"
