"""Dataset downloaders for Google Speech Commands v0.02 and DEMAND 16 kHz."""

from __future__ import annotations

import shutil
import tarfile
import urllib.request
import zipfile
from pathlib import Path

import soundfile as sf
from tqdm import tqdm

from speech_kws.data.constants import (
    CLASSES_35,
    DEMAND_PACKS,
    DEMAND_ZENODO_BASE,
    GSC_V2_URL,
    SAMPLE_RATE,
)


def download_file(
    url: str, dest: Path, desc: str = "", force: bool = False
) -> Path:
    """Download a file via streaming HTTP with progress bar."""
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0 and not force:
        return dest

    part_path = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(
        url, headers={"User-Agent": "speech-kws-downloader/0.1"}
    )
    chunk_size = 1024 * 1024
    with urllib.request.urlopen(req, timeout=60) as resp:
        total_header = resp.headers.get("Content-Length")
        total_bytes = int(total_header) if total_header is not None else None
        with (
            part_path.open("wb") as out_fh,
            tqdm(
                total=total_bytes,
                unit="B",
                unit_scale=True,
                unit_divisor=1024,
                desc=desc or dest.name,
            ) as pbar,
        ):
            while True:
                chunk = resp.read(chunk_size)
                if not chunk:
                    break
                out_fh.write(chunk)
                pbar.update(len(chunk))

    part_path.replace(dest)
    return dest


def _verify_gsc_structure(gsc_dir: Path) -> None:
    """Verify split lists, noise folder, and all 35 word folders exist."""
    required_files = ("validation_list.txt", "testing_list.txt")
    for name in required_files:
        if not (gsc_dir / name).is_file():
            raise FileNotFoundError(
                f"Missing required GSC file: {gsc_dir / name}"
            )

    bg_dir = gsc_dir / "_background_noise_"
    if not bg_dir.is_dir():
        raise FileNotFoundError(
            f"Missing GSC background noise directory: {bg_dir}"
        )

    missing_words = [w for w in CLASSES_35 if not (gsc_dir / w).is_dir()]
    if missing_words:
        raise FileNotFoundError(
            f"Missing GSC word directories: {missing_words}"
        )


def download_gsc_v2(
    data_root: str | Path,
    keep_archive: bool = True,
    force: bool = False,
) -> Path:
    """Download and extract GSC v0.02 into data/raw/speech_commands_v0.02/."""
    root = Path(data_root)
    raw_dir = root / "raw"
    archives_dir = raw_dir / "archives"
    gsc_dir = raw_dir / "speech_commands_v0.02"

    if gsc_dir.exists() and not force:
        try:
            _verify_gsc_structure(gsc_dir)
            return gsc_dir
        except FileNotFoundError:
            pass

    archive_path = archives_dir / "speech_commands_v0.02.tar.gz"
    download_file(GSC_V2_URL, archive_path, desc="GSC v0.02", force=force)

    gsc_dir.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive_path, "r:gz") as tar:
        members = tar.getmembers()
        for member in tqdm(members, desc="Extracting GSC v0.02", unit="file"):
            tar.extract(member, path=gsc_dir, filter="data")

    _verify_gsc_structure(gsc_dir)
    if not keep_archive and archive_path.exists():
        archive_path.unlink()
    return gsc_dir


def _extract_demand_pack(zip_path: Path, target_pack_dir: Path) -> Path:
    """Extract a DEMAND zip into target_pack_dir without double-nesting."""
    target_pack_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        wav_members = [
            m
            for m in zf.infolist()
            if not m.is_dir() and m.filename.endswith(".wav")
        ]
        if not wav_members:
            raise ValueError(
                f"No .wav entries found inside DEMAND archive {zip_path}"
            )

        for member in wav_members:
            # Strip leading archive dirs so WAVs land in target_pack_dir.
            fname = Path(member.filename).name
            dest_file = target_pack_dir / fname
            with zf.open(member, "r") as src_fh, dest_file.open("wb") as dst_fh:
                shutil.copyfileobj(src_fh, dst_fh)

    ch01 = target_pack_dir / "ch01.wav"
    if not ch01.is_file():
        raise FileNotFoundError(f"Expected {ch01} after extracting {zip_path}")

    info = sf.info(ch01)
    if info.samplerate != SAMPLE_RATE or info.channels != 1:
        raise ValueError(
            f"Unexpected DEMAND audio format in {ch01}: "
            f"sr={info.samplerate}, channels={info.channels}"
        )
    return target_pack_dir


def download_demand(
    data_root: str | Path,
    packs: tuple[str, ...] = ("straffic", "pcafeter"),
    keep_archive: bool = True,
    force: bool = False,
) -> dict[str, Path]:
    """Download and verify DEMAND 16 kHz packs from Zenodo record 1227121."""
    root = Path(data_root)
    raw_dir = root / "raw"
    archives_dir = raw_dir / "archives"
    demand_dir = raw_dir / "demand"

    results: dict[str, Path] = {}
    for pack_key in packs:
        key = pack_key.lower()
        if key not in DEMAND_PACKS:
            raise ValueError(
                f"Unknown DEMAND pack {pack_key!r}; "
                f"expected one of {list(DEMAND_PACKS)}"
            )
        zip_name = DEMAND_PACKS[key]
        pack_folder_name = zip_name.replace("_16k.zip", "")
        target_pack_dir = demand_dir / pack_folder_name
        ch01_path = target_pack_dir / "ch01.wav"

        if ch01_path.is_file() and not force:
            info = sf.info(ch01_path)
            if info.samplerate == SAMPLE_RATE and info.channels == 1:
                results[key] = target_pack_dir
                continue

        url = f"{DEMAND_ZENODO_BASE}/{zip_name}"
        zip_path = archives_dir / zip_name
        download_file(url, zip_path, desc=zip_name, force=force)
        _extract_demand_pack(zip_path, target_pack_dir)
        if not keep_archive and zip_path.exists():
            zip_path.unlink()
        results[key] = target_pack_dir

    return results
