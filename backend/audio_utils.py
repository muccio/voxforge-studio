import json
import subprocess
from pathlib import Path
from typing import Callable, List, Tuple

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from config import resolve_binary
from schemas import EdlCut, WordToken

VIDEO_EXTENSIONS = {".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v"}


def ffmpeg_available() -> bool:
    try:
        res = subprocess.run(
            [resolve_binary("ffmpeg"), "-version"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        return res.returncode == 0
    except Exception:
        return False


def is_video_file(path: Path) -> bool:
    return path.suffix.lower() in VIDEO_EXTENSIONS


def probe_media(path: Path) -> Tuple[float, bool]:
    ffprobe = resolve_binary("ffprobe")
    cmd = [
        ffprobe,
        "-v",
        "quiet",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    info = json.loads(res.stdout)
    duration = float(info.get("format", {}).get("duration", 0.0))
    has_video = any(s.get("codec_type") == "video" for s in info.get("streams", []))
    return duration, has_video


def extract_audio_wav(src: Path, dst_wav: Path, sample_rate: int = 48000, channels: int = 1) -> float:
    ffmpeg = resolve_binary("ffmpeg")
    dst_wav.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg,
        "-y",
        "-i",
        str(src),
        "-vn",
        "-acodec",
        "pcm_s16le",
        "-ar",
        str(sample_rate),
        "-ac",
        str(channels),
        str(dst_wav),
    ]
    subprocess.run(cmd, capture_output=True, text=True, check=True)
    info = sf.info(str(dst_wav))
    return float(info.duration)


def resample_audio_array(audio: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    if src_sr == dst_sr:
        return audio.astype(np.float32)
    from math import gcd

    g = gcd(src_sr, dst_sr)
    up = dst_sr // g
    down = src_sr // g
    if audio.ndim == 1:
        return resample_poly(audio, up, down).astype(np.float32)
    channels = [resample_poly(audio[:, c], up, down) for c in range(audio.shape[1])]
    return np.stack(channels, axis=1).astype(np.float32)


def resample_wav_file(src: Path, dst: Path, target_sr: int) -> Path:
    data, sr = sf.read(str(src), dtype="float32")
    if data.ndim > 1:
        data = np.mean(data, axis=1)
    if sr != target_sr:
        data = resample_audio_array(data, sr, target_sr)
    dst.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(dst), data, target_sr, subtype="PCM_16")
    return dst


def process_in_chunks(
    audio: np.ndarray,
    sr: int,
    fn: Callable[[np.ndarray, int], np.ndarray],
    chunk_sec: float = 12.0,
    overlap_sec: float = 0.25,
) -> np.ndarray:
    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)
    audio = audio.astype(np.float32)
    total = len(audio)
    chunk_len = int(chunk_sec * sr)
    overlap_len = int(overlap_sec * sr)

    if total <= chunk_len:
        return fn(audio, sr).astype(np.float32)

    step = max(1, chunk_len - overlap_len)
    out = np.zeros(total, dtype=np.float32)
    weight = np.zeros(total, dtype=np.float32)

    fade_in = np.linspace(0.0, 1.0, overlap_len, dtype=np.float32)
    fade_out = np.linspace(1.0, 0.0, overlap_len, dtype=np.float32)

    start = 0
    idx = 0
    while start < total:
        end = min(total, start + chunk_len)
        seg = audio[start:end]
        proc = fn(seg, sr).astype(np.float32)
        if len(proc) != len(seg):
            proc = np.interp(
                np.linspace(0, len(proc) - 1, len(seg)),
                np.arange(len(proc)),
                proc,
            ).astype(np.float32)

        w = np.ones(len(seg), dtype=np.float32)
        if idx > 0 and len(seg) > overlap_len:
            w[:overlap_len] = fade_in
        if end < total and len(seg) > overlap_len:
            w[-overlap_len:] = fade_out

        out[start:end] += proc * w
        weight[start:end] += w
        if end == total:
            break
        start += step
        idx += 1

    weight = np.maximum(weight, 1e-6)
    return (out / weight).astype(np.float32)


def apply_edl_cuts(audio_path: Path, edl_cuts: List[EdlCut], out_path: Path, fade_ms: float = 10.0) -> Path:
    data, sr = sf.read(str(audio_path), dtype="float32")
    if not edl_cuts:
        sf.write(str(out_path), data, sr, subtype="PCM_24")
        return out_path

    total_samples = len(data)
    cuts = sorted([(max(0.0, c.start), max(0.0, c.end)) for c in edl_cuts if c.end > c.start])
    keep_segments: List[np.ndarray] = []
    cursor = 0
    fade_samples = int((fade_ms / 1000.0) * sr)

    for c_start, c_end in cuts:
        s_idx = min(total_samples, int(c_start * sr))
        e_idx = min(total_samples, int(c_end * sr))
        if s_idx > cursor:
            seg = data[cursor:s_idx].copy()
            if len(seg) > 2 * fade_samples > 0:
                ramp = np.linspace(0.0, 1.0, fade_samples, dtype=np.float32)
                if seg.ndim == 1:
                    seg[:fade_samples] *= ramp
                    seg[-fade_samples:] *= ramp[::-1]
                else:
                    seg[:fade_samples] *= ramp[:, None]
                    seg[-fade_samples:] *= ramp[::-1, None]
            keep_segments.append(seg)
        cursor = max(cursor, e_idx)

    if cursor < total_samples:
        keep_segments.append(data[cursor:])

    merged = np.concatenate(keep_segments, axis=0) if keep_segments else np.zeros((sr,), dtype=np.float32)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_path), merged, sr, subtype="PCM_24")
    return out_path


def export_wav_24bit(src_wav: Path, dst_wav: Path, normalize_lufs: bool = True) -> Path:
    ffmpeg = resolve_binary("ffmpeg")
    dst_wav.parent.mkdir(parents=True, exist_ok=True)
    af = ["-af", "loudnorm=I=-16:TP=-1.5:LRA=11"] if normalize_lufs else []
    cmd = [
        ffmpeg,
        "-y",
        "-i",
        str(src_wav),
        *af,
        "-ar",
        "48000",
        "-acodec",
        "pcm_s24le",
        str(dst_wav),
    ]
    subprocess.run(cmd, capture_output=True, text=True, check=True)
    return dst_wav


def remux_video_with_audio(src_video: Path, master_wav: Path, dst_video: Path) -> Path:
    ffmpeg = resolve_binary("ffmpeg")
    dst_video.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg,
        "-y",
        "-i",
        str(src_video),
        "-i",
        str(master_wav),
        "-c:v",
        "copy",
        "-map",
        "0:v:0",
        "-map",
        "1:a:0",
        "-c:a",
        "aac",
        "-b:a",
        "256k",
        "-shortest",
        str(dst_video),
    ]
    subprocess.run(cmd, capture_output=True, text=True, check=True)
    return dst_video


def _fmt_ts(sec: float, vtt: bool = False) -> str:
    ms = int(round(max(0.0, sec) * 1000))
    h, rem = divmod(ms, 3600000)
    m, rem = divmod(rem, 60000)
    s, ms_part = divmod(rem, 1000)
    sep = "." if vtt else ","
    return f"{h:02d}:{m:02d}:{s:02d}{sep}{ms_part:03d}"


def _remap_words_for_edl(words: List[WordToken], edl_cuts: List[EdlCut]) -> List[WordToken]:
    cuts = sorted([(c.start, c.end) for c in edl_cuts if c.end > c.start])
    kept: List[WordToken] = []
    for w in words:
        mid = 0.5 * (w.start + w.end)
        if any(cs <= mid <= ce for cs, ce in cuts):
            continue
        shift = sum((ce - cs) for cs, ce in cuts if ce <= w.start)
        kept.append(
            WordToken(
                id=w.id,
                word=w.word,
                start=max(0.0, w.start - shift),
                end=max(0.0, w.end - shift),
                speaker=w.speaker,
                confidence=w.confidence,
            )
        )
    return kept


def write_subtitles(words: List[WordToken], edl_cuts: List[EdlCut], fmt: str, dst: Path) -> Path:
    filtered = _remap_words_for_edl(words, edl_cuts)
    dst.parent.mkdir(parents=True, exist_ok=True)
    if fmt == "txt":
        lines: List[str] = []
        cur_spk = None
        buf: List[str] = []
        for w in filtered:
            if w.speaker != cur_spk and buf:
                lines.append(f"[{cur_spk}] {' '.join(buf)}")
                buf = []
            cur_spk = w.speaker
            buf.append(w.word)
        if buf:
            lines.append(f"[{cur_spk}] {' '.join(buf)}")
        dst.write_text("\n".join(lines), encoding="utf-8")
        return dst

    # Group into ~8-word subtitle cues
    cues = [filtered[i : i + 8] for i in range(0, len(filtered), 8) if filtered[i : i + 8]]
    out_lines: List[str] = ["WEBVTT", ""] if fmt == "vtt" else []
    for idx, cue in enumerate(cues, start=1):
        start_ts = _fmt_ts(cue[0].start, vtt=(fmt == "vtt"))
        end_ts = _fmt_ts(cue[-1].end, vtt=(fmt == "vtt"))
        text = " ".join(w.word for w in cue)
        if fmt == "srt":
            out_lines.append(str(idx))
        out_lines.append(f"{start_ts} --> {end_ts}")
        out_lines.append(text)
        out_lines.append("")
    dst.write_text("\n".join(out_lines), encoding="utf-8")
    return dst
