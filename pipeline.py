# -*- coding: utf-8 -*-
"""
pipeline.py
核心音频与歌词对齐流水线：
1. 纯人声分离 (audio-separator UVR-MDX-NET / demucs 双引擎自动兜底 + ./cache 缓存)
2. BPM 测速（含 65-145 BPM 倍速折半修正）与主调估算 (librosa)
3. 歌词逐字时间轴强制对齐 (stable-ts + Whisper，支持 CUDA / CPU 自动切换 + 句尾静音防漂移校准)
4. 主旋律提取 (basic-pitch)、前奏/间奏/尾奏伴奏残留剔除、防错位一字多音绑定、标准简谱 .pdf 与 .musicxml 同步导出
"""

from __future__ import annotations

import difflib
import hashlib
import inspect
import json
import os
import re
import shutil
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

# 强制 Windows / Linux 下子进程及文件编码优先使用 UTF-8
os.environ.setdefault("PYTHONUTF8", "1")
os.environ.setdefault("PYTHONIOENCODING", "utf-8")


# ==============================================================================
# 数据结构定义
# ==============================================================================

@dataclass
class LyricUnit:
    """解析后的单个歌词发音单元（单汉字或单个英文词）及手动补充的 '-' 延音占位数量"""
    text: str
    extra_holds: int = 0
    is_line_start: bool = False


@dataclass
class AlignedChar:
    """带精确起止时间戳（秒）的歌词单元"""
    char: str
    start_sec: float
    end_sec: float
    extra_holds: int = 0
    is_line_start: bool = False


@dataclass
class MelodyNote:
    """单音主旋律音符事件"""
    pitch_midi: int
    start_sec: float
    end_sec: float
    amplitude: float = 0.8

    @property
    def duration(self) -> float:
        return max(0.0, self.end_sec - self.start_sec)


@dataclass
class BoundNote:
    """完成歌词与连音线绑定后的音符"""
    pitch_midi: int
    start_sec: float
    end_sec: float
    lyric: Optional[str] = None
    tie_to_next: bool = False
    slur_group_id: Optional[int] = None
    is_phrase_start: bool = False


@dataclass
class SongProcessResult:
    """单首歌曲完整处理结果（供前端工作台展示与二次微调重生成）"""
    song_name: str
    mp3_path: Path
    vocals_path: Path
    pdf_path: Optional[Path]
    musicxml_path: Optional[Path]
    cache_song_dir: Path
    bpm: int
    key_label: str
    note_count: int
    lyric_char_count: int
    lyrics_text: str
    whisper_model: str
    min_note_duration: float
    aligned_chars: List[AlignedChar]
    raw_notes: List[MelodyNote]
    singer: str = ""
    lyricist: str = ""
    composer: str = ""
    output_dir: Path = Path("./output")
    enable_jianpu: bool = True
    enable_guitar: bool = False
    enable_piano: bool = False
    guitar_play_key: str = "auto"
    guitar_style: str = "auto"
    piano_notation_mode: str = "grand_staff_jianpu"
    piano_lh_style: str = "auto"
    split_ensemble: bool = False
    guitar_pdf_path: Optional[Path] = None
    guitar_xml_path: Optional[Path] = None
    piano_pdf_path: Optional[Path] = None
    piano_xml_path: Optional[Path] = None
    chords_by_bar: List = field(default_factory=list)
    exact_bpm: float = 0.0
    downbeat_offset_sec: float = 0.0
    guitar_ensemble_pdf_path: Optional[Path] = None
    guitar_ensemble_xml_path: Optional[Path] = None
    piano_ensemble_pdf_path: Optional[Path] = None
    piano_ensemble_xml_path: Optional[Path] = None
    bass_pdf_path: Optional[Path] = None
    bass_xml_path: Optional[Path] = None
    drum_pdf_path: Optional[Path] = None
    drum_xml_path: Optional[Path] = None
    lead_pdf_path: Optional[Path] = None
    lead_xml_path: Optional[Path] = None
    has_bass: bool = False
    has_drums: bool = False
    has_lead: bool = False


# ==============================================================================
# 调性字典与工具函数
# ==============================================================================

_KS_MAJOR_PROFILE = np.array(
    [6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88],
    dtype=np.float64,
)
_KS_MINOR_PROFILE = np.array(
    [6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17],
    dtype=np.float64,
)

_PITCH_KEY_TABLE: List[Tuple[str, str]] = [
    ("1=C (C大调)", "C"),
    ("1=Db (bD大调)", "D-"),
    ("1=D (D大调)", "D"),
    ("1=Eb (bE大调)", "E-"),
    ("1=E (E大调)", "E"),
    ("1=F (F大调)", "F"),
    ("1=F# (#F大调)", "F#"),
    ("1=G (G大调)", "G"),
    ("1=Ab (bA大调)", "A-"),
    ("1=A (A大调)", "A"),
    ("1=Bb (bB大调)", "B-"),
    ("1=B (B大调)", "B"),
]

_MINOR_KEY_TABLE: List[Tuple[str, str]] = [
    ("1=Eb (C小调)", "c"),
    ("1=E (#C小调)", "c#"),
    ("1=F (D小调)", "d"),
    ("1=F# (#D小调)", "d#"),
    ("1=G (E小调)", "e"),
    ("1=Ab (F小调)", "f"),
    ("1=A (#F小调)", "f#"),
    ("1=Bb (G小调)", "g"),
    ("1=B (#G小调)", "g#"),
    ("1=C (A小调)", "a"),
    ("1=Db (bB小调)", "b-"),
    ("1=D (B小调)", "b"),
]

KEY_OPTIONS: List[str] = [item[0] for item in _PITCH_KEY_TABLE] + [
    item[0] for item in _MINOR_KEY_TABLE
]

_KEY_LABEL_TO_M21: Dict[str, Tuple[str, str]] = {}
for _label, _m21_tonic in _PITCH_KEY_TABLE:
    _KEY_LABEL_TO_M21[_label] = (_m21_tonic, "major")
for _label, _m21_tonic in _MINOR_KEY_TABLE:
    _KEY_LABEL_TO_M21[_label] = (_m21_tonic, "minor")

_WHISPER_MODEL_CACHE: Dict[Tuple[str, str], object] = {}


def get_compute_device() -> Tuple[str, str]:
    """自动检测 NVIDIA CUDA，有显卡时优先使用 GPU，无显卡时自动降级到 CPU"""
    try:
        import torch

        if torch.cuda.is_available():
            gpu_name = torch.cuda.get_device_name(0)
            return "cuda", f"GPU 加速已启用 ({gpu_name})"
    except Exception:
        pass
    return "cpu", "CPU 模式 (未检测到可用 NVIDIA CUDA，已自动降级)"


def sanitize_windows_name(name: str) -> str:
    """清理非法路径字符，完整保留中文、英文、数字及常用符号"""
    cleaned = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", name).strip().rstrip(".")
    return cleaned or "untitled_song"


def decode_text_bytes(raw_bytes: bytes) -> str:
    """优先 UTF-8 (含 BOM) 解码歌词文本，兼容 Windows 记事本 GB18030/GBK 编码"""
    for enc in ("utf-8-sig", "utf-8", "gb18030"):
        try:
            return raw_bytes.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw_bytes.decode("utf-8", errors="replace")


def cleanup_expired_sessions(
    cache_dir: Path,
    output_dir: Path,
    max_age_hours: float = 12.0,
) -> None:
    """
    公网多用户部署磁盘自动清理：
    自动删除超过 max_age_hours 未活动的会话临时目录（保留 _models 权重目录不重复下载）。
    """
    cutoff = time.time() - max_age_hours * 3600.0
    for root in (Path(cache_dir) / "sessions", Path(output_dir) / "sessions"):
        if not root.exists():
            continue
        for sub in root.iterdir():
            if not sub.is_dir():
                continue
            try:
                if sub.stat().st_mtime < cutoff:
                    shutil.rmtree(sub, ignore_errors=True)
            except Exception:
                continue


def _ascii_temp_dir(cache_dir: Path, song_name: str) -> Path:
    """生成纯 ASCII 临时目录，规避底层 C++ 推理库在 Windows 中文路径下的编码问题"""
    salt = f"{song_name}_{os.getpid()}_{time.time_ns()}"
    digest = hashlib.md5(salt.encode("utf-8")).hexdigest()[:12]
    tmp_dir = cache_dir / "_tmp_ascii" / digest
    tmp_dir.mkdir(parents=True, exist_ok=True)
    return tmp_dir


# ==============================================================================
# 歌词元数据自动识别与杂质清洗（兼容 Suno / 网易云 / QQ音乐 / LRC 歌词文本）
# ==============================================================================

_SINGER_META_RE = re.compile(r"^\s*(?:演唱|歌手|原唱|Artist)\s*[:：]\s*(.+)$", re.IGNORECASE)
_LYRICIST_META_RE = re.compile(r"^\s*(?:作词|词作者|填词|词|Lyricist)\s*[:：]\s*(.+)$", re.IGNORECASE)
_COMPOSER_META_RE = re.compile(r"^\s*(?:作曲|曲作者|谱曲|曲|Composer)\s*[:：]\s*(.+)$", re.IGNORECASE)
_LRC_AR_RE = re.compile(r"^\s*\[ar\s*[:：]\s*([^\]]+)\]\s*$", re.IGNORECASE)

_CREDIT_LINE_RE = re.compile(
    r"^\s*(作词|词作者|填词|作曲|曲作者|谱曲|编曲|演唱|歌手|原唱|混音|母带|制作人|监制|统筹|出品|OP|SP|词|曲)\s*[:：]",
    re.IGNORECASE,
)
# 同时剔除英文方括号 [...]、中文黑方头括号 【...】
_BRACKET_TAG_RE = re.compile(r"\[[^\]]*\]|【[^】]*】")
# 独立段落标记行与版权声明行过滤
_SECTION_OR_BOILERPLATE_RE = re.compile(
    r"^(?:"
    r"前奏|间奏|过门|尾奏|主歌[一二三四1234]?|副歌[一二三四1234]?|桥段|结尾|"
    r"Intro|Outro|Verse\s*\d*|Chorus\s*\d*|Bridge\s*\d*|Pre-Chorus|Hook|Interlude|"
    r".*未经著作权人许可.*|.*不得翻唱.*|.*纯音乐[，,\s]*请欣赏.*|.*歌词贡献者.*"
    r")$",
    re.IGNORECASE,
)
_HOLD_CHARS = {"-", "—", "－", "~", "～"}


def extract_credits_from_lyrics(lyrics_text: str) -> Dict[str, str]:
    """
    从上传的 .txt 歌词头部自动提取可选的 歌手 / 词作者 / 曲作者（若不存在则返回空字符串）。
    """
    singer = ""
    lyricist = ""
    composer = ""

    for idx, raw_line in enumerate((lyrics_text or "").splitlines()):
        if idx > 15:
            break
        s = raw_line.strip()
        if not s:
            continue
        m_ar = _LRC_AR_RE.match(s)
        if m_ar and not singer:
            singer = m_ar.group(1).strip()
            continue

        clean_s = _BRACKET_TAG_RE.sub("", s).strip()
        if not clean_s:
            continue

        m1 = _SINGER_META_RE.match(clean_s)
        if m1 and not singer:
            singer = m1.group(1).strip()
            continue
        m2 = _LYRICIST_META_RE.match(clean_s)
        if m2 and not lyricist:
            lyricist = m2.group(1).strip()
            continue
        m3 = _COMPOSER_META_RE.match(clean_s)
        if m3 and not composer:
            composer = m3.group(1).strip()
            continue

    return {"singer": singer, "lyricist": lyricist, "composer": composer}


def _clean_lyric_line(raw_line: str, line_idx: int) -> str:
    """清洗单行歌词：剔除 [...] / 【...】 标签、段落提示词、版权声明与词曲署名行"""
    line = _BRACKET_TAG_RE.sub("", raw_line or "").strip()
    if not line:
        return ""
    if line_idx < 15 and _CREDIT_LINE_RE.match(line):
        return ""
    # 剔除圆括号包裹的纯段落提示，如 (前奏)、（间奏）
    line_no_paren_tag = re.sub(
        r"^[（(]\s*(?:前奏|间奏|过门|尾奏|主歌|副歌|Intro|Outro|Bridge|Chorus|Verse)[^）)]*[）)]$",
        "",
        line,
        flags=re.IGNORECASE,
    ).strip()
    if not line_no_paren_tag:
        return ""
    if _SECTION_OR_BOILERPLATE_RE.match(line_no_paren_tag):
        return ""
    return line_no_paren_tag


# ==============================================================================
# 阶段 1：纯人声分离 (带缓存，支持公网共享模型目录 models_dir)
# ==============================================================================

def _separate_with_audio_separator(
    ascii_input_mp3: Path,
    ascii_out_dir: Path,
    models_dir: Path,
) -> Optional[Path]:
    """使用 audio-separator (UVR-MDX-NET-Inst_HQ_3 或轻量模型) 提取纯人声"""
    try:
        import torch as _torch  # 预加载 torch\lib CUDA/cuDNN DLL 目录供 onnxruntime-gpu 加速
    except Exception:
        pass
    from audio_separator.separator import Separator

    models_dir.mkdir(parents=True, exist_ok=True)
    init_sig = inspect.signature(Separator.__init__).parameters
    sep_kwargs: Dict[str, object] = {
        "output_dir": str(ascii_out_dir),
        "output_format": "WAV",
    }
    if "model_file_dir" in init_sig:
        sep_kwargs["model_file_dir"] = str(models_dir)

    separator = Separator(**sep_kwargs)

    candidate_models = [
        "UVR-MDX-NET-Inst_HQ_3.onnx",
        "UVR-MDX-NET-Inst_1.onnx",
        "UVR_MDXNET_KARA_2.onnx",
    ]
    loaded = False
    last_err: Optional[Exception] = None
    for model_file in candidate_models:
        try:
            separator.load_model(model_filename=model_file)
            loaded = True
            break
        except Exception as exc:
            last_err = exc
            continue

    if not loaded:
        raise RuntimeError(f"audio-separator 模型加载失败: {last_err}")

    output_files = separator.separate(str(ascii_input_mp3))
    resolved_files: List[Path] = []
    for f in output_files:
        fp = Path(f)
        if not fp.is_absolute():
            candidate = ascii_out_dir / fp.name
            fp = candidate if candidate.exists() else Path(ascii_out_dir) / fp
        if fp.exists():
            resolved_files.append(fp)

    for fp in resolved_files:
        if "(vocals)" in fp.name.lower() or "_vocals" in fp.name.lower():
            return fp
    for fp in resolved_files:
        if "(instrumental)" not in fp.name.lower():
            return fp
    return resolved_files[0] if resolved_files else None


def _separate_with_demucs(
    mp3_path: Path,
    target_vocals_path: Path,
    device: str,
    extra_stem_dir: Optional[Path] = None,
) -> Path:
    """使用 demucs (htdemucs) 提取纯人声（PyTorch 原生支持 CUDA / CPU）"""
    import librosa
    import soundfile as sf
    import torch
    from demucs.apply import apply_model
    from demucs.pretrained import get_model

    model = get_model("htdemucs")
    model.eval()
    run_device = device if (device == "cuda" and torch.cuda.is_available()) else "cpu"
    model.to(run_device)

    y, _ = librosa.load(str(mp3_path), sr=model.samplerate, mono=False)
    if y.ndim == 1:
        y = np.stack([y, y], axis=0)
    elif y.shape[0] > 2:
        y = y[:2, :]

    wav_tensor = torch.from_numpy(y.astype(np.float32))
    ref = wav_tensor.mean(0)
    ref_mean = ref.mean()
    ref_std = ref.std() + 1e-8
    norm_wav = (wav_tensor - ref_mean) / ref_std

    try:
        with torch.no_grad():
            sources = apply_model(
                model,
                norm_wav[None],
                device=run_device,
                shifts=1,
                split=True,
                overlap=0.25,
            )[0]
    except RuntimeError as exc:
        if "out of memory" in str(exc).lower() and run_device == "cuda":
            torch.cuda.empty_cache()
            model.to("cpu")
            with torch.no_grad():
                sources = apply_model(
                    model,
                    norm_wav[None],
                    device="cpu",
                    shifts=1,
                    split=True,
                    overlap=0.25,
                )[0]
        else:
            raise

    sources = sources * ref_std + ref_mean
    vocals_idx = list(model.sources).index("vocals")
    vocals_np = sources[vocals_idx].cpu().numpy()

    target_vocals_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(
        str(target_vocals_path),
        vocals_np.T,
        model.samplerate,
        subtype="PCM_16",
    )
    if extra_stem_dir is not None:
        extra_stem_dir = Path(extra_stem_dir)
        extra_stem_dir.mkdir(parents=True, exist_ok=True)
        source_names = list(model.sources)
        for stem_name in ("bass", "drums", "other"):
            if stem_name not in source_names:
                continue
            stem_np = sources[source_names.index(stem_name)].cpu().numpy()
            sf.write(
                str(extra_stem_dir / f"{stem_name}.wav"),
                stem_np.T,
                model.samplerate,
                subtype="PCM_16",
            )
    return target_vocals_path


def separate_vocals(
    mp3_path: Path,
    cache_dir: Path,
    song_name: str,
    device: Optional[str] = None,
    models_dir: Optional[Path] = None,
) -> Path:
    """提取纯人声 vocals.wav 并缓存；若已存在则跳过分离"""
    mp3_path = Path(mp3_path)
    cache_dir = Path(cache_dir)
    safe_name = sanitize_windows_name(song_name)
    song_cache_dir = cache_dir / safe_name
    song_cache_dir.mkdir(parents=True, exist_ok=True)

    vocals_cache_path = song_cache_dir / "vocals.wav"
    if vocals_cache_path.exists() and vocals_cache_path.stat().st_size > 2048:
        return vocals_cache_path

    if device is None:
        device, _ = get_compute_device()

    shared_models_dir = Path(models_dir) if models_dir is not None else (cache_dir / "_models")
    tmp_dir = _ascii_temp_dir(cache_dir, safe_name)
    ascii_mp3 = tmp_dir / "input.mp3"
    ascii_out = tmp_dir / "sep_out"
    ascii_out.mkdir(parents=True, exist_ok=True)

    errors: List[str] = []
    try:
        shutil.copy2(mp3_path, ascii_mp3)

        try:
            sep_vocal = _separate_with_audio_separator(
                ascii_input_mp3=ascii_mp3,
                ascii_out_dir=ascii_out,
                models_dir=shared_models_dir,
            )
            if sep_vocal is not None and sep_vocal.exists():
                shutil.copy2(sep_vocal, vocals_cache_path)
                return vocals_cache_path
        except Exception as exc_uvr:
            errors.append(f"audio-separator: {exc_uvr}")

        try:
            return _separate_with_demucs(
                mp3_path=ascii_mp3,
                target_vocals_path=vocals_cache_path,
                device=device,
            )
        except Exception as exc_demucs:
            errors.append(f"demucs: {exc_demucs}")

        raise RuntimeError(
            "人声分离失败，请检查 audio-separator 或 demucs 是否正确安装。详细错误: "
            + " | ".join(errors)
        )
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def separate_band_stems(
    mp3_path: Path,
    song_cache_dir: Path,
    device: Optional[str] = None,
) -> Tuple[Optional[Path], Optional[Path], Optional[Path]]:
    """缓存鼓、贝斯、其余三条。已有人声文件时不覆盖。失败时三份都空着，合奏仍可按和弦出谱。"""
    song_cache_dir = Path(song_cache_dir)
    song_cache_dir.mkdir(parents=True, exist_ok=True)
    bass_path = song_cache_dir / "bass.wav"
    drums_path = song_cache_dir / "drums.wav"
    other_path = song_cache_dir / "other.wav"
    ready = [
        p for p in (bass_path, drums_path, other_path)
        if p.exists() and p.stat().st_size > 2048
    ]
    if len(ready) == 3:
        return bass_path, drums_path, other_path

    if device is None:
        device, _ = get_compute_device()
    tmp_dir = _ascii_temp_dir(song_cache_dir, "stems")
    try:
        ascii_mp3 = tmp_dir / "input.mp3"
        shutil.copy2(mp3_path, ascii_mp3)
        dummy_vocals = tmp_dir / "vocals.wav"
        _separate_with_demucs(
            mp3_path=ascii_mp3,
            target_vocals_path=dummy_vocals,
            device=device,
            extra_stem_dir=song_cache_dir,
        )
        real_vocals = song_cache_dir / "vocals.wav"
        if dummy_vocals.exists() and (not real_vocals.exists() or real_vocals.stat().st_size < 2048):
            shutil.copy2(dummy_vocals, real_vocals)
    except Exception:
        return None, None, None
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    if all(p.exists() and p.stat().st_size > 2048 for p in (bass_path, drums_path, other_path)):
        return bass_path, drums_path, other_path
    return None, None, None


# ==============================================================================
# 阶段 2：BPM 测速与调性估算 (librosa)
# ==============================================================================

def normalize_bpm(
    bpm: float,
    fix_bpm_range: bool = True,
    min_bpm: float = 65.0,
    max_bpm: float = 145.0,
) -> int:
    """对 BPM 执行合理区间倍速折半/倍增修正（默认限制在 65 - 145 BPM）"""
    if bpm is None or np.isnan(bpm) or bpm <= 0:
        return 100
    val = float(bpm)
    if fix_bpm_range:
        while val > max_bpm:
            val /= 2.0
        while val < min_bpm:
            val *= 2.0
        val = max(min_bpm, min(max_bpm, val))
    return max(30, min(240, int(round(val))))


def _median_syllable_ioi(vocals_path: Optional[Path], sr: int) -> float:
    """用人声起音间隔估计一句之内的典型字长，用来选择可读的四分音符速度。"""
    if vocals_path is None or not Path(vocals_path).exists():
        return 0.32
    import librosa

    y, _ = librosa.load(str(vocals_path), sr=sr, mono=True)
    if y.size < sr:
        return 0.32
    onsets = librosa.onset.onset_detect(
        y=y, sr=sr, hop_length=256, units="time", delta=0.08, backtrack=False
    )
    if len(onsets) < 8:
        return 0.32
    gaps = np.diff(onsets)
    gaps = gaps[(gaps >= 0.12) & (gaps <= 0.85)]
    if gaps.size < 6:
        return 0.32
    return float(np.median(gaps))


def _choose_readable_bpm(pulse_bpm: float, median_syllable_sec: float) -> float:
    """
    在鼓点脉冲、半速、倍速里选择速度，让较密的字落在八分音符附近，
    避免整首被记成双下划线十六分音符。
    """
    return refine_tempo_with_lyrics(
        pulse_bpm,
        [],
        median_syllable_sec=median_syllable_sec,
    )


def refine_tempo_with_lyrics(
    exact_bpm: float,
    aligned_chars: Sequence[AlignedChar],
    median_syllable_sec: float = 0.0,
) -> float:
    """用逐字时间间隔，在当前速度的半速/倍速里选更适合视唱的四分音符速度。"""
    iois: List[float] = []
    for i in range(len(aligned_chars) - 1):
        if aligned_chars[i + 1].is_line_start:
            continue
        dt = aligned_chars[i + 1].start_sec - aligned_chars[i].start_sec
        if 0.08 <= dt <= 0.95:
            iois.append(dt)
    if len(iois) >= 10:
        p25 = float(np.percentile(iois, 25))
        p50 = float(np.percentile(iois, 50))
    elif median_syllable_sec > 0:
        p50 = float(median_syllable_sec)
        p25 = p50 * 0.78
    else:
        return float(exact_bpm)

    candidates = [float(exact_bpm)]
    if exact_bpm / 2.0 >= 52.0:
        candidates.append(exact_bpm / 2.0)
    if exact_bpm * 2.0 <= 188.0:
        candidates.append(exact_bpm * 2.0)

    def cost(bpm: float) -> float:
        beat = 60.0 / bpm
        r25 = p25 / beat
        r50 = p50 / beat
        score = abs(r25 - 0.5) + 0.35 * min(abs(r50 - 0.55), abs(r50 - 1.0))
        if r25 < 0.40:
            score += 1.1
        if r50 > 1.45:
            score += 0.4
        return score

    return float(min(candidates, key=cost))


def _estimate_downbeat_offset(y: np.ndarray, sr: int, quarter_sec: float) -> float:
    """用低频起音在 1、3 拍上的能量，估计 4/4 小节第一拍相对音频起点的偏移。"""
    import librosa

    hop = 256
    spec = np.abs(librosa.stft(y, n_fft=2048, hop_length=hop))
    freqs = librosa.fft_frequencies(sr=sr, n_fft=2048)
    low = spec[freqs <= 180.0].sum(axis=0)
    flux = np.maximum(np.diff(low, prepend=low[0]), 0.0)
    duration = len(y) / float(sr)
    bar = quarter_sec * 4.0

    def score(offset: float) -> float:
        acc = 0.0
        n = 0
        t = offset if offset > 0.05 else offset + bar
        while t < duration - 0.05 and n < 90:
            fr = int(round(t * sr / hop))
            fr3 = int(round((t + 2.0 * quarter_sec) * sr / hop))
            if 0 <= fr < len(flux):
                acc += float(flux[fr])
            if 0 <= fr3 < len(flux):
                acc += 0.5 * float(flux[fr3])
            t += bar
            n += 1
        return acc / max(1, n)

    best_off = 0.0
    best_sc = -1.0
    for k in range(8):
        off = (k * quarter_sec / 2.0) % bar
        sc = score(off)
        if sc > best_sc:
            best_sc = sc
            best_off = off
    if bar - best_off < quarter_sec * 0.18:
        return 0.0
    return float(best_off)


def estimate_bpm_and_key(
    mp3_path: Path,
    vocals_path: Optional[Path] = None,
    fix_bpm_range: bool = True,
) -> Tuple[int, str, float, float]:
    """
    提取可唱的整数 BPM、首调标签、用于量化的精确 BPM，以及第一拍偏移（秒）。
    精确 BPM 与强拍偏移用来避免整首曲子越往后越跑拍。
    """
    import librosa

    mp3_path = Path(mp3_path)
    source_for_bpm = mp3_path if mp3_path.exists() else Path(vocals_path)
    y_mix, sr = librosa.load(str(source_for_bpm), sr=22050, mono=True)

    if y_mix.size < sr:
        return 100, "1=C (C大调)", 100.0, 0.0

    hop = 256
    onset_env = librosa.onset.onset_strength(y=y_mix, sr=sr, hop_length=hop)
    tempo, beats = librosa.beat.beat_track(
        onset_envelope=onset_env, sr=sr, hop_length=hop, start_bpm=96, tightness=80
    )
    beat_times = librosa.frames_to_time(np.atleast_1d(beats), sr=sr, hop_length=hop)
    raw_bpm = float(np.asarray(tempo).reshape(-1)[0])
    if len(beat_times) >= 8:
        ibis = np.diff(beat_times)
        med = float(np.median(ibis))
        good = ibis[(ibis > med * 0.82) & (ibis < med * 1.18)]
        if good.size >= 4:
            raw_bpm = 60.0 / float(np.mean(good))

    syllable = _median_syllable_ioi(vocals_path, sr)
    exact_bpm = _choose_readable_bpm(raw_bpm, syllable)
    if fix_bpm_range:
        while exact_bpm > 168.0:
            exact_bpm /= 2.0
        while exact_bpm < 52.0:
            exact_bpm *= 2.0
    exact_bpm = float(max(40.0, min(200.0, exact_bpm)))
    display_bpm = int(round(exact_bpm))
    quarter = 60.0 / exact_bpm
    downbeat = _estimate_downbeat_offset(y_mix, sr, quarter)

    y_for_key = y_mix
    vocal_vec = None
    if vocals_path is not None and Path(vocals_path).exists():
        try:
            y_voc, _ = librosa.load(str(vocals_path), sr=sr, mono=True)
            n = min(len(y_mix), len(y_voc))
            if n > sr:
                denom = float(np.dot(y_voc[:n], y_voc[:n])) + 1e-8
                alpha = float(np.clip(np.dot(y_mix[:n], y_voc[:n]) / denom, 0.45, 1.15))
                y_inst = y_mix.copy()
                y_inst[:n] = y_mix[:n] - alpha * y_voc[:n]
                y_for_key = y_inst
            if y_voc.size > sr:
                y_vharm = librosa.effects.harmonic(y_voc, margin=2.0)
                vchroma = librosa.feature.chroma_cqt(y=y_vharm, sr=sr)
                v_energy = np.sum(vchroma, axis=0)
                v_mask = v_energy > (np.median(v_energy) * 0.35)
                vocal_vec = (
                    np.mean(vchroma[:, v_mask], axis=1) if np.any(v_mask) else np.mean(vchroma, axis=1)
                )
        except Exception:
            y_for_key = y_mix
            vocal_vec = None

    y_harm = librosa.effects.harmonic(y_for_key, margin=2.0)
    chroma = librosa.feature.chroma_cqt(y=y_harm, sr=sr)
    frame_energy = np.sum(chroma, axis=0)
    active_mask = frame_energy > (np.median(frame_energy) * 0.25)
    chroma_vec = (
        np.mean(chroma[:, active_mask], axis=1) if np.any(active_mask) else np.mean(chroma, axis=1)
    )
    # 人声色度与伴奏一起投票。属音低音在流行歌里很常见，不能单靠低音把主音判成属音。

    def _key_score(inst_profile: np.ndarray, vocal_profile: np.ndarray) -> float:
        if np.std(chroma_vec) <= 1e-6:
            inst_corr = 0.0
        else:
            inst_corr = float(np.corrcoef(chroma_vec, inst_profile)[0, 1])
        if vocal_vec is None or np.std(vocal_vec) <= 1e-6:
            return inst_corr
        vocal_corr = float(np.corrcoef(vocal_vec, vocal_profile)[0, 1])
        if not np.isfinite(vocal_corr):
            return inst_corr
        return 0.62 * inst_corr + 0.38 * vocal_corr

    best_score = -1e9
    best_key_label = "1=C (C大调)"
    if np.std(chroma_vec) > 1e-6 or (vocal_vec is not None and np.std(vocal_vec) > 1e-6):
        for shift in range(12):
            maj_rot = np.roll(_KS_MAJOR_PROFILE, shift)
            min_rot = np.roll(_KS_MINOR_PROFILE, shift)
            maj_corr = _key_score(maj_rot, maj_rot)
            min_corr = _key_score(min_rot, min_rot)
            if maj_corr > best_score:
                best_score = maj_corr
                best_key_label = _PITCH_KEY_TABLE[shift][0]
            if min_corr > best_score:
                best_score = min_corr
                best_key_label = _MINOR_KEY_TABLE[shift][0]

    return display_bpm, best_key_label, exact_bpm, downbeat


def parse_key_to_music21(key_label: str):
    """将界面调性标签转换为 music21.key.Key 对象"""
    from music21 import key as m21_key

    text = (key_label or "").strip()
    if text in _KEY_LABEL_TO_M21:
        tonic, mode = _KEY_LABEL_TO_M21[text]
        return m21_key.Key(tonic, mode)

    m = re.search(r"1\s*=\s*([A-Ga-g][#b\-]?)", text)
    token = m.group(1) if m else text.split()[0] if text else "C"
    is_minor = "小调" in text or (token.endswith("m") and len(token) >= 2)
    if token.endswith("m") and len(token) >= 2:
        token = token[:-1]
    token_m21 = token[0].upper() + token[1:].replace("b", "-")
    if is_minor:
        return m21_key.Key(token_m21.lower(), "minor")
    return m21_key.Key(token_m21, "major")


# ==============================================================================
# 阶段 3：歌词解析与逐字时间轴强制对齐 (stable-ts + Whisper)
# ==============================================================================

def _is_cjk_or_digit(ch: str) -> bool:
    code = ord(ch)
    return (
        0x4E00 <= code <= 0x9FFF
        or 0x3400 <= code <= 0x4DBF
        or 0x20000 <= code <= 0x2A6DF
        or ch.isdigit()
    )


def parse_lyrics_tokens(lyrics_text: str) -> List[LyricUnit]:
    """
    将歌词纯文本解析为发音单元序列：
    - 自动剔除 [...]/【...】 标签、段落标记行、版权声明及词曲署名行
    - 记录每行起首字 `is_line_start=True` 供句尾防漂移校准使用
    - 紧跟在字词后的 '-' 识别为手动延音/转音占位符 (extra_holds += 1)
    """
    units: List[LyricUnit] = []
    lines = (lyrics_text or "").splitlines()

    for idx, raw_line in enumerate(lines):
        line = _clean_lyric_line(raw_line, idx)
        if not line:
            continue

        first_in_this_line = True
        i = 0
        n = len(line)
        while i < n:
            ch = line[i]
            if ch in _HOLD_CHARS:
                if units:
                    units[-1].extra_holds += 1
                i += 1
            elif _is_cjk_or_digit(ch):
                units.append(
                    LyricUnit(text=ch, extra_holds=0, is_line_start=first_in_this_line)
                )
                first_in_this_line = False
                i += 1
            elif ch.isascii() and ch.isalpha():
                j = i + 1
                while j < n and (
                    (line[j].isascii() and line[j].isalpha()) or line[j] == "'"
                ):
                    j += 1
                units.append(
                    LyricUnit(
                        text=line[i:j],
                        extra_holds=0,
                        is_line_start=first_in_this_line,
                    )
                )
                first_in_this_line = False
                i = j
            else:
                i += 1

    return units


def _split_word_into_atomic_strings(word_str: str) -> List[str]:
    atoms: List[str] = []
    s = (word_str or "").strip()
    i = 0
    n = len(s)
    while i < n:
        ch = s[i]
        if _is_cjk_or_digit(ch):
            atoms.append(ch)
            i += 1
        elif ch.isascii() and ch.isalpha():
            j = i + 1
            while j < n and ((s[j].isascii() and s[j].isalpha()) or s[j] == "'"):
                j += 1
            atoms.append(s[i:j])
            i = j
        else:
            i += 1
    return atoms


def _build_clean_text_for_whisper(lyrics_text: str) -> str:
    """构建供 stable-ts 强制对齐的纯净文本（行尾补充中文逗号锚定乐句换气边界）"""
    clean_lines: List[str] = []
    for idx, raw_line in enumerate((lyrics_text or "").splitlines()):
        line = _clean_lyric_line(raw_line, idx)
        if not line:
            continue
        cleaned = re.sub(r"[\-—－~～]+", " ", line)
        cleaned = re.sub(r"\s+", " ", cleaned).strip()
        if cleaned:
            if cleaned[-1] not in "，。！？,.!?；;":
                cleaned = cleaned + "，"
            clean_lines.append(cleaned)
    return "\n".join(clean_lines)


def _load_whisper_model(model_name: str, device: str):
    import stable_whisper
    import torch

    key = (model_name, device)
    if key in _WHISPER_MODEL_CACHE:
        return _WHISPER_MODEL_CACHE[key], device

    try:
        model = stable_whisper.load_model(model_name, device=device)
        _WHISPER_MODEL_CACHE[key] = model
        return model, device
    except RuntimeError as exc:
        if device == "cuda" and "out of memory" in str(exc).lower():
            torch.cuda.empty_cache()
            cpu_key = (model_name, "cpu")
            if cpu_key not in _WHISPER_MODEL_CACHE:
                _WHISPER_MODEL_CACHE[cpu_key] = stable_whisper.load_model(
                    model_name, device="cpu"
                )
            return _WHISPER_MODEL_CACHE[cpu_key], "cpu"
        raise


def _fix_line_end_boundary_slips(aligned: List[AlignedChar]) -> List[AlignedChar]:
    """
    修正 Whisper DTW 常见句尾漂移现象：
    当某行最后一个字（与前一字同行，但下一字是新行行首）跨越 >1.2s 的换气静音段，
    紧贴到下一行行首字起音点时，自动将其拉回本句句尾时间段，防止句尾字抢占下一句首字音符。
    """
    n = len(aligned)
    if n < 3:
        return aligned

    for i in range(1, n - 1):
        cur = aligned[i]
        prev = aligned[i - 1]
        nxt = aligned[i + 1]
        # cur 不是行首（与 prev 同行），且 nxt 是新的一行行首 -> cur 为本句最末一字
        if (not cur.is_line_start) and nxt.is_line_start:
            gap_before = cur.start_sec - prev.end_sec
            gap_after = nxt.start_sec - cur.end_sec
            if gap_before > 1.25 and gap_after < 0.35:
                pulled_start = prev.end_sec
                pulled_end = min(nxt.start_sec - 0.4, prev.end_sec + 0.72)
                if pulled_end > pulled_start + 0.08:
                    cur.start_sec = round(pulled_start, 3)
                    cur.end_sec = round(pulled_end, 3)
    return aligned


def _map_units_to_timed_atoms(
    units: Sequence[LyricUnit],
    timed_atoms: Sequence[Tuple[str, float, float]],
    audio_duration: float,
) -> List[AlignedChar]:
    if not units:
        return []

    if not timed_atoms:
        step = max(0.2, audio_duration / max(1, len(units)))
        return [
            AlignedChar(
                char=u.text,
                start_sec=round(idx * step, 3),
                end_sec=round(min(audio_duration, (idx + 1) * step), 3),
                extra_holds=u.extra_holds,
                is_line_start=u.is_line_start,
            )
            for idx, u in enumerate(units)
        ]

    src_tokens = [u.text.lower() for u in units]
    ref_tokens = [t[0].lower() for t in timed_atoms]
    matcher = difflib.SequenceMatcher(a=src_tokens, b=ref_tokens, autojunk=False)

    mapped_times: List[Optional[Tuple[float, float]]] = [None] * len(units)

    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            for offset in range(i2 - i1):
                _, st, ed = timed_atoms[j1 + offset]
                mapped_times[i1 + offset] = (st, ed)
        elif tag == "replace" and (i2 - i1) > 0 and (j2 - j1) > 0:
            span_start = timed_atoms[j1][1]
            span_end = max(span_start + 0.05, timed_atoms[j2 - 1][2])
            count = i2 - i1
            dur = (span_end - span_start) / count
            for offset in range(count):
                mapped_times[i1 + offset] = (
                    span_start + offset * dur,
                    span_start + (offset + 1) * dur,
                )

    n = len(units)
    idx = 0
    while idx < n:
        if mapped_times[idx] is not None:
            idx += 1
            continue
        gap_start_idx = idx
        while idx < n and mapped_times[idx] is None:
            idx += 1
        gap_end_idx = idx

        prev_time = mapped_times[gap_start_idx - 1][1] if gap_start_idx > 0 else 0.0
        next_time = (
            mapped_times[gap_end_idx][0]
            if gap_end_idx < n and mapped_times[gap_end_idx] is not None
            else min(audio_duration, prev_time + 0.35 * (gap_end_idx - gap_start_idx))
        )
        if next_time <= prev_time:
            next_time = min(audio_duration, prev_time + 0.12 * (gap_end_idx - gap_start_idx))

        count = gap_end_idx - gap_start_idx
        step = max(0.04, (next_time - prev_time) / count)
        for k in range(count):
            st = prev_time + k * step
            ed = prev_time + (k + 1) * step
            mapped_times[gap_start_idx + k] = (st, ed)

    aligned: List[AlignedChar] = []
    last_start = 0.0
    for u, tm in zip(units, mapped_times):
        st, ed = tm if tm is not None else (last_start, last_start + 0.25)
        st = max(last_start, float(st))
        ed = max(st + 0.04, float(ed))
        last_start = st
        aligned.append(
            AlignedChar(
                char=u.text,
                start_sec=round(st, 3),
                end_sec=round(ed, 3),
                extra_holds=u.extra_holds,
                is_line_start=u.is_line_start,
            )
        )

    return _fix_line_end_boundary_slips(aligned)


def align_lyrics(
    vocals_path: Path,
    lyrics_text: str,
    whisper_model_name: str = "small",
    device: Optional[str] = None,
    cache_song_dir: Optional[Path] = None,
    use_cache: bool = True,
) -> List[AlignedChar]:
    """使用 stable-ts 对纯人声 vocals.wav 与清洗后的纯文本歌词执行强制时间轴对齐"""
    import librosa
    import soundfile as sf

    vocals_path = Path(vocals_path)
    units = parse_lyrics_tokens(lyrics_text)
    if not units:
        return []

    clean_text = _build_clean_text_for_whisper(lyrics_text)
    # 兼容复用已有缓存（同时对新文本按 hash 缓存）
    atoms_only_str = "".join(u.text for u in units)
    text_hash = hashlib.md5(atoms_only_str.encode("utf-8")).hexdigest()[:10]

    cache_file: Optional[Path] = None
    if cache_song_dir is not None:
        cache_song_dir = Path(cache_song_dir)
        cache_song_dir.mkdir(parents=True, exist_ok=True)
        cache_file = cache_song_dir / f"align_{whisper_model_name}_{text_hash}.json"
        if use_cache:
            # 优先匹配精确 hash 缓存，其次兼容同模型旧缓存并通过 SequenceMatcher 安全映射
            candidates = [cache_file] + sorted(
                cache_song_dir.glob(f"align_{whisper_model_name}_*.json"),
                key=lambda p: p.stat().st_mtime,
                reverse=True,
            )
            for cand in candidates:
                if cand.exists():
                    try:
                        cached_data = json.loads(cand.read_text(encoding="utf-8"))
                        timed_atoms = [
                            (item["char"], float(item["start_sec"]), float(item["end_sec"]))
                            for item in cached_data
                        ]
                        ref_toks = [t[0].lower() for t in timed_atoms]
                        src_toks = [u.text.lower() for u in units]
                        if (
                            timed_atoms
                            and difflib.SequenceMatcher(
                                a=src_toks, b=ref_toks, autojunk=False
                            ).ratio()
                            >= 0.85
                        ):
                            info = sf.info(str(vocals_path))
                            return _map_units_to_timed_atoms(
                                units, timed_atoms, float(info.duration)
                            )
                    except Exception:
                        continue

    if device is None:
        device, _ = get_compute_device()

    audio_16k, _ = librosa.load(str(vocals_path), sr=16000, mono=True)
    audio_16k = audio_16k.astype(np.float32)
    audio_duration = float(len(audio_16k)) / 16000.0

    model, _ = _load_whisper_model(whisper_model_name, device)
    result = model.align(
        audio_16k,
        clean_text,
        language="zh",
        suppress_silence=True,
    )

    timed_atoms: List[Tuple[str, float, float]] = []
    segments = getattr(result, "segments", []) or []
    for seg in segments:
        words = getattr(seg, "words", []) or []
        for w in words:
            w_text = getattr(w, "word", "")
            w_start = float(getattr(w, "start", 0.0))
            w_end = max(w_start + 0.02, float(getattr(w, "end", w_start + 0.05)))
            sub_atoms = _split_word_into_atomic_strings(w_text)
            if not sub_atoms:
                continue
            step = (w_end - w_start) / len(sub_atoms)
            for idx, atom in enumerate(sub_atoms):
                timed_atoms.append(
                    (atom, w_start + idx * step, w_start + (idx + 1) * step)
                )

    if cache_file is not None and timed_atoms:
        serializable = [
            {"char": ch, "start_sec": round(st, 3), "end_sec": round(ed, 3)}
            for ch, st, ed in timed_atoms
        ]
        cache_file.write_text(
            json.dumps(serializable, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    return _map_units_to_timed_atoms(units, timed_atoms, audio_duration)


def reconcile_lyrics_with_cached_alignment(
    edited_lyrics_text: str,
    cached_aligned_chars: Sequence[AlignedChar],
    vocals_path: Path,
    whisper_model_name: str = "small",
    cache_song_dir: Optional[Path] = None,
) -> List[AlignedChar]:
    new_units = parse_lyrics_tokens(edited_lyrics_text)
    if not new_units:
        return []

    old_tokens = [c.char.lower() for c in cached_aligned_chars]
    new_tokens = [u.text.lower() for u in new_units]
    similarity = difflib.SequenceMatcher(a=old_tokens, b=new_tokens, autojunk=False).ratio()

    if cached_aligned_chars and similarity >= 0.75:
        import soundfile as sf

        timed_atoms = [(c.char, c.start_sec, c.end_sec) for c in cached_aligned_chars]
        try:
            audio_duration = float(sf.info(str(vocals_path)).duration)
        except Exception:
            audio_duration = (
                max((c.end_sec for c in cached_aligned_chars), default=60.0) + 5.0
            )
        return _map_units_to_timed_atoms(new_units, timed_atoms, audio_duration)

    return align_lyrics(
        vocals_path=vocals_path,
        lyrics_text=edited_lyrics_text,
        whisper_model_name=whisper_model_name,
        cache_song_dir=cache_song_dir,
        use_cache=True,
    )


# ==============================================================================
# 阶段 4：音符转录、前奏/间奏/尾奏伴奏残留剔除与防错位绑定
# ==============================================================================

def _extract_raw_basic_pitch_notes(
    vocals_path: Path,
    cache_song_dir: Optional[Path] = None,
) -> List[MelodyNote]:
    vocals_path = Path(vocals_path)
    raw_cache_file: Optional[Path] = None
    if cache_song_dir is not None:
        cache_song_dir = Path(cache_song_dir)
        cache_song_dir.mkdir(parents=True, exist_ok=True)
        raw_cache_file = cache_song_dir / "raw_basic_pitch_notes.json"
        if raw_cache_file.exists():
            try:
                items = json.loads(raw_cache_file.read_text(encoding="utf-8"))
                return [MelodyNote(**item) for item in items]
            except Exception:
                pass

    try:
        import torch as _torch  # 预加载 torch\lib CUDA/cuDNN DLL 目录供 onnxruntime-gpu 加速
    except Exception:
        pass
    from basic_pitch import ICASSP_2022_MODEL_PATH
    from basic_pitch.inference import predict

    base_cache = cache_song_dir.parent if cache_song_dir is not None else vocals_path.parent
    tmp_dir = _ascii_temp_dir(base_cache, vocals_path.parent.name + "_bp")
    ascii_wav = tmp_dir / "vocals.wav"
    try:
        shutil.copy2(vocals_path, ascii_wav)
        _, _, note_events = predict(
            str(ascii_wav),
            ICASSP_2022_MODEL_PATH,
            onset_threshold=0.5,
            frame_threshold=0.3,
            minimum_note_length=45.0,
            minimum_frequency=75.0,
            maximum_frequency=1100.0,
        )
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    raw_notes: List[MelodyNote] = []
    for ev in note_events:
        start_s = float(ev[0])
        end_s = float(ev[1])
        pitch_midi = int(ev[2])
        amp = float(ev[3]) if len(ev) > 3 else 0.8
        if 40 <= pitch_midi <= 88 and end_s > start_s:
            raw_notes.append(
                MelodyNote(
                    pitch_midi=pitch_midi,
                    start_sec=round(start_s, 4),
                    end_sec=round(end_s, 4),
                    amplitude=round(amp, 4),
                )
            )

    raw_notes.sort(key=lambda n: (n.start_sec, -n.amplitude))

    if raw_cache_file is not None:
        raw_cache_file.write_text(
            json.dumps([asdict(n) for n in raw_notes], ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    return raw_notes


def filter_monophonic_melody(
    raw_notes: Sequence[MelodyNote],
    min_note_duration: float = 0.11,
) -> List[MelodyNote]:
    """将 basic-pitch 输出的多音候选过滤为纯净单声部主旋律"""
    candidates = [
        MelodyNote(
            pitch_midi=n.pitch_midi,
            start_sec=n.start_sec,
            end_sec=n.end_sec,
            amplitude=n.amplitude,
        )
        for n in raw_notes
        if (n.end_sec - n.start_sec) >= min_note_duration
    ]
    if not candidates:
        return []

    candidates.sort(key=lambda n: (n.start_sec, -n.amplitude, n.pitch_midi))

    mono: List[MelodyNote] = []
    for cur in candidates:
        if not mono:
            mono.append(cur)
            continue

        prev = mono[-1]
        if abs(cur.start_sec - prev.start_sec) < 0.045:
            prev_score = prev.amplitude
            cur_score = cur.amplitude
            if cur.pitch_midi - prev.pitch_midi == 12 and cur_score < prev_score * 1.25:
                continue
            if prev.pitch_midi - cur.pitch_midi == 12 and prev_score < cur_score * 1.25:
                mono[-1] = cur
                continue
            if cur_score > prev_score * 1.05:
                mono[-1] = cur
            continue

        if cur.end_sec <= prev.end_sec and cur.amplitude < prev.amplitude * 0.65:
            continue

        if prev.end_sec > cur.start_sec:
            prev.end_sec = cur.start_sec
            if prev.duration < max(0.04, min_note_duration * 0.65):
                mono.pop()

        mono.append(cur)

    return [n for n in mono if n.duration >= max(0.045, min_note_duration * 0.75)]


def transcribe_melody_notes(
    vocals_path: Path,
    min_note_duration: float = 0.11,
    cache_song_dir: Optional[Path] = None,
) -> Tuple[List[MelodyNote], List[MelodyNote]]:
    raw_notes = _extract_raw_basic_pitch_notes(vocals_path, cache_song_dir=cache_song_dir)
    mono_notes = filter_monophonic_melody(raw_notes, min_note_duration=min_note_duration)
    return mono_notes, raw_notes


def clean_vocal_score_notes(
    bound_notes: Sequence[BoundNote],
    aligned_chars: Sequence[AlignedChar],
) -> List[BoundNote]:
    """
    消除声乐简谱前奏/间奏/尾奏中的无词伴奏残留（如笛子/古筝/吉他泄漏到干声中的杂音）：
    1. 裁掉全曲第一个有词音符之前的全部前奏伴奏残留音符；
    2. 裁掉全曲最后一个有词音符（含其直属转音/延音尾音）之后的全部尾奏伴奏残留音符；
    3. 过滤句间长间奏（相邻歌词间隔 > 1.6 秒）中未绑定任何歌词与连音线的伴奏串音；
    4. 合并同一长音内部因人声颤音被切碎的零间隙同音高无词碎片，使谱面干净利落。
    """
    if not bound_notes:
        return []
    if not aligned_chars:
        return list(bound_notes)

    lyric_indices = [i for i, b in enumerate(bound_notes) if b.lyric]
    if not lyric_indices:
        return list(bound_notes)

    first_idx = lyric_indices[0]
    last_idx = lyric_indices[-1]

    # 包含末字自身的同组 Slur 或同音 Tie 尾音
    end_slur = bound_notes[last_idx].slur_group_id
    while last_idx + 1 < len(bound_notes):
        nxt = bound_notes[last_idx + 1]
        if end_slur is not None and nxt.slur_group_id == end_slur:
            last_idx += 1
        elif bound_notes[last_idx].tie_to_next and nxt.pitch_midi == bound_notes[last_idx].pitch_midi:
            last_idx += 1
        else:
            break

    trimmed = list(bound_notes[first_idx : last_idx + 1])

    # 收集所有非演唱长间奏时间区间 (gap > 1.6s)
    interlude_zones: List[Tuple[float, float]] = []
    for k in range(len(aligned_chars) - 1):
        c_cur = aligned_chars[k]
        c_nxt = aligned_chars[k + 1]
        if c_nxt.start_sec - c_cur.end_sec > 1.6:
            z_start = c_cur.end_sec + 0.32
            z_end = c_nxt.start_sec - 0.10
            if z_end > z_start:
                interlude_zones.append((z_start, z_end))

    filtered: List[BoundNote] = []
    for idx_b, bn in enumerate(trimmed):
        prev_tied_to_me = idx_b > 0 and trimmed[idx_b - 1].tie_to_next
        is_orphan = (
            bn.lyric is None
            and bn.slur_group_id is None
            and not bn.tie_to_next
            and not prev_tied_to_me
        )
        if is_orphan and interlude_zones:
            mid_t = 0.5 * (bn.start_sec + bn.end_sec)
            if any(zs <= mid_t <= ze for zs, ze in interlude_zones):
                continue
        filtered.append(
            BoundNote(
                pitch_midi=bn.pitch_midi,
                start_sec=bn.start_sec,
                end_sec=bn.end_sec,
                lyric=bn.lyric,
                tie_to_next=bn.tie_to_next,
                slur_group_id=bn.slur_group_id,
                is_phrase_start=bn.is_phrase_start,
            )
        )

    # 合并人声颤音导致的同音高无缝切碎音符（仅当后一碎片无新歌词时合并）
    merged: List[BoundNote] = []
    for bn in filtered:
        if (
            merged
            and bn.lyric is None
            and bn.pitch_midi == merged[-1].pitch_midi
            and (bn.start_sec - merged[-1].end_sec) <= 0.055
        ):
            merged[-1].end_sec = bn.end_sec
            merged[-1].tie_to_next = bn.tie_to_next
            if merged[-1].slur_group_id is None:
                merged[-1].slur_group_id = bn.slur_group_id
        else:
            merged.append(bn)

    return merged


def _load_vocal_f0_midi(vocals_path: Optional[Path]) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """读取或缓存人声基频（MIDI），供漏检音节补音高。"""
    if vocals_path is None or not Path(vocals_path).exists():
        return None
    vocals_path = Path(vocals_path)
    cache_path = vocals_path.with_name("vocal_f0_midi.npz")
    if cache_path.exists() and cache_path.stat().st_mtime >= vocals_path.stat().st_mtime:
        try:
            data = np.load(cache_path)
            return data["times"], data["midi"]
        except Exception:
            pass
    try:
        import librosa

        y, sr = librosa.load(str(vocals_path), sr=22050, mono=True)
        if y.size < sr:
            return None
        f0, _, _ = librosa.pyin(
            y,
            fmin=float(librosa.note_to_hz("C3")),
            fmax=float(librosa.note_to_hz("C6")),
            sr=sr,
            hop_length=512,
        )
        times = librosa.times_like(f0, sr=sr, hop_length=512)
        midi = np.full(len(f0), np.nan, dtype=np.float64)
        good = np.isfinite(f0)
        midi[good] = librosa.hz_to_midi(f0[good])
        np.savez(cache_path, times=times, midi=midi)
        return times, midi
    except Exception:
        return None


def _pitch_from_f0(
    f0_track: Optional[Tuple[np.ndarray, np.ndarray]],
    t0: float,
    t1: float,
) -> Optional[int]:
    if f0_track is None:
        return None
    times, midi = f0_track
    if t1 <= t0:
        t1 = t0 + 0.08
    mask = (times >= t0) & (times <= t1) & np.isfinite(midi)
    if int(np.sum(mask)) < 2:
        return None
    return int(np.clip(int(round(float(np.median(midi[mask])))), 48, 84))


def _voiced_fraction(
    f0_track: Optional[Tuple[np.ndarray, np.ndarray]],
    t0: float,
    t1: float,
) -> float:
    """一段时间内人声基频仍在响的比例。用来区分拖腔和真换气。"""
    if f0_track is None or t1 <= t0 + 0.03:
        return 0.0
    times, midi = f0_track
    mask = (times >= t0) & (times <= t1)
    n = int(np.sum(mask))
    if n < 2:
        return 0.0
    return float(np.mean(np.isfinite(midi[mask])))


def _realize_syllable_durations(
    notes: Sequence[BoundNote],
    f0_track: Optional[Tuple[np.ndarray, np.ndarray]],
) -> List[BoundNote]:
    """
    每个字占到下一个字开始。
    转录把元音切成很多一百毫秒左右的碎片，直接画谱会变成一墙十六分音符。
    字与字之间的气口、以及句首换气，仍然留成休止。
    音高真正换了并且站住的，才收成一条连音。
    """
    ordered = sorted(notes, key=lambda n: (n.start_sec, 0 if n.lyric else 1))
    lyric_notes = [n for n in ordered if n.lyric]
    if not lyric_notes:
        return list(ordered)

    out: List[BoundNote] = []
    slur_id = 1
    for i, syl in enumerate(lyric_notes):
        start = float(syl.start_sec)
        natural_end = float(syl.end_sec)
        end = natural_end
        if i + 1 < len(lyric_notes):
            nxt = lyric_notes[i + 1]
            gap = float(nxt.start_sec) - natural_end
            phrase_breath = bool(nxt.is_phrase_start) and gap > 0.18
            if phrase_breath:
                end = natural_end
            elif gap <= 0.36 or _voiced_fraction(f0_track, natural_end, float(nxt.start_sec)) >= 0.38:
                end = float(nxt.start_sec)
            else:
                end = natural_end
            if end > float(nxt.start_sec):
                end = float(nxt.start_sec)
        if end < start + 0.06:
            end = start + 0.06

        change_at: Optional[float] = None
        change_pitch: Optional[int] = None
        best_len = 0.0
        for n in ordered:
            if n is syl or n.lyric:
                continue
            if abs(int(n.pitch_midi) - int(syl.pitch_midi)) < 2:
                continue
            a = max(float(n.start_sec), start + 0.08)
            b = min(float(n.end_sec), end)
            span = b - a
            if span >= 0.13 and span > best_len and (end - a) >= 0.10 and a - start >= 0.10:
                best_len = span
                change_at = a
                change_pitch = int(n.pitch_midi)

        if change_at is None or change_pitch is None:
            out.append(
                BoundNote(
                    pitch_midi=int(syl.pitch_midi),
                    start_sec=start,
                    end_sec=end,
                    lyric=syl.lyric,
                    is_phrase_start=bool(syl.is_phrase_start),
                )
            )
            continue

        sid = slur_id
        slur_id += 1
        out.append(
            BoundNote(
                pitch_midi=int(syl.pitch_midi),
                start_sec=start,
                end_sec=change_at,
                lyric=syl.lyric,
                slur_group_id=sid,
                is_phrase_start=bool(syl.is_phrase_start),
            )
        )
        out.append(
            BoundNote(
                pitch_midi=change_pitch,
                start_sec=change_at,
                end_sec=end,
                slur_group_id=sid,
            )
        )
    return out


def _insert_bound(bound: List[BoundNote], note: BoundNote) -> int:
    idx = 0
    while idx < len(bound) and bound[idx].start_sec <= note.start_sec:
        idx += 1
    if idx > 0 and bound[idx - 1].end_sec > note.start_sec:
        bound[idx - 1].end_sec = note.start_sec
    if idx < len(bound) and note.end_sec > bound[idx].start_sec:
        note.end_sec = bound[idx].start_sec
    if note.end_sec <= note.start_sec + 0.03:
        return -1
    bound.insert(idx, note)
    return idx


def bind_lyrics_to_notes(
    notes: Sequence[MelodyNote],
    aligned_chars: Sequence[AlignedChar],
    strip_accompaniment: bool = True,
    vocals_path: Optional[Path] = None,
    raw_notes: Optional[Sequence[MelodyNote]] = None,
) -> List[BoundNote]:
    """
    把每个字绑到它自己的音上：
    同音连唱会在字与字之间切开，避免一个长音吞掉后面的字；
    转音只留在下一字开始之前；听得到但没被转录出来的字，用人声基频补一个音。
    """
    bound: List[BoundNote] = [
        BoundNote(
            pitch_midi=n.pitch_midi,
            start_sec=n.start_sec,
            end_sec=n.end_sec,
        )
        for n in notes
    ]
    bound.sort(key=lambda n: (n.start_sec, n.pitch_midi))
    if not aligned_chars:
        return bound

    f0_track = _load_vocal_f0_midi(vocals_path)
    raw_sorted = sorted(raw_notes or [], key=lambda n: n.start_sec)
    next_slur_id = 1

    for m, ch_item in enumerate(aligned_chars):
        c_start = float(ch_item.start_sec)
        c_end = float(ch_item.end_sec)
        has_next = (m + 1) < len(aligned_chars)
        next_start = float(aligned_chars[m + 1].start_sec) if has_next else c_end + 0.55
        limit = next_start - 0.02

        i = 0
        while i < len(bound):
            note = bound[i]
            if note.start_sec < c_start - 0.03 and note.end_sec > c_start + 0.04 and c_start < limit:
                right = BoundNote(
                    pitch_midi=note.pitch_midi,
                    start_sec=c_start,
                    end_sec=note.end_sec,
                    slur_group_id=note.slur_group_id,
                )
                note.end_sec = c_start
                if note.pitch_midi == right.pitch_midi and note.lyric:
                    note.tie_to_next = True
                bound.insert(i + 1, right)
                i += 2
                continue
            i += 1

        matched: List[int] = []
        for idx, note in enumerate(bound):
            if note.start_sec < c_start - 0.09:
                continue
            if note.start_sec >= limit:
                break
            if note.lyric and note.start_sec < c_start - 0.02:
                continue
            if note.start_sec >= c_start - 0.09:
                dist_next = abs(note.start_sec - next_start)
                dist_cur = min(abs(note.start_sec - c_start), abs(note.start_sec - c_end))
                if has_next and dist_next + 0.03 < dist_cur and note.start_sec > c_end:
                    continue
                matched.append(idx)

        if not matched:
            pitch = _pitch_from_f0(f0_track, c_start, min(c_end, limit))
            if pitch is None:
                for raw in raw_sorted:
                    if raw.end_sec > c_start and raw.start_sec < min(c_end, limit):
                        pitch = int(raw.pitch_midi)
                        break
            if pitch is None and bound:
                nearest = min(bound, key=lambda n: abs(n.start_sec - c_start))
                if abs(nearest.start_sec - c_start) < 0.45:
                    pitch = nearest.pitch_midi
            if pitch is None:
                sung = [n for n in bound if n.lyric]
                if sung and 0 <= c_start - sung[-1].end_sec < 3.0:
                    pitch = sung[-1].pitch_midi
            if pitch is None:
                continue
            end_t = min(limit, max(c_end, c_start + 0.11))
            created = BoundNote(
                pitch_midi=pitch,
                start_sec=max(0.0, c_start),
                end_sec=end_t,
                lyric=ch_item.char,
                is_phrase_start=ch_item.is_line_start,
            )
            _insert_bound(bound, created)
            continue

        if ch_item.extra_holds > 0:
            extra = 0
            j = matched[-1] + 1
            while extra < ch_item.extra_holds and j < len(bound) and bound[j].start_sec < limit:
                if not bound[j].lyric:
                    matched.append(j)
                    extra += 1
                j += 1

        first_idx = matched[0]
        last_idx = matched[-1]
        tail = bound[last_idx]
        if tail.end_sec > limit + 0.03 and limit > tail.start_sec + 0.04:
            bound.insert(
                last_idx + 1,
                BoundNote(
                    pitch_midi=tail.pitch_midi,
                    start_sec=limit,
                    end_sec=tail.end_sec,
                ),
            )
            tail.end_sec = limit

        bound[first_idx].lyric = ch_item.char
        bound[first_idx].is_phrase_start = bool(ch_item.is_line_start)

        if last_idx > first_idx:
            changed = any(
                bound[k].pitch_midi != bound[first_idx].pitch_midi
                for k in range(first_idx + 1, last_idx + 1)
            )
            slur_id = None
            if changed:
                slur_id = next_slur_id
                next_slur_id += 1
            for k in range(first_idx, last_idx + 1):
                if k > first_idx:
                    bound[k].lyric = None
                if slur_id is not None:
                    bound[k].slur_group_id = slur_id
                if k < last_idx and bound[k].pitch_midi == bound[k + 1].pitch_midi:
                    bound[k].tie_to_next = True

    bound = [n for n in bound if n.end_sec > n.start_sec + 0.03]
    bound = _realize_syllable_durations(bound, f0_track)
    if strip_accompaniment:
        return clean_vocal_score_notes(bound, aligned_chars)
    return bound


# ==============================================================================
# MusicXML 导出（与简谱 PDF 同步采用紧凑无前奏/尾奏留白时间轴 + 可选作者元数据）
# ==============================================================================

_STANDARD_GRID_TICKS = (16, 12, 8, 6, 4, 3, 2, 1)


def _decompose_ticks(total_ticks: int) -> List[int]:
    parts: List[int] = []
    rem = int(total_ticks)
    while rem > 0:
        for unit in _STANDARD_GRID_TICKS:
            if unit <= rem:
                parts.append(unit)
                rem -= unit
                break
    return parts


def build_musicxml(
    bound_notes: Sequence[BoundNote],
    song_title: str,
    bpm: float,
    key_label: str,
    output_xml_path: Path,
    singer: str = "",
    lyricist: str = "",
    composer: str = "",
    exact_bpm: Optional[float] = None,
    downbeat_offset_sec: float = 0.0,
) -> Path:
    """导出标准 UTF-8 .musicxml（同步剔除无词空白小节，并按需写入可选词曲歌手信息）"""
    from jianpu_pdf import build_compact_quantized_bars
    from music21 import clef, metadata, meter, note, spanner, stream, tempo, tie
    from music21.musicxml.m21ToXml import GeneralObjectExporter

    output_xml_path = Path(output_xml_path)
    output_xml_path.parent.mkdir(parents=True, exist_ok=True)

    bpm_val = max(30, min(240, int(round(float(bpm)))))
    compact_bars = build_compact_quantized_bars(
        bound_notes,
        bpm=bpm_val,
        measure_ticks=16,
        exact_bpm=exact_bpm,
        downbeat_offset_sec=downbeat_offset_sec,
    )

    score = stream.Score()
    md = metadata.Metadata()
    md.title = song_title
    if (composer or "").strip():
        md.composer = composer.strip()
    if (lyricist or "").strip():
        md.lyricist = lyricist.strip()
    if (singer or "").strip():
        md.addContributor(metadata.Contributor(role="performer", name=singer.strip()))
    score.metadata = md

    part = stream.Part()
    part.id = "Vocal"
    part.partName = song_title

    subnote_records: List[Tuple[note.Note, bool]] = []
    slur_buckets: Dict[int, List[note.Note]] = {}

    for m_idx, bar_events in enumerate(compact_bars):
        m_obj = stream.Measure(number=m_idx + 1)
        if m_idx == 0:
            m_obj.append(clef.TrebleClef())
            m_obj.append(parse_key_to_music21(key_label))
            m_obj.append(meter.TimeSignature("4/4"))
            m_obj.append(tempo.MetronomeMark(number=bpm_val))

        for ev in bar_events:
            dur_t = int(ev["dur_ticks"])
            if ev["is_rest"]:
                for sub_ticks in _decompose_ticks(dur_t):
                    m_obj.append(note.Rest(quarterLength=sub_ticks * 0.25))
            else:
                pitch_midi = int(ev["pitch_midi"])
                lyric_str = ev["lyric"]
                tie_after = bool(ev["tie_forward"])
                slur_gid = ev["slur_group_id"]

                pieces = _decompose_ticks(dur_t)
                for p_idx, sub_ticks in enumerate(pieces):
                    n_obj = note.Note(pitch_midi, quarterLength=sub_ticks * 0.25)
                    if p_idx == 0 and lyric_str:
                        n_obj.lyric = str(lyric_str)
                    is_last_piece = p_idx == len(pieces) - 1
                    connect_fwd = (not is_last_piece) or tie_after
                    m_obj.append(n_obj)
                    subnote_records.append((n_obj, connect_fwd))
                    if slur_gid is not None:
                        slur_buckets.setdefault(int(slur_gid), []).append(n_obj)

        part.append(m_obj)

    prev_tied = False
    for n_obj, tie_forward in subnote_records:
        if not prev_tied and tie_forward:
            n_obj.tie = tie.Tie("start")
        elif prev_tied and tie_forward:
            n_obj.tie = tie.Tie("continue")
        elif prev_tied and not tie_forward:
            n_obj.tie = tie.Tie("stop")
        prev_tied = tie_forward

    for _, s_notes in slur_buckets.items():
        if len(s_notes) >= 2:
            distinct_pitches = {n.pitch.midi for n in s_notes}
            if len(distinct_pitches) >= 2:
                part.insert(0, spanner.Slur([s_notes[0], s_notes[-1]]))

    score.append(part)
    xml_bytes = GeneralObjectExporter(score).parse()
    output_xml_path.write_bytes(xml_bytes)
    return output_xml_path


# ==============================================================================
# 顶层批处理与单曲重生成流水线入口
# ==============================================================================

StageCallback = Optional[Callable[[int, str], None]]


@dataclass
class AccompanimentBundle:
    chords_by_bar: List
    guitar_pdf: Optional[Path] = None
    guitar_xml: Optional[Path] = None
    guitar_ensemble_pdf: Optional[Path] = None
    guitar_ensemble_xml: Optional[Path] = None
    piano_pdf: Optional[Path] = None
    piano_xml: Optional[Path] = None
    piano_ensemble_pdf: Optional[Path] = None
    piano_ensemble_xml: Optional[Path] = None
    bass_pdf: Optional[Path] = None
    bass_xml: Optional[Path] = None
    drum_pdf: Optional[Path] = None
    drum_xml: Optional[Path] = None
    lead_pdf: Optional[Path] = None
    lead_xml: Optional[Path] = None
    has_bass: bool = False
    has_drums: bool = False
    has_lead: bool = False


def _generate_optional_accompaniment_outputs(
    bound_notes: Sequence[BoundNote],
    song_name: str,
    safe_name: str,
    mp3_path: Path,
    output_dir: Path,
    bpm: int,
    key_label: str,
    singer: str,
    lyricist: str,
    composer: str,
    enable_guitar: bool,
    enable_piano: bool,
    guitar_play_key: str,
    guitar_style: str,
    piano_notation_mode: str,
    piano_lh_style: str,
    cached_chords_by_bar: Optional[List] = None,
    vocals_path: Optional[Path] = None,
    exact_bpm: Optional[float] = None,
    downbeat_offset_sec: float = 0.0,
    split_ensemble: bool = False,
    cache_song_dir: Optional[Path] = None,
) -> AccompanimentBundle:
    """吉他、钢琴各出独奏和合奏。贝斯、鼓、主奏旋律按歌里实际有的声音附加。"""
    empty = AccompanimentBundle(chords_by_bar=list(cached_chords_by_bar or []))
    if not enable_guitar and not enable_piano:
        return empty

    from accompaniment_pdf import (
        build_guitar_musicxml,
        build_guitar_tab_pdf,
        build_piano_accompaniment_pdf,
        build_piano_musicxml,
    )
    from chord_engine import estimate_song_chords_by_bar
    from jianpu_pdf import build_compact_quantized_bars_with_orig_indices

    compact_bars, active_orig_bars = build_compact_quantized_bars_with_orig_indices(
        bound_notes=bound_notes,
        bpm=bpm,
        measure_ticks=16,
        exact_bpm=exact_bpm,
        downbeat_offset_sec=downbeat_offset_sec,
    )

    if cached_chords_by_bar and len(cached_chords_by_bar) == len(compact_bars):
        chords_by_bar = cached_chords_by_bar
    else:
        chords_by_bar = estimate_song_chords_by_bar(
            mp3_path=mp3_path,
            bpm=bpm,
            key_label=key_label,
            compact_bars=compact_bars,
            active_orig_bars=active_orig_bars,
            vocals_path=vocals_path,
            exact_bpm=exact_bpm,
            downbeat_offset_sec=downbeat_offset_sec,
        )

    guitar_pdf: Optional[Path] = None
    guitar_xml: Optional[Path] = None
    guitar_ensemble_pdf: Optional[Path] = None
    guitar_ensemble_xml: Optional[Path] = None
    piano_pdf: Optional[Path] = None
    piano_xml: Optional[Path] = None
    piano_ensemble_pdf: Optional[Path] = None
    piano_ensemble_xml: Optional[Path] = None
    bass_pdf: Optional[Path] = None
    bass_xml: Optional[Path] = None
    drum_pdf: Optional[Path] = None
    drum_xml: Optional[Path] = None
    lead_pdf: Optional[Path] = None
    lead_xml: Optional[Path] = None
    has_bass = False
    has_drums = False
    has_lead = False

    from chord_engine import build_shared_bass_line, label_score_sections

    bar_lyrics = [
        "".join(str(ev.get("lyric") or "") for ev in bar if not ev.get("is_rest"))
        for bar in compact_bars
    ]
    sections = label_score_sections(bar_lyrics)
    bass_wav = drums_wav = other_wav = None
    if cache_song_dir is not None and Path(mp3_path).exists():
        bass_wav, drums_wav, other_wav = separate_band_stems(mp3_path, Path(cache_song_dir))
    if bass_wav is not None:
        from ensemble_parts import refine_chords_with_bass_stem

        has_bass = refine_chords_with_bass_stem(
            chords_by_bar,
            bass_wav,
            bpm=bpm,
            downbeat_offset_sec=downbeat_offset_sec,
            active_orig_bars=active_orig_bars,
            exact_bpm=exact_bpm,
        )
    shared_bass = build_shared_bass_line(chords_by_bar, sections)

    def _write_guitar(role: str, pdf_path: Path, xml_path: Path) -> None:
        build_guitar_tab_pdf(
            bound_notes=bound_notes,
            song_title=song_name,
            bpm=bpm,
            key_label=key_label,
            output_pdf_path=pdf_path,
            chords_by_bar=chords_by_bar,
            play_key_mode=guitar_play_key,
            guitar_style=guitar_style,
            singer=singer,
            lyricist=lyricist,
            composer=composer,
            exact_bpm=exact_bpm,
            downbeat_offset_sec=downbeat_offset_sec,
            ensemble_role=role,
        )
        build_guitar_musicxml(
            bound_notes=bound_notes,
            song_title=song_name,
            bpm=bpm,
            key_label=key_label,
            output_xml_path=xml_path,
            chords_by_bar=chords_by_bar,
            play_key_mode=guitar_play_key,
            singer=singer,
            lyricist=lyricist,
            composer=composer,
            exact_bpm=exact_bpm,
            downbeat_offset_sec=downbeat_offset_sec,
            ensemble_role=role,
        )

    def _write_piano(role: str, pdf_path: Path, xml_path: Path) -> None:
        build_piano_accompaniment_pdf(
            bound_notes=bound_notes,
            song_title=song_name,
            bpm=bpm,
            key_label=key_label,
            output_pdf_path=pdf_path,
            chords_by_bar=chords_by_bar,
            piano_notation_mode=piano_notation_mode,
            piano_lh_style=piano_lh_style,
            singer=singer,
            lyricist=lyricist,
            composer=composer,
            exact_bpm=exact_bpm,
            downbeat_offset_sec=downbeat_offset_sec,
            ensemble_role=role,
            shared_bass_by_bar=shared_bass,
        )
        build_piano_musicxml(
            bound_notes=bound_notes,
            song_title=song_name,
            bpm=bpm,
            key_label=key_label,
            output_xml_path=xml_path,
            chords_by_bar=chords_by_bar,
            piano_lh_style=piano_lh_style,
            singer=singer,
            lyricist=lyricist,
            composer=composer,
            exact_bpm=exact_bpm,
            downbeat_offset_sec=downbeat_offset_sec,
            ensemble_role=role,
            shared_bass_by_bar=shared_bass,
        )

    if enable_guitar:
        guitar_pdf = output_dir / f"{safe_name}_吉他独奏弹唱谱.pdf"
        guitar_xml = output_dir / f"{safe_name}_吉他独奏弹唱谱.musicxml"
        guitar_ensemble_pdf = output_dir / f"{safe_name}_吉他合奏节奏谱.pdf"
        guitar_ensemble_xml = output_dir / f"{safe_name}_吉他合奏节奏谱.musicxml"
        _write_guitar("solo", guitar_pdf, guitar_xml)
        _write_guitar("rhythm", guitar_ensemble_pdf, guitar_ensemble_xml)

    if enable_piano:
        piano_pdf = output_dir / f"{safe_name}_钢琴独奏弹唱谱.pdf"
        piano_xml = output_dir / f"{safe_name}_钢琴独奏弹唱谱.musicxml"
        piano_ensemble_pdf = output_dir / f"{safe_name}_钢琴合奏伴奏谱.pdf"
        piano_ensemble_xml = output_dir / f"{safe_name}_钢琴合奏伴奏谱.musicxml"
        _write_piano("solo", piano_pdf, piano_xml)
        _write_piano("comp", piano_ensemble_pdf, piano_ensemble_xml)

    if has_bass or drums_wav is not None or other_wav is not None:
        from ensemble_parts import (
            build_bass_scores,
            build_drum_scores,
            build_lead_scores,
            transcribe_drum_grid,
            transcribe_featured_lead,
        )

        if has_bass:
            bass_pdf = output_dir / f"{safe_name}_贝斯分谱.pdf"
            bass_xml = output_dir / f"{safe_name}_贝斯分谱.musicxml"
            build_bass_scores(
                song_title=song_name,
                bpm=bpm,
                key_label=key_label,
                output_pdf_path=bass_pdf,
                output_xml_path=bass_xml,
                chords_by_bar=chords_by_bar,
                shared_bass_by_bar=shared_bass,
                sections=sections,
                singer=singer,
                lyricist=lyricist,
                composer=composer,
            )
        if drums_wav is not None:
            drum_grid = transcribe_drum_grid(
                drums_wav,
                bpm=bpm,
                downbeat_offset_sec=downbeat_offset_sec,
                active_orig_bars=active_orig_bars,
                exact_bpm=exact_bpm,
            )
            if drum_grid is not None:
                has_drums = True
                drum_pdf = output_dir / f"{safe_name}_鼓谱.pdf"
                drum_xml = output_dir / f"{safe_name}_鼓谱.musicxml"
                build_drum_scores(
                    song_title=song_name,
                    bpm=bpm,
                    key_label=key_label,
                    output_pdf_path=drum_pdf,
                    output_xml_path=drum_xml,
                    drum_grid=drum_grid,
                    sections=sections,
                    singer=singer,
                    lyricist=lyricist,
                    composer=composer,
                )
        if other_wav is not None:
            lead_notes = transcribe_featured_lead(other_wav, bpm=bpm, downbeat_offset_sec=downbeat_offset_sec)
            if lead_notes:
                has_lead = True
                lead_pdf = output_dir / f"{safe_name}_主奏旋律分谱.pdf"
                lead_xml = output_dir / f"{safe_name}_主奏旋律分谱.musicxml"
                build_lead_scores(
                    notes=lead_notes,
                    song_title=song_name,
                    bpm=bpm,
                    key_label=key_label,
                    output_pdf_path=lead_pdf,
                    output_xml_path=lead_xml,
                    singer=singer,
                    lyricist=lyricist,
                    composer=composer,
                    exact_bpm=exact_bpm,
                    downbeat_offset_sec=downbeat_offset_sec,
                )

    return AccompanimentBundle(
        chords_by_bar=chords_by_bar,
        guitar_pdf=guitar_pdf,
        guitar_xml=guitar_xml,
        guitar_ensemble_pdf=guitar_ensemble_pdf,
        guitar_ensemble_xml=guitar_ensemble_xml,
        piano_pdf=piano_pdf,
        piano_xml=piano_xml,
        piano_ensemble_pdf=piano_ensemble_pdf,
        piano_ensemble_xml=piano_ensemble_xml,
        bass_pdf=bass_pdf,
        bass_xml=bass_xml,
        drum_pdf=drum_pdf,
        drum_xml=drum_xml,
        lead_pdf=lead_pdf,
        lead_xml=lead_xml,
        has_bass=has_bass,
        has_drums=has_drums,
        has_lead=has_lead,
    )


def process_single_song(
    song_name: str,
    mp3_path: Path,
    lyrics_text: str,
    cache_dir: Path = Path("./cache"),
    output_dir: Path = Path("./output"),
    models_dir: Optional[Path] = None,
    min_note_duration: float = 0.11,
    fix_bpm_range: bool = True,
    whisper_model_name: str = "small",
    singer: str = "",
    lyricist: str = "",
    composer: str = "",
    enable_jianpu: bool = True,
    enable_guitar: bool = False,
    enable_piano: bool = False,
    guitar_play_key: str = "auto",
    guitar_style: str = "auto",
    piano_notation_mode: str = "grand_staff_jianpu",
    piano_lh_style: str = "auto",
    split_ensemble: bool = False,
    stage_callback: StageCallback = None,
) -> SongProcessResult:
    """
    执行单首歌曲完整 4 步流水线：
    1. 分离纯人声 -> 2. 测速定调 -> 3. 歌词时间轴强制对齐 -> 4. 生成带词曲谱 (.pdf + .musicxml)
    """
    mp3_path = Path(mp3_path)
    cache_dir = Path(cache_dir)
    output_dir = Path(output_dir)
    safe_name = sanitize_windows_name(song_name)
    song_cache_dir = cache_dir / safe_name
    song_cache_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    device, _ = get_compute_device()

    if stage_callback:
        stage_callback(1, "1. 分离纯人声 (提取干声并缓存)")
    vocals_path = separate_vocals(
        mp3_path=mp3_path,
        cache_dir=cache_dir,
        song_name=song_name,
        device=device,
        models_dir=models_dir,
    )

    if stage_callback:
        stage_callback(2, "2. 测速定调 (提取 BPM 与主调)")
    bpm, key_label, exact_bpm, downbeat_offset_sec = estimate_bpm_and_key(
        mp3_path=mp3_path,
        vocals_path=vocals_path,
        fix_bpm_range=fix_bpm_range,
    )

    if stage_callback:
        stage_callback(3, f"3. 歌词时间轴强制对齐 (Whisper {whisper_model_name})")
    aligned_chars = align_lyrics(
        vocals_path=vocals_path,
        lyrics_text=lyrics_text,
        whisper_model_name=whisper_model_name,
        device=device,
        cache_song_dir=song_cache_dir,
        use_cache=True,
    )
    exact_bpm = refine_tempo_with_lyrics(exact_bpm, aligned_chars)
    bpm = int(round(exact_bpm))

    selected_labels = (
        (["简谱"] if enable_jianpu else [])
        + (["吉他谱"] if enable_guitar else [])
        + (["钢琴谱"] if enable_piano else [])
    )
    label_str = " / ".join(selected_labels) if selected_labels else "曲谱"
    if stage_callback:
        stage_callback(4, f"4. 生成带词曲谱 ({label_str})")
    mono_notes, raw_notes = transcribe_melody_notes(
        vocals_path=vocals_path,
        min_note_duration=min_note_duration,
        cache_song_dir=song_cache_dir,
    )
    bound_notes = bind_lyrics_to_notes(
        mono_notes,
        aligned_chars,
        strip_accompaniment=True,
        vocals_path=vocals_path,
        raw_notes=raw_notes,
    )

    musicxml_path: Optional[Path] = None
    pdf_path: Optional[Path] = None

    if enable_jianpu:
        from jianpu_pdf import build_jianpu_pdf

        musicxml_path = output_dir / f"{safe_name}.musicxml"
        pdf_path = output_dir / f"{safe_name}.pdf"

        build_musicxml(
            bound_notes=bound_notes,
            song_title=song_name,
            bpm=bpm,
            key_label=key_label,
            output_xml_path=musicxml_path,
            singer=singer,
            lyricist=lyricist,
            composer=composer,
            exact_bpm=exact_bpm,
            downbeat_offset_sec=downbeat_offset_sec,
        )
        build_jianpu_pdf(
            bound_notes=bound_notes,
            song_title=song_name,
            bpm=bpm,
            key_label=key_label,
            output_pdf_path=pdf_path,
            singer=singer,
            lyricist=lyricist,
            composer=composer,
            exact_bpm=exact_bpm,
            downbeat_offset_sec=downbeat_offset_sec,
        )

    acc = _generate_optional_accompaniment_outputs(
        bound_notes=bound_notes,
        song_name=song_name,
        safe_name=safe_name,
        mp3_path=mp3_path,
        output_dir=output_dir,
        bpm=bpm,
        key_label=key_label,
        singer=singer,
        lyricist=lyricist,
        composer=composer,
        enable_guitar=enable_guitar,
        enable_piano=enable_piano,
        guitar_play_key=guitar_play_key,
        guitar_style=guitar_style,
        piano_notation_mode=piano_notation_mode,
        piano_lh_style=piano_lh_style,
        vocals_path=vocals_path,
        exact_bpm=exact_bpm,
        downbeat_offset_sec=downbeat_offset_sec,
        split_ensemble=split_ensemble,
        cache_song_dir=song_cache_dir,
    )

    return SongProcessResult(
        song_name=song_name,
        mp3_path=mp3_path,
        vocals_path=vocals_path,
        pdf_path=pdf_path,
        musicxml_path=musicxml_path,
        cache_song_dir=song_cache_dir,
        bpm=bpm,
        key_label=key_label,
        note_count=len(bound_notes),
        lyric_char_count=len(aligned_chars),
        lyrics_text=lyrics_text,
        whisper_model=whisper_model_name,
        min_note_duration=min_note_duration,
        aligned_chars=aligned_chars,
        raw_notes=raw_notes,
        singer=(singer or "").strip(),
        lyricist=(lyricist or "").strip(),
        composer=(composer or "").strip(),
        output_dir=output_dir,
        enable_jianpu=enable_jianpu,
        enable_guitar=enable_guitar,
        enable_piano=enable_piano,
        guitar_play_key=guitar_play_key,
        guitar_style=guitar_style,
        piano_notation_mode=piano_notation_mode,
        piano_lh_style=piano_lh_style,
        split_ensemble=bool(enable_guitar or enable_piano),
        guitar_pdf_path=acc.guitar_pdf,
        guitar_xml_path=acc.guitar_xml,
        piano_pdf_path=acc.piano_pdf,
        piano_xml_path=acc.piano_xml,
        chords_by_bar=acc.chords_by_bar,
        exact_bpm=exact_bpm,
        downbeat_offset_sec=downbeat_offset_sec,
        guitar_ensemble_pdf_path=acc.guitar_ensemble_pdf,
        guitar_ensemble_xml_path=acc.guitar_ensemble_xml,
        piano_ensemble_pdf_path=acc.piano_ensemble_pdf,
        piano_ensemble_xml_path=acc.piano_ensemble_xml,
        bass_pdf_path=acc.bass_pdf,
        bass_xml_path=acc.bass_xml,
        drum_pdf_path=acc.drum_pdf,
        drum_xml_path=acc.drum_xml,
        lead_pdf_path=acc.lead_pdf,
        lead_xml_path=acc.lead_xml,
        has_bass=acc.has_bass,
        has_drums=acc.has_drums,
        has_lead=acc.has_lead,
    )


def regenerate_song_musicxml(
    prev_result: SongProcessResult,
    new_bpm: Optional[int] = None,
    new_key_label: Optional[str] = None,
    new_lyrics_text: Optional[str] = None,
    min_note_duration: Optional[float] = None,
    new_singer: Optional[str] = None,
    new_lyricist: Optional[str] = None,
    new_composer: Optional[str] = None,
    enable_jianpu: Optional[bool] = None,
    enable_guitar: Optional[bool] = None,
    enable_piano: Optional[bool] = None,
    guitar_play_key: Optional[str] = None,
    guitar_style: Optional[str] = None,
    piano_notation_mode: Optional[str] = None,
    piano_lh_style: Optional[str] = None,
    split_ensemble: Optional[bool] = None,
) -> SongProcessResult:
    """
    单曲快速重生成（支持修改 BPM/调性、歌手/词曲作者，或自由勾选/取消简谱、吉他谱、钢琴谱）：
    毫秒~秒级同步刷新 .pdf 与 .musicxml。
    """
    bpm = int(round(float(new_bpm))) if new_bpm is not None else prev_result.bpm
    bpm = max(30, min(240, bpm))
    stored_exact = float(getattr(prev_result, "exact_bpm", 0.0) or 0.0)
    downbeat_offset_sec = float(getattr(prev_result, "downbeat_offset_sec", 0.0) or 0.0)
    if new_bpm is not None and int(round(float(new_bpm))) != int(prev_result.bpm):
        exact_bpm = float(bpm)
    else:
        exact_bpm = stored_exact if 40.0 <= stored_exact <= 200.0 else float(bpm)
    if new_bpm is None or int(round(float(new_bpm))) == int(prev_result.bpm):
        exact_bpm = refine_tempo_with_lyrics(exact_bpm, prev_result.aligned_chars)
        bpm = int(round(exact_bpm))
    key_label = new_key_label if new_key_label else prev_result.key_label
    min_dur = (
        float(min_note_duration)
        if min_note_duration is not None
        else prev_result.min_note_duration
    )
    lyrics_text = (
        new_lyrics_text if new_lyrics_text is not None else prev_result.lyrics_text
    )
    singer = (
        new_singer.strip() if new_singer is not None else prev_result.singer
    )
    lyricist = (
        new_lyricist.strip() if new_lyricist is not None else prev_result.lyricist
    )
    composer = (
        new_composer.strip() if new_composer is not None else prev_result.composer
    )
    en_jianpu = prev_result.enable_jianpu if enable_jianpu is None else bool(enable_jianpu)
    en_guitar = prev_result.enable_guitar if enable_guitar is None else bool(enable_guitar)
    en_piano = prev_result.enable_piano if enable_piano is None else bool(enable_piano)
    g_key = guitar_play_key if guitar_play_key is not None else prev_result.guitar_play_key
    g_style = guitar_style if guitar_style is not None else prev_result.guitar_style
    p_mode = piano_notation_mode if piano_notation_mode is not None else prev_result.piano_notation_mode
    p_style = piano_lh_style if piano_lh_style is not None else prev_result.piano_lh_style
    split_on = (
        bool(getattr(prev_result, "split_ensemble", False))
        if split_ensemble is None
        else bool(split_ensemble)
    )

    if new_lyrics_text is not None and new_lyrics_text != prev_result.lyrics_text:
        aligned_chars = reconcile_lyrics_with_cached_alignment(
            edited_lyrics_text=lyrics_text,
            cached_aligned_chars=prev_result.aligned_chars,
            vocals_path=prev_result.vocals_path,
            whisper_model_name=prev_result.whisper_model,
            cache_song_dir=prev_result.cache_song_dir,
        )
    else:
        aligned_chars = prev_result.aligned_chars

    raw_notes = prev_result.raw_notes
    if not raw_notes:
        _, raw_notes = transcribe_melody_notes(
            vocals_path=prev_result.vocals_path,
            min_note_duration=min_dur,
            cache_song_dir=prev_result.cache_song_dir,
        )

    mono_notes = filter_monophonic_melody(raw_notes, min_note_duration=min_dur)
    bound_notes = bind_lyrics_to_notes(
        mono_notes,
        aligned_chars,
        strip_accompaniment=True,
        vocals_path=prev_result.vocals_path,
        raw_notes=raw_notes,
    )

    safe_name = sanitize_windows_name(prev_result.song_name)
    out_dir = prev_result.output_dir
    for cand_p in (prev_result.pdf_path, prev_result.guitar_pdf_path, prev_result.piano_pdf_path):
        if cand_p is not None:
            out_dir = cand_p.parent
            break
    out_dir.mkdir(parents=True, exist_ok=True)

    pdf_path: Optional[Path] = None
    musicxml_path: Optional[Path] = None
    if en_jianpu:
        from jianpu_pdf import build_jianpu_pdf

        pdf_path = prev_result.pdf_path or (out_dir / f"{safe_name}.pdf")
        musicxml_path = prev_result.musicxml_path or (out_dir / f"{safe_name}.musicxml")
        build_musicxml(
            bound_notes=bound_notes,
            song_title=prev_result.song_name,
            bpm=bpm,
            key_label=key_label,
            output_xml_path=musicxml_path,
            singer=singer,
            lyricist=lyricist,
            composer=composer,
            exact_bpm=exact_bpm,
            downbeat_offset_sec=downbeat_offset_sec,
        )
        build_jianpu_pdf(
            bound_notes=bound_notes,
            song_title=prev_result.song_name,
            bpm=bpm,
            key_label=key_label,
            output_pdf_path=pdf_path,
            singer=singer,
            lyricist=lyricist,
            composer=composer,
            exact_bpm=exact_bpm,
            downbeat_offset_sec=downbeat_offset_sec,
        )

    reuse_chords = (
        prev_result.chords_by_bar
        if (
            bpm == prev_result.bpm
            and key_label == prev_result.key_label
            and min_dur == prev_result.min_note_duration
            and lyrics_text == prev_result.lyrics_text
        )
        else None
    )

    acc = _generate_optional_accompaniment_outputs(
        bound_notes=bound_notes,
        song_name=prev_result.song_name,
        safe_name=safe_name,
        mp3_path=prev_result.mp3_path,
        output_dir=out_dir,
        bpm=bpm,
        key_label=key_label,
        singer=singer,
        lyricist=lyricist,
        composer=composer,
        enable_guitar=en_guitar,
        enable_piano=en_piano,
        guitar_play_key=g_key,
        guitar_style=g_style,
        piano_notation_mode=p_mode,
        piano_lh_style=p_style,
        cached_chords_by_bar=reuse_chords,
        split_ensemble=split_on,
        vocals_path=prev_result.vocals_path,
        exact_bpm=exact_bpm,
        downbeat_offset_sec=downbeat_offset_sec,
        cache_song_dir=prev_result.cache_song_dir,
    )

    return SongProcessResult(
        song_name=prev_result.song_name,
        mp3_path=prev_result.mp3_path,
        vocals_path=prev_result.vocals_path,
        pdf_path=pdf_path,
        musicxml_path=musicxml_path,
        cache_song_dir=prev_result.cache_song_dir,
        bpm=bpm,
        key_label=key_label,
        note_count=len(bound_notes),
        lyric_char_count=len(aligned_chars),
        lyrics_text=lyrics_text,
        whisper_model=prev_result.whisper_model,
        min_note_duration=min_dur,
        aligned_chars=aligned_chars,
        raw_notes=raw_notes,
        singer=singer,
        lyricist=lyricist,
        composer=composer,
        output_dir=out_dir,
        enable_jianpu=en_jianpu,
        enable_guitar=en_guitar,
        enable_piano=en_piano,
        guitar_play_key=g_key,
        guitar_style=g_style,
        piano_notation_mode=p_mode,
        piano_lh_style=p_style,
        split_ensemble=bool(en_guitar or en_piano),
        guitar_pdf_path=acc.guitar_pdf,
        guitar_xml_path=acc.guitar_xml,
        piano_pdf_path=acc.piano_pdf,
        piano_xml_path=acc.piano_xml,
        chords_by_bar=acc.chords_by_bar,
        exact_bpm=exact_bpm,
        downbeat_offset_sec=downbeat_offset_sec,
        guitar_ensemble_pdf_path=acc.guitar_ensemble_pdf,
        guitar_ensemble_xml_path=acc.guitar_ensemble_xml,
        piano_ensemble_pdf_path=acc.piano_ensemble_pdf,
        piano_ensemble_xml_path=acc.piano_ensemble_xml,
        bass_pdf_path=acc.bass_pdf,
        bass_xml_path=acc.bass_xml,
        drum_pdf_path=acc.drum_pdf,
        drum_xml_path=acc.drum_xml,
        lead_pdf_path=acc.lead_pdf,
        lead_xml_path=acc.lead_xml,
        has_bass=acc.has_bass,
        has_drums=acc.has_drums,
        has_lead=acc.has_lead,
    )
