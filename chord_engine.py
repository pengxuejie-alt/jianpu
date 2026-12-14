# -*- coding: utf-8 -*-
"""
chord_engine.py
纯本地开源伴奏和弦自动识别、吉他变调夹 (Capo) 智能选调、吉他六线谱指法库与钢琴左手伴奏编配引擎
（基于 librosa 双频段 CQT 色度特征 + 调内自然音级先验 + 人声旋律协和度 + Viterbi 动态规划平滑，零额外编译依赖）
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


# ==============================================================================
# 乐理基础常量与和弦数据结构
# ==============================================================================

PITCH_NAMES_SHARP = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
PITCH_NAMES_FLAT = ["C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B"]

_NOTE_TO_PC: Dict[str, int] = {
    "C": 0, "C#": 1, "DB": 1, "D": 2, "D#": 3, "EB": 3, "E": 4,
    "F": 5, "F#": 6, "GB": 6, "G": 7, "G#": 8, "AB": 8, "A": 9,
    "A#": 10, "BB": 10, "B": 11,
}

# 和弦性质对应的半音音程与权重 (根音, 三/四音, 五音, 七音)
CHORD_QUALITIES: Dict[str, List[Tuple[int, float]]] = {
    "": [(0, 1.05), (4, 0.88), (7, 0.92)],                   # 大三和弦 C
    "m": [(0, 1.05), (3, 0.88), (7, 0.92)],                  # 小三和弦 Cm
    "7": [(0, 1.00), (4, 0.82), (7, 0.85), (10, 0.68)],      # 属七和弦 G7
    "m7": [(0, 1.00), (3, 0.82), (7, 0.85), (10, 0.65)],     # 小七和弦 Am7
    "maj7": [(0, 1.00), (4, 0.82), (7, 0.85), (11, 0.64)],   # 大七和弦 Fmaj7
    "sus4": [(0, 1.02), (5, 0.86), (7, 0.90)],               # 挂四和弦 Gsus4
}


@dataclass
class ChordEvent:
    """小节内的单个和弦事件（支持整小节 1 个和弦，或前2拍/后2拍双和弦）"""
    in_bar_beat: int     # 0 (第一拍) 或 2 (第三拍)
    dur_beats: int       # 4 (整小节) 或 2 (半小节)
    root_pc: int         # 0..11 (原调实际音高 Pitch Class)
    quality: str         # '', 'm', '7', 'm7', 'maj7', 'sus4'
    bass_pc: Optional[int] = None  # 与根音不同时写成转位，如 Bb/F
    bass_midi: Optional[int] = None  # 贝斯轨听写到的具体音高；合奏各声部共用

    def format_symbol(self, semitone_shift: int = 0, prefer_flats: bool = False) -> str:
        pc = (self.root_pc + semitone_shift) % 12
        names = PITCH_NAMES_FLAT if prefer_flats else PITCH_NAMES_SHARP
        symbol = f"{names[pc]}{self.quality}"
        bass_pc = getattr(self, "bass_pc", None)
        if bass_pc is None:
            return symbol
        bpc = (int(bass_pc) + semitone_shift) % 12
        if bpc == pc:
            return symbol
        return f"{symbol}/{names[bpc]}"

    def chord_pcs(self, semitone_shift: int = 0) -> List[int]:
        base = (self.root_pc + semitone_shift) % 12
        intervals = CHORD_QUALITIES.get(self.quality, CHORD_QUALITIES[""])
        return [(base + semi) % 12 for semi, _ in intervals]


def parse_key_tonic_pc(key_label: str) -> Tuple[int, bool, bool]:
    """
    从调性标签（如 '1=Eb (bE大调)' 或 '1=C (A小调)'）解析：
    返回: (do_pc, is_minor, prefer_flats)
    其中 do_pc 始终对应大调主音 1=Do 的音高类（关系小调 6=La 为 (do_pc + 9) % 12）。
    """
    text = (key_label or "1=C").strip()
    is_minor = "小调" in text
    m = re.search(r"1\s*=\s*([#b]?)([A-Ga-g])([#b\-]?)", text)
    if m:
        acc = m.group(1) or m.group(3).replace("-", "b")
        letter = m.group(2).upper()
        norm = f"{letter}{acc}".upper()
        do_pc = _NOTE_TO_PC.get(norm, 0)
        prefer_flats = acc == "b" or norm in {"F", "BB", "EB", "AB", "DB", "GB"}
    else:
        do_pc = 0
        prefer_flats = False
    return do_pc, is_minor, prefer_flats


# ==============================================================================
# 双频段 CQT + 调性先验 + Viterbi HMM 自动扒和弦
# ==============================================================================

def _build_chord_candidates() -> Tuple[List[Tuple[int, str]], np.ndarray]:
    """构建 72 个候选和弦模板矩阵 (72 x 12)"""
    candidates: List[Tuple[int, str]] = []
    templates: List[np.ndarray] = []

    for root in range(12):
        for qual, intervals in CHORD_QUALITIES.items():
            vec = np.zeros(12, dtype=np.float64)
            for semi, w in intervals:
                vec[(root + semi) % 12] = w
            norm = np.linalg.norm(vec)
            if norm > 0:
                vec = vec / norm
            candidates.append((root, qual))
            templates.append(vec)

    return candidates, np.vstack(templates)


_CANDIDATES, _TEMPLATE_MATRIX = _build_chord_candidates()


def _diatonic_prior_vector(do_pc: int, is_minor: bool) -> np.ndarray:
    """
    构建流行音乐调内自然和弦先验分值：
    大调常用核心和弦：I, ii(m/m7), iii(m/m7), IV(maj/maj7), V(maj/7/sus4), vi(m/m7)
    及常见离调副属和弦：III7 (如 E7 in C), II7, bVII
    """
    priors = np.zeros(len(_CANDIDATES), dtype=np.float64)

    diatonic_good: Dict[Tuple[int, str], float] = {
        ((do_pc + 0) % 12, ""): 0.16,
        ((do_pc + 0) % 12, "maj7"): 0.08,
        ((do_pc + 0) % 12, "sus4"): 0.05,
        ((do_pc + 2) % 12, "m"): 0.14,
        ((do_pc + 2) % 12, "m7"): 0.11,
        ((do_pc + 4) % 12, "m"): 0.13,
        ((do_pc + 4) % 12, "m7"): 0.09,
        ((do_pc + 4) % 12, ""): 0.05,      # III 大三/副属和弦 (小调极常见)
        ((do_pc + 4) % 12, "7"): 0.07,     # V/vi
        ((do_pc + 5) % 12, ""): 0.16,
        ((do_pc + 5) % 12, "maj7"): 0.10,
        ((do_pc + 5) % 12, "m"): 0.04,     # 四级小借用和弦
        ((do_pc + 7) % 12, ""): 0.16,
        ((do_pc + 7) % 12, "7"): 0.12,
        ((do_pc + 7) % 12, "sus4"): 0.08,
        ((do_pc + 9) % 12, "m"): 0.17 if is_minor else 0.15,
        ((do_pc + 9) % 12, "m7"): 0.11,
    }

    for idx, (r_pc, qual) in enumerate(_CANDIDATES):
        priors[idx] = diatonic_good.get((r_pc, qual), -0.04)
        # 对扩展七/挂留和弦施加微弱复杂度惩罚，仅在声学特征显著时才选用七和弦，保证弹唱谱干净易弹
        if qual in ("7", "m7", "maj7", "sus4"):
            priors[idx] -= 0.035

    return priors


def estimate_song_chords_by_bar(
    mp3_path: Path,
    bpm: float,
    key_label: str,
    compact_bars: Sequence[Sequence[Dict[str, object]]],
    active_orig_bars: Optional[Sequence[int]] = None,
    vocals_path: Optional[Path] = None,
    exact_bpm: Optional[float] = None,
    downbeat_offset_sec: float = 0.0,
) -> List[List[ChordEvent]]:
    """
    针对紧凑小节列表 `compact_bars` 中的每一个小节（按每 2 拍为一个半小节窗口），
    从原曲音频提取低音+中频双频段谐波 CQT 色度，结合人声旋律音高与 Viterbi 平滑识别和弦。
    返回与 `compact_bars` 等长的 `List[List[ChordEvent]]`。
    """
    import librosa

    n_bars = len(compact_bars)
    if n_bars == 0:
        return []

    do_pc, is_minor, _ = parse_key_tonic_pc(key_label)
    default_root = (do_pc + 9) % 12 if is_minor else do_pc
    default_qual = "m" if is_minor else ""

    mp3_path = Path(mp3_path)
    if not mp3_path.exists():
        return [
            [ChordEvent(in_bar_beat=0, dur_beats=4, root_pc=default_root, quality=default_qual)]
            for _ in range(n_bars)
        ]

    y, sr = librosa.load(str(mp3_path), sr=22050, mono=True)
    if vocals_path is not None and Path(vocals_path).exists():
        try:
            y_voc, _ = librosa.load(str(vocals_path), sr=sr, mono=True)
            n = min(len(y), len(y_voc))
            if n > sr:
                denom = float(np.dot(y_voc[:n], y_voc[:n])) + 1e-8
                alpha = float(np.clip(np.dot(y[:n], y_voc[:n]) / denom, 0.45, 1.15))
                y = y.copy()
                y[:n] = y[:n] - alpha * y_voc[:n]
        except Exception:
            pass
    if y.size < sr:
        return [
            [ChordEvent(in_bar_beat=0, dur_beats=4, root_pc=default_root, quality=default_qual)]
            for _ in range(n_bars)
        ]

    y_harm = librosa.effects.harmonic(y, margin=2.5)
    hop_length = 512

    # 低音区 C1..C3 重点捕捉贝斯/左手根音；中频区 C3..C6 捕捉和弦三音/五音/七音色彩
    chroma_bass = librosa.feature.chroma_cqt(
        y=y_harm,
        sr=sr,
        hop_length=hop_length,
        fmin=float(librosa.note_to_hz("C1")),
        n_octaves=2,
    )
    chroma_mid = librosa.feature.chroma_cqt(
        y=y_harm,
        sr=sr,
        hop_length=hop_length,
        fmin=float(librosa.note_to_hz("C3")),
        n_octaves=3,
    )
    n_frames = min(chroma_bass.shape[1], chroma_mid.shape[1])
    chroma_combined = 0.44 * chroma_bass[:, :n_frames] + 0.56 * chroma_mid[:, :n_frames]
    bass_only = chroma_bass[:, :n_frames]

    eff_bpm = float(exact_bpm) if exact_bpm and 25.0 <= float(exact_bpm) <= 240.0 else float(bpm)
    sec_per_beat = 60.0 / float(max(30.0, min(240.0, eff_bpm)))
    if active_orig_bars is None or len(active_orig_bars) != n_bars:
        active_orig_bars = list(range(n_bars))

    prior_vec = _diatonic_prior_vector(do_pc, is_minor)
    num_cands = len(_CANDIDATES)
    half_steps = n_bars * 2  # 每小节划分为前半小节(拍 0..2) 与后半小节(拍 2..4)
    obs_scores = np.zeros((half_steps, num_cands), dtype=np.float64)
    half_bass: List[np.ndarray] = [np.zeros(12, dtype=np.float64) for _ in range(half_steps)]

    for b_pos in range(n_bars):
        orig_bar = int(active_orig_bars[b_pos])
        bar_events = compact_bars[b_pos]

        for h_idx in (0, 1):
            step_idx = b_pos * 2 + h_idx
            t_start = float(downbeat_offset_sec) + (orig_bar * 4.0 + h_idx * 2.0) * sec_per_beat
            t_end = t_start + 2.0 * sec_per_beat

            f0 = max(0, min(n_frames - 1, int(round(t_start * sr / hop_length))))
            f1 = max(f0 + 1, min(n_frames, int(round(t_end * sr / hop_length))))

            seg_vec = np.mean(chroma_combined[:, f0:f1], axis=1)
            seg_norm = np.linalg.norm(seg_vec)
            if seg_norm > 1e-6:
                seg_vec = seg_vec / seg_norm

            bass_vec = np.mean(bass_only[:, f0:f1], axis=1)
            b_norm = np.linalg.norm(bass_vec)
            if b_norm > 1e-6:
                bass_vec = bass_vec / b_norm

            # 统计该半小节内的人声旋律音高权重（辅助消除伴奏模糊时的和弦歧义）
            mel_vec = np.zeros(12, dtype=np.float64)
            tick_lo = h_idx * 8
            tick_hi = tick_lo + 8
            for ev in bar_events:
                if ev.get("is_rest"):
                    continue
                ev_st = int(ev["in_bar_start"])
                ev_ed = ev_st + int(ev["dur_ticks"])
                overlap = max(0, min(tick_hi, ev_ed) - max(tick_lo, ev_st))
                if overlap > 0:
                    mel_vec[int(ev["pitch_midi"]) % 12] += float(overlap)
            m_norm = np.linalg.norm(mel_vec)
            if m_norm > 1e-6:
                mel_vec = mel_vec / m_norm

            half_bass[step_idx] = bass_vec.copy()
            sim = _TEMPLATE_MATRIX @ seg_vec
            mel_sim = _TEMPLATE_MATRIX @ mel_vec
            root_pcs = np.array([c[0] for c in _CANDIDATES], dtype=np.int32)
            bass_bonus = 0.14 * bass_vec[root_pcs]

            obs_scores[step_idx] = sim + bass_bonus + 0.09 * mel_sim + prior_vec

    # Viterbi 动态规划：鼓励小节内稳定保持同一和弦，仅在后半小节和声明显变化时才切分双和弦
    dp = np.zeros((half_steps, num_cands), dtype=np.float64)
    backptr = np.zeros((half_steps, num_cands), dtype=np.int32)
    dp[0] = obs_scores[0]

    for t in range(1, half_steps):
        same_bar = (t % 2) == 1
        # 小节内部换和弦门槛高于跨小节换和弦门槛，使谱面整洁自然
        stay_bonus = 0.18 if same_bar else 0.07

        best_prev_idx = int(np.argmax(dp[t - 1]))
        best_prev_val = dp[t - 1, best_prev_idx]

        for c_idx in range(num_cands):
            val_stay = dp[t - 1, c_idx] + stay_bonus
            val_switch = best_prev_val
            if val_stay >= val_switch:
                dp[t, c_idx] = val_stay + obs_scores[t, c_idx]
                backptr[t, c_idx] = c_idx
            else:
                dp[t, c_idx] = val_switch + obs_scores[t, c_idx]
                backptr[t, c_idx] = best_prev_idx

    path_indices = [0] * half_steps
    path_indices[-1] = int(np.argmax(dp[-1]))
    for t in range(half_steps - 1, 0, -1):
        path_indices[t - 1] = int(backptr[t, path_indices[t]])

    def _pick_bass_pc(root: int, qual: str, bass_vec: np.ndarray) -> int:
        """低音明显落在和弦音而不是根音时，记成转位。"""
        root = int(root) % 12
        tones = [(root + semi) % 12 for semi, _ in CHORD_QUALITIES.get(qual, CHORD_QUALITIES[""])]
        root_e = float(bass_vec[root]) if bass_vec.shape[0] == 12 else 0.0
        best_pc = root
        best_e = root_e
        for pc in tones:
            energy = float(bass_vec[pc])
            if pc != root and energy > best_e * 1.28 and energy > root_e + 0.08:
                best_pc = pc
                best_e = energy
        return best_pc

    chords_by_bar: List[List[ChordEvent]] = []
    for b_pos in range(n_bars):
        c1_root, c1_qual = _CANDIDATES[path_indices[b_pos * 2]]
        c2_root, c2_qual = _CANDIDATES[path_indices[b_pos * 2 + 1]]
        b1 = _pick_bass_pc(c1_root, c1_qual, half_bass[b_pos * 2])
        b2 = _pick_bass_pc(c2_root, c2_qual, half_bass[b_pos * 2 + 1])
        if c1_root == c2_root and c1_qual == c2_qual and b1 == b2:
            chords_by_bar.append(
                [ChordEvent(in_bar_beat=0, dur_beats=4, root_pc=c1_root, quality=c1_qual, bass_pc=b1)]
            )
        else:
            chords_by_bar.append(
                [
                    ChordEvent(in_bar_beat=0, dur_beats=2, root_pc=c1_root, quality=c1_qual, bass_pc=b1),
                    ChordEvent(in_bar_beat=2, dur_beats=2, root_pc=c2_root, quality=c2_qual, bass_pc=b2),
                ]
            )

    return chords_by_bar


def classify_bar_sections(bar_lyrics: Sequence[str]) -> List[str]:
    """反复出现的四小节歌词标成副歌，其余标成主歌。"""
    n = len(bar_lyrics)
    roles = ["verse"] * n
    if n < 8:
        return roles
    seen: Dict[str, int] = {}
    for i in range(0, n - 3):
        chunk = [bar_lyrics[i + k] for k in range(4)]
        if len("".join(chunk)) < 4:
            continue
        key = "|".join(chunk)
        prev = seen.get(key)
        if prev is not None and i >= prev + 4:
            for k in range(prev, prev + 4):
                roles[k] = "chorus"
            for k in range(i, i + 4):
                roles[k] = "chorus"
        else:
            seen.setdefault(key, i)
    return roles


def label_score_sections(bar_lyrics: Sequence[str]) -> List[str]:
    """前奏、间奏、主歌、副歌。空小节在人声进来前是前奏，中间连续两小节以上是间奏。"""
    roles = classify_bar_sections(bar_lyrics)
    empty = [not (text or "").strip() for text in bar_lyrics]
    i = 0
    n = len(roles)
    while i < n and empty[i]:
        roles[i] = "intro"
        i += 1
    while i < n:
        if not empty[i]:
            i += 1
            continue
        j = i
        while j < n and empty[j]:
            j += 1
        if j - i >= 2:
            for k in range(i, j):
                roles[k] = "break"
        i = j
    return roles


def section_caption(section: str) -> str:
    return {"intro": "前奏", "chorus": "副歌", "break": "间奏"}.get(section, "主歌")


# ==============================================================================
# 吉他智能变调夹 (Capo) 选调与全调标准六线和弦指法字典
# ==============================================================================

@dataclass
class GuitarVoicing:
    """
    标准 6 弦吉他和弦按法：
    frets: 长度为 6 的列表 [6弦(低音E), 5弦(A), 4弦(D), 3弦(G), 2弦(B), 1弦(高音E)]
           -1 表示闷音不弹 ('x')，0 表示空弦 ('o')，>=1 表示相对于变调夹后的品格数
    base_fret: 和弦图起始品格（开放和弦为 1）
    barre: 可选横按元组 (fret, from_string_1_to_6, to_string_1_to_6)
    """
    name: str
    frets: List[int]
    base_fret: int = 1
    barre: Optional[Tuple[int, int, int]] = None

    def bass_string_idx(self) -> int:
        """返回和弦最低根音所在的弦索引 (0=6弦 .. 5=1弦)"""
        for idx, f in enumerate(self.frets):
            if f >= 0:
                return idx
        return 0


# 常用开放和弦与标准横按和弦指法库（6弦 -> 1弦）
_OPEN_GUITAR_VOICINGS: Dict[str, GuitarVoicing] = {
    "C": GuitarVoicing("C", [-1, 3, 2, 0, 1, 0]),
    "Cmaj7": GuitarVoicing("Cmaj7", [-1, 3, 2, 0, 0, 0]),
    "C7": GuitarVoicing("C7", [-1, 3, 2, 3, 1, 0]),
    "Csus4": GuitarVoicing("Csus4", [-1, 3, 3, 0, 1, 1]),
    "Cm": GuitarVoicing("Cm", [-1, 3, 5, 5, 4, 3], base_fret=3, barre=(3, 1, 5)),
    "Cm7": GuitarVoicing("Cm7", [-1, 3, 5, 3, 4, 3], base_fret=3, barre=(3, 1, 5)),

    "D": GuitarVoicing("D", [-1, -1, 0, 2, 3, 2]),
    "Dm": GuitarVoicing("Dm", [-1, -1, 0, 2, 3, 1]),
    "Dm7": GuitarVoicing("Dm7", [-1, -1, 0, 2, 1, 1], barre=(1, 1, 2)),
    "D7": GuitarVoicing("D7", [-1, -1, 0, 2, 1, 2]),
    "Dmaj7": GuitarVoicing("Dmaj7", [-1, -1, 0, 2, 2, 2]),
    "Dsus4": GuitarVoicing("Dsus4", [-1, -1, 0, 2, 3, 3]),

    "E": GuitarVoicing("E", [0, 2, 2, 1, 0, 0]),
    "Em": GuitarVoicing("Em", [0, 2, 2, 0, 0, 0]),
    "Em7": GuitarVoicing("Em7", [0, 2, 0, 0, 0, 0]),
    "E7": GuitarVoicing("E7", [0, 2, 0, 1, 0, 0]),
    "Emaj7": GuitarVoicing("Emaj7", [0, 2, 1, 1, 0, 0]),
    "Esus4": GuitarVoicing("Esus4", [0, 2, 2, 2, 0, 0]),

    "F": GuitarVoicing("F", [1, 3, 3, 2, 1, 1], base_fret=1, barre=(1, 1, 6)),
    "Fmaj7": GuitarVoicing("Fmaj7", [-1, -1, 3, 2, 1, 0]),
    "Fm": GuitarVoicing("Fm", [1, 3, 3, 1, 1, 1], base_fret=1, barre=(1, 1, 6)),
    "Fm7": GuitarVoicing("Fm7", [1, 3, 1, 1, 1, 1], base_fret=1, barre=(1, 1, 6)),
    "F7": GuitarVoicing("F7", [1, 3, 1, 2, 1, 1], base_fret=1, barre=(1, 1, 6)),
    "Fsus4": GuitarVoicing("Fsus4", [1, 3, 3, 3, 1, 1], base_fret=1, barre=(1, 1, 6)),

    "G": GuitarVoicing("G", [3, 2, 0, 0, 0, 3]),
    "G7": GuitarVoicing("G7", [3, 2, 0, 0, 0, 1]),
    "Gmaj7": GuitarVoicing("Gmaj7", [3, 2, 0, 0, 0, 2]),
    "Gsus4": GuitarVoicing("Gsus4", [3, 3, 0, 0, 1, 3]),
    "Gm": GuitarVoicing("Gm", [3, 5, 5, 3, 3, 3], base_fret=3, barre=(3, 1, 6)),
    "Gm7": GuitarVoicing("Gm7", [3, 5, 3, 3, 3, 3], base_fret=3, barre=(3, 1, 6)),

    "A": GuitarVoicing("A", [-1, 0, 2, 2, 2, 0]),
    "Am": GuitarVoicing("Am", [-1, 0, 2, 2, 1, 0]),
    "Am7": GuitarVoicing("Am7", [-1, 0, 2, 0, 1, 0]),
    "A7": GuitarVoicing("A7", [-1, 0, 2, 0, 2, 0]),
    "Amaj7": GuitarVoicing("Amaj7", [-1, 0, 2, 1, 2, 0]),
    "Asus4": GuitarVoicing("Asus4", [-1, 0, 2, 2, 3, 0]),

    "B": GuitarVoicing("B", [-1, 2, 4, 4, 4, 2], base_fret=2, barre=(2, 1, 5)),
    "Bm": GuitarVoicing("Bm", [-1, 2, 4, 4, 3, 2], base_fret=2, barre=(2, 1, 5)),
    "Bm7": GuitarVoicing("Bm7", [-1, 2, 4, 2, 3, 2], base_fret=2, barre=(2, 1, 5)),
    "B7": GuitarVoicing("B7", [-1, 2, 1, 2, 0, 2]),
}


_A_BARRE_OFFSETS = {
    "": [-1, 0, 2, 2, 2, 0],
    "m": [-1, 0, 2, 2, 1, 0],
    "7": [-1, 0, 2, 0, 2, 0],
    "m7": [-1, 0, 2, 0, 1, 0],
    "maj7": [-1, 0, 2, 1, 2, 0],
    "sus4": [-1, 0, 2, 2, 3, 0],
}
_E_BARRE_OFFSETS = {
    "": [0, 2, 2, 1, 0, 0],
    "m": [0, 2, 2, 0, 0, 0],
    "7": [0, 2, 0, 1, 0, 0],
    "m7": [0, 2, 0, 0, 0, 0],
    "maj7": [0, 2, 1, 1, 0, 0],
    "sus4": [0, 2, 2, 2, 0, 0],
}


def _place_barre(offsets: Sequence[int], fret: int) -> List[int]:
    return [-1 if fret_off < 0 else fret_off + fret for fret_off in offsets]


def get_guitar_voicing(chord_symbol: str) -> GuitarVoicing:
    """获取任意和弦的标准 6 弦按法（含升降号横按自动推算）"""
    chord_symbol = (chord_symbol or "C").split("/")[0].strip() or "C"
    if chord_symbol in _OPEN_GUITAR_VOICINGS:
        return _OPEN_GUITAR_VOICINGS[chord_symbol]

    m = re.match(r"^([A-G][#b]?)(.*)$", chord_symbol.strip())
    if not m:
        return _OPEN_GUITAR_VOICINGS["C"]

    root_str, qual = m.group(1), m.group(2)
    pc = _NOTE_TO_PC.get(root_str.upper(), 0)

    # 基于 E 型(6弦根音) 或 A 型(5弦根音) 推算封闭横按指法
    if pc in (1, 3, 4, 10, 11):  # C#/Db(4品), D#/Eb(6品->A型), A#/Bb(1品), B(2品) -> A型 5弦根音
        fret = (pc - 9) % 12
        fret = 12 if fret == 0 else fret
        offsets = _A_BARRE_OFFSETS.get(qual, _A_BARRE_OFFSETS[""])
        return GuitarVoicing(
            chord_symbol,
            _place_barre(offsets, fret),
            base_fret=fret,
            barre=(fret, 1, 5),
        )
    fret = (pc - 4) % 12
    fret = 12 if fret == 0 else fret
    offsets = _E_BARRE_OFFSETS.get(qual, _E_BARRE_OFFSETS[""])
    return GuitarVoicing(
        chord_symbol,
        _place_barre(offsets, fret),
        base_fret=fret,
        barre=(fret, 1, 6),
    )


def choose_guitar_capo(
    key_label: str,
    play_key_mode: str = "auto",
    chords_by_bar: Optional[Sequence[Sequence[ChordEvent]]] = None,
) -> Tuple[str, str, int, int, bool]:
    """
    智能推算最易按的吉他选调与变调夹品位：
    参数 play_key_mode: 'auto' | 'C' | 'G' | 'orig'
    返回: (orig_do_disp, play_do_disp, capo_fret, chord_semitone_shift, prefer_flats)
    说明：当原调 1 = Eb (pc=3)，选调 1 = C (pc=0) 时，变调夹夹 3 品 (capo=3)，
          所有和弦根音向下移调 -3 个半音 (chord_semitone_shift = -3) 即变成好按的 C/G/Am/F 开放和弦！
    """
    do_pc, _, orig_flats = parse_key_tonic_pc(key_label)
    orig_disp = (PITCH_NAMES_FLAT if orig_flats else PITCH_NAMES_SHARP)[do_pc]

    if play_key_mode == "orig":
        return orig_disp, orig_disp, 0, 0, orig_flats

    if play_key_mode == "C":
        capo = (do_pc - 0) % 12
        if capo <= 7:
            return orig_disp, "C", capo, -capo, False
    elif play_key_mode == "G":
        capo = (do_pc - 7) % 12
        if capo <= 7:
            return orig_disp, "G", capo, -capo, False

    # auto 智能优选：在 C 调 (0)、G 调 (7)、D 调 (2)、A 调 (9) 中选择变调夹品位最低且横按最少的选调
    options: List[Tuple[float, str, int, int]] = []
    for target_name, target_pc, key_ease_penalty in (
        ("C", 0, 0.0),
        ("G", 7, 0.15),
        ("D", 2, 1.4),
        ("E", 4, 1.8),
        ("A", 9, 1.6),
    ):
        capo = (do_pc - target_pc) % 12
        if capo > 7:
            continue
        barre_ratio = 0.0
        if chords_by_bar:
            barre_n = 0
            total_n = 0
            for bar_ces in chords_by_bar:
                for ce in bar_ces:
                    total_n += 1
                    voicing = get_guitar_voicing(
                        ce.format_symbol(semitone_shift=-capo, prefer_flats=False)
                    )
                    if voicing.barre is not None and abs(voicing.barre[2] - voicing.barre[1]) >= 4:
                        barre_n += 1
            barre_ratio = barre_n / float(max(1, total_n))
        cost = key_ease_penalty + capo * 0.28 + barre_ratio * 2.4
        options.append((cost, target_name, capo, -capo))

    if not options:
        return orig_disp, orig_disp, 0, 0, orig_flats

    options.sort(key=lambda x: x[0])
    _, best_play_name, best_capo, best_shift = options[0]
    return orig_disp, best_play_name, best_capo, best_shift, False


# ==============================================================================
# 钢琴左手低音谱表伴奏音符自动编配 (C2..G3 黄金伴奏音区)
# ==============================================================================

def _bass_register(pc: int) -> List[int]:
    pc = int(pc) % 12
    return [midi for base in (36, 48) if 36 <= (midi := base + pc) <= 57]


def _pick_bass_midi(pc: int, prev: Optional[int]) -> int:
    """在 D2–A3 里选离上一低音最近的音，避免每小节跳回根音。"""
    options = _bass_register(pc)
    if not options:
        options = [48 + (int(pc) % 12)]
    if prev is None:
        return min(options, key=lambda midi: (midi >= 52, midi))
    return min(options, key=lambda midi: (abs(midi - int(prev)), midi))


def _tones_above(ce: ChordEvent, floor_midi: int, count: int) -> List[int]:
    pcs = set(ce.chord_pcs())
    found: List[int] = []
    midi = int(floor_midi) + 1
    while midi <= int(floor_midi) + 19 and len(found) < count:
        if (midi % 12) in pcs:
            found.append(midi)
        midi += 1
    if not found:
        found.append(int(floor_midi) + 7)
    return found


def _lh_event(start: int, dur: int, pitches: Sequence[int]) -> Dict[str, object]:
    ordered = sorted(int(p) for p in pitches)
    return {
        "in_bar_start": int(start),
        "dur_ticks": int(dur),
        "pitches": ordered,
        "primary_midi": ordered[0],
    }


def _anchor_midi(anchor_events: Optional[Sequence[Dict[str, object]]], start_tick: int) -> Optional[int]:
    if not anchor_events:
        return None
    for ev in anchor_events:
        st = int(ev["in_bar_start"])
        dur = int(ev["dur_ticks"])
        if st <= int(start_tick) < st + dur:
            return int(ev["primary_midi"])
    return int(anchor_events[0]["primary_midi"])


def build_shared_bass_line(
    chords_by_bar: Sequence[Sequence[ChordEvent]],
    sections: Optional[Sequence[str]] = None,
) -> List[List[Dict[str, object]]]:
    """全曲只走一条低音。贝斯谱和钢琴左手都读这份结果。"""
    cursor: Optional[int] = None
    lines: List[List[Dict[str, object]]] = []
    n_bars = len(chords_by_bar)
    for b_idx, bar_chords in enumerate(chords_by_bar):
        section = sections[b_idx] if sections is not None and b_idx < len(sections) else "verse"
        events: List[Dict[str, object]] = []
        chords = list(bar_chords) or [ChordEvent(0, 4, 0, "")]
        for ce in chords:
            forced = getattr(ce, "bass_midi", None)
            bass_pc = ce.bass_pc if ce.bass_pc is not None else ce.root_pc
            midi = int(forced) if forced is not None else _pick_bass_midi(int(bass_pc), cursor)
            start_tick = int(ce.in_bar_beat) * 4
            dur_ticks = int(ce.dur_beats) * 4
            if b_idx == n_bars - 1 and len(chords) == 1 and dur_ticks >= 16:
                events.append(_lh_event(0, 16, [midi]))
                cursor = midi
                break
            if section == "chorus" and dur_ticks >= 8:
                step = 0
                while step < dur_ticks:
                    events.append(_lh_event(start_tick + step, min(4, dur_ticks - step), [midi]))
                    step += 4
            else:
                events.append(_lh_event(start_tick, dur_ticks, [midi]))
            cursor = midi
        lines.append(events)
    return lines


def generate_piano_rh_comp_events_for_bar(
    bar_chords: Sequence[ChordEvent],
    section: str = "verse",
) -> List[Dict[str, object]]:
    """合奏钢琴右手：这个和弦在中音区以上的音，主歌落在第 2、4 拍。"""
    events: List[Dict[str, object]] = []
    chords = list(bar_chords) or [ChordEvent(0, 4, 0, "")]
    for ce in chords:
        pcs = set(ce.chord_pcs())
        bass_pc = (ce.bass_pc if ce.bass_pc is not None else ce.root_pc) % 12
        tones: List[int] = []
        for midi in range(64, 81):
            pc = midi % 12
            if pc in pcs and pc != bass_pc:
                tones.append(midi)
            if len(tones) >= 3:
                break
        if len(tones) < 2:
            for midi in range(64, 81):
                if (midi % 12) in pcs and midi not in tones:
                    tones.append(midi)
                if len(tones) >= 2:
                    break
        if not tones:
            tones = [64 + bass_pc]
        start_tick = int(ce.in_bar_beat) * 4
        dur_ticks = int(ce.dur_beats) * 4
        if dur_ticks >= 16 and section == "chorus":
            hits = (4, 8, 12)
        elif dur_ticks >= 16:
            hits = (4, 12)
        elif dur_ticks >= 8:
            hits = (4,)
        else:
            hits = (0,)
        for off in hits:
            if off < dur_ticks:
                chunk = min(4, dur_ticks - off)
                events.append(_lh_event(start_tick + off, chunk, tones[:3]))
    return events


def generate_piano_lh_events_for_bar(
    bar_chords: Sequence[ChordEvent],
    style: str = "arpeggio",
    is_final_bar: bool = False,
    prev_bass_midi: Optional[int] = None,
    ensemble_role: str = "solo",
    section: str = "verse",
    anchor_events: Optional[Sequence[Dict[str, object]]] = None,
) -> Tuple[List[Dict[str, object]], int]:
    """
    左手与主旋律对齐。低音按最近的和弦音走。
    ensemble_role='comp' 时左手原样使用共用低音。
    ensemble_role='bass' 时只留低音，副歌在第二、四拍加一个中音区填充。
    单独弹奏时仍用柱式或分解，底音锁定在共用低音上。
    """
    if ensemble_role == "comp" and anchor_events:
        last = int(anchor_events[-1]["primary_midi"])
        copied: List[Dict[str, object]] = []
        for ev in anchor_events:
            item = dict(ev)
            item["pitches"] = list(ev["pitches"])
            copied.append(item)
        return copied, last

    if not bar_chords:
        bar_chords = [ChordEvent(in_bar_beat=0, dur_beats=4, root_pc=0, quality="")]

    lh_events: List[Dict[str, object]] = []
    cursor = prev_bass_midi

    for ce in bar_chords:
        bass_pc = ce.bass_pc if ce.bass_pc is not None else ce.root_pc
        start_tick = ce.in_bar_beat * 4
        anchored = _anchor_midi(anchor_events, start_tick)
        bass = anchored if anchored is not None else _pick_bass_midi(int(bass_pc), cursor)
        dur_ticks = ce.dur_beats * 4
        fifth = _pick_bass_midi((ce.root_pc + 7) % 12, bass)

        if is_final_bar and len(bar_chords) == 1 and ce.dur_beats >= 4:
            if ensemble_role == "bass":
                pitches = [bass]
            else:
                tops = _tones_above(ce, bass, 2)
                pitches = [bass, tops[0], tops[-1]]
            lh_events.append(_lh_event(0, 16, pitches))
            cursor = bass
            break

        if ensemble_role == "bass":
            if section == "chorus":
                steps = max(1, dur_ticks // 4)
                for step in range(steps):
                    if step % 2 == 0:
                        note = bass if step == 0 else fifth
                        lh_events.append(_lh_event(start_tick + step * 4, 4, [note]))
                        cursor = note
                    else:
                        stab = _tones_above(ce, max(48, cursor or bass), 2)
                        lh_events.append(_lh_event(start_tick + step * 4, 4, stab[:2]))
            else:
                if dur_ticks >= 8:
                    lh_events.append(_lh_event(start_tick, 8, [bass]))
                    lh_events.append(_lh_event(start_tick + 8, dur_ticks - 8, [fifth]))
                    cursor = fifth
                else:
                    lh_events.append(_lh_event(start_tick, dur_ticks, [bass]))
                    cursor = bass
            continue

        tops = _tones_above(ce, bass, 2)
        if style == "block":
            n_beats = max(1, dur_ticks // 4)
            for beat_i in range(n_beats):
                if beat_i == 0:
                    pitches = [bass, tops[0], tops[-1]]
                    primary_low = bass
                else:
                    pitches = tops[:2]
                    primary_low = tops[0]
                lh_events.append(_lh_event(start_tick + beat_i * 4, 4, pitches))
            cursor = bass
        else:
            octave = bass + 12 if bass + 12 <= 67 else bass
            pattern = [bass, fifth, octave, fifth, tops[-1], fifth, octave, fifth]
            n_eighths = max(1, dur_ticks // 2)
            for k in range(n_eighths):
                pitch = pattern[k % len(pattern)]
                lh_events.append(_lh_event(start_tick + k * 2, 2, [pitch]))
            cursor = bass

    if cursor is None:
        cursor = prev_bass_midi if prev_bass_midi is not None else 43
    return lh_events, int(cursor)
