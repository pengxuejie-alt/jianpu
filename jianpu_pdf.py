# -*- coding: utf-8 -*-
"""
jianpu_pdf.py
纯本地标准数字简谱 (.pdf) 矢量排版渲染引擎 (基于 ReportLab)
排版样式对标国内标准出版级声乐简谱歌谱：
- 谱头布局：居中大标题；左上 `1 = bB` + 上下叠分式 `4/4` 拍号 + 下方 `♩ = 65`；
  居中 `演唱：xxx`（可选，未填不显示）；右上 `作词：xxx` / `作曲：xxx`（可选，未填不显示）
- 曲谱行布局：自动剔除前奏/间奏/尾奏无词空白小节，行首无多余竖线，小节间标准单竖线，曲末左细右粗终止线 `||`
- 跨平台字体：自动适配项目 `./fonts`、Windows 系统字体（微软雅黑/黑体/宋体）与 Linux 公网服务器字体（Noto CJK / 文泉驿）及内置 CID 兜底
"""

from __future__ import annotations

import io
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple


# ==============================================================================
# 简谱排版数据结构
# ==============================================================================

@dataclass
class JianpuToken:
    """小节内的单个简谱视觉符号槽位"""
    bar_idx: int
    beat_idx: int          # 0, 1, 2, 3 (拍号索引，用于拍内减时线连写)
    digit: str             # '1'..'7', '0' (休止), '-' (增时线)
    accidental: str = ""   # '', '#', 'b'
    octave: int = 0        # >0 高音点数, <0 低音点数
    underlines: int = 0    # 0=四分, 1=八分单下划线, 2=十六分双下划线
    dotted: bool = False   # 附点
    lyric: Optional[str] = None
    weight: float = 1.0    # 水平排版宽度权重
    arc_ids: List[int] = field(default_factory=list)  # 所属连音线/圆滑线组 ID

    # 渲染阶段回填的页面坐标
    page_idx: int = 0
    row_idx: int = 0
    x: float = 0.0
    y_note: float = 0.0


# ==============================================================================
# 跨平台中文字体自动注册 (Windows + Linux 公网服务器 + 项目本地 ./fonts + CID 兜底)
# ==============================================================================

_REGISTERED_FONTS: Optional[Tuple[str, str, str]] = None


def _try_register_font_candidates(
    alias: str,
    candidates: Sequence[Tuple[Path, Optional[int]]],
) -> Optional[str]:
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont

    for fpath, sub_idx in candidates:
        if fpath.exists():
            try:
                if sub_idx is not None:
                    pdfmetrics.registerFont(TTFont(alias, str(fpath), subfontIndex=sub_idx))
                else:
                    pdfmetrics.registerFont(TTFont(alias, str(fpath)))
                return alias
            except Exception:
                continue
    return None


def _ensure_chinese_fonts() -> Tuple[str, str, str]:
    """
    注册并返回 (sans_regular, sans_bold, serif_regular)：
    - sans_bold: 标题与简谱数字 1-7/0
    - sans_regular: 简谱下方对齐汉字歌词
    - serif_regular: 演唱 / 作词 / 作曲 署名（仿经典歌谱宋体排版）
    自动兼容 Windows 本地与 Linux 公网服务器环境。
    """
    global _REGISTERED_FONTS
    if _REGISTERED_FONTS is not None:
        return _REGISTERED_FONTS

    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.cidfonts import UnicodeCIDFont

    local_fonts = Path(__file__).resolve().parent / "fonts"
    win_fonts = Path("C:/Windows/Fonts")

    sans_reg_candidates: List[Tuple[Path, Optional[int]]] = [
        (local_fonts / "NotoSansCJKsc-Regular.otf", None),
        (local_fonts / "msyh.ttc", 0),
        (win_fonts / "msyh.ttc", 0),
        (win_fonts / "Deng.ttf", None),
        (win_fonts / "simhei.ttf", None),
        (Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"), 2),
        (Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"), 0),
        (Path("/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc"), 2),
        (Path("/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc"), 0),
        (Path("/usr/share/fonts/truetype/wqy/wqy-microhei.ttc"), 0),
        (Path("/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc"), 0),
    ]

    sans_bold_candidates: List[Tuple[Path, Optional[int]]] = [
        (local_fonts / "NotoSansCJKsc-Bold.otf", None),
        (local_fonts / "msyhbd.ttc", 0),
        (win_fonts / "msyhbd.ttc", 0),
        (win_fonts / "simhei.ttf", None),
        (win_fonts / "Dengb.ttf", None),
        (Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"), 2),
        (Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"), 0),
        (Path("/usr/share/fonts/noto-cjk/NotoSansCJK-Bold.ttc"), 2),
        (Path("/usr/share/fonts/truetype/noto/NotoSansCJK-Bold.ttc"), 0),
        (Path("/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc"), 0),
        (Path("/usr/share/fonts/truetype/wqy/wqy-microhei.ttc"), 0),
    ]

    serif_reg_candidates: List[Tuple[Path, Optional[int]]] = [
        (local_fonts / "NotoSerifCJKsc-Regular.otf", None),
        (local_fonts / "simsun.ttc", 0),
        (win_fonts / "simsun.ttc", 0),
        (win_fonts / "simkai.ttf", None),
        (Path("/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc"), 2),
        (Path("/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc"), 0),
        (Path("/usr/share/fonts/noto-cjk/NotoSerifCJK-Regular.ttc"), 2),
    ]

    sans_reg = _try_register_font_candidates("JianpuSansReg", sans_reg_candidates)
    sans_bold = _try_register_font_candidates("JianpuSansBold", sans_bold_candidates)
    serif_reg = _try_register_font_candidates("JianpuSerifReg", serif_reg_candidates)

    if sans_reg is None:
        pdfmetrics.registerFont(UnicodeCIDFont("STSong-Light"))
        sans_reg = "STSong-Light"
    if sans_bold is None:
        sans_bold = sans_reg
    if serif_reg is None:
        try:
            pdfmetrics.registerFont(UnicodeCIDFont("STSong-Light"))
            serif_reg = "STSong-Light"
        except Exception:
            serif_reg = sans_reg

    _REGISTERED_FONTS = (sans_reg, sans_bold, serif_reg)
    return _REGISTERED_FONTS


# ==============================================================================
# 首调 (Movable-Do) 音高映射与调号解析
# ==============================================================================

_NOTE_PC_MAP: Dict[str, int] = {
    "C": 0,
    "C#": 1,
    "DB": 1,
    "D": 2,
    "D#": 3,
    "EB": 3,
    "E": 4,
    "F": 5,
    "F#": 6,
    "GB": 6,
    "G": 7,
    "G#": 8,
    "AB": 8,
    "A": 9,
    "A#": 10,
    "BB": 10,
    "B": 11,
}

_SEMITONE_TO_JIANPU_SHARP: List[Tuple[str, str]] = [
    ("", "1"),
    ("#", "1"),
    ("", "2"),
    ("#", "2"),
    ("", "3"),
    ("", "4"),
    ("#", "4"),
    ("", "5"),
    ("#", "5"),
    ("", "6"),
    ("b", "7"),
    ("", "7"),
]

_SEMITONE_TO_JIANPU_FLAT: List[Tuple[str, str]] = [
    ("", "1"),
    ("b", "2"),
    ("", "2"),
    ("b", "3"),
    ("", "3"),
    ("", "4"),
    ("#", "4"),
    ("", "5"),
    ("b", "6"),
    ("", "6"),
    ("b", "7"),
    ("", "7"),
]


def _parse_jianpu_do_key(key_label: str) -> Tuple[str, str, int, bool]:
    """
    从调性标签解析简谱调号：
    返回: (accidental_prefix, base_letter, do_pitch_class, prefer_flats)
    例如 '1=Bb (bB大调)' -> ('b', 'B', 10, True)
         '1=F# (#F大调)' -> ('#', 'F', 6, False)
         '1=C (C大调)'   -> ('', 'C', 0, False)
    """
    text = (key_label or "1=C").strip()
    m = re.search(r"1\s*=\s*([#b]?)([A-Ga-g])([#b\-]?)", text)
    if m:
        pre_acc, letter, post_acc = m.group(1), m.group(2).upper(), m.group(3).replace("-", "b")
        acc = pre_acc or post_acc
    else:
        letter, acc = "C", ""

    norm = f"{letter}{acc}"
    pc = _NOTE_PC_MAP.get(norm.upper(), 0)
    prefer_flats = acc == "b" or norm.upper() in {"F", "BB", "EB", "AB", "DB", "GB"}
    return acc, letter, pc, prefer_flats


def _choose_optimal_base_do_midi(do_pc: int, pitches: Sequence[int]) -> int:
    """选择使整首歌高低音点最少、最贴合国内声乐简谱习惯的中音 '1' 基准 MIDI"""
    candidates = [36 + do_pc, 48 + do_pc, 60 + do_pc]
    if not pitches:
        return 60 + do_pc if do_pc <= 5 else 55

    best_base = 60 + do_pc
    best_cost = float("inf")
    for base in candidates:
        cost = 0.0
        for p in pitches:
            oct_shift = (p - base) // 12
            cost += abs(oct_shift) + (0.65 * max(0, abs(oct_shift) - 1))
        cost += 0.04 * abs(base - 58) * max(1, len(pitches)) / 20.0
        if cost < best_cost:
            best_cost = cost
            best_base = base
    return best_base


def _midi_to_jianpu_pitch(
    midi_pitch: int,
    base_do_midi: int,
    prefer_flats: bool,
) -> Tuple[str, str, int]:
    """将 MIDI 音高转换为 (升降号, 简谱数字 '1'..'7', 八度高低音点数)"""
    diff = int(midi_pitch) - int(base_do_midi)
    octave_shift = diff // 12
    semi = diff % 12
    table = _SEMITONE_TO_JIANPU_FLAT if prefer_flats else _SEMITONE_TO_JIANPU_SHARP
    acc, digit = table[semi]
    return acc, digit, octave_shift


# ==============================================================================
# 紧凑人声小节时间轴构建（自动剔除前奏/间奏/尾奏全休止空白小节）
# ==============================================================================

def _subbeat_slices(rel_start: int, length: int) -> List[Tuple[int, bool]]:
    if length >= 4:
        return [(0, False)]
    if length == 3:
        if rel_start == 0:
            return [(1, True)]
        return [(2, False), (1, False)]
    if length == 2:
        return [(1, False)]
    return [(2, False)]


def _weight_for_slot(underlines: int, dotted: bool) -> float:
    if underlines == 0:
        return 1.32 if dotted else 1.02
    if underlines == 1:
        return 0.90 if dotted else 0.76
    return 0.64


def build_compact_quantized_bars_with_orig_indices(
    bound_notes: Sequence,
    bpm: float,
    measure_ticks: int = 16,
    exact_bpm: Optional[float] = None,
    downbeat_offset_sec: float = 0.0,
) -> Tuple[List[List[Dict[str, object]]], List[int]]:
    """
    将人声旋律量化到 4/4 网格。exact_bpm 与强拍偏移避免整首越唱越跑拍；
    同句里很短的气口并进前一个音，减少无意义的十六分休止。
    """
    eff_bpm = float(exact_bpm) if exact_bpm and 25.0 <= float(exact_bpm) <= 240.0 else float(bpm)
    eff_bpm = max(30.0, min(240.0, eff_bpm))
    sec_per_quarter = 60.0 / eff_bpm
    sec_per_tick = sec_per_quarter / 4.0
    # 八分音符附近 95ms 内的落点收束到八分格子。正好落在十六分上的切分（约 115ms）仍保留。
    eighth_snap_sec = 0.095

    def _snap_eighth(f_tick: float) -> int:
        eighth = round(float(f_tick) / 2.0) * 2.0
        if abs(float(f_tick) - eighth) * sec_per_tick <= eighth_snap_sec:
            return int(round(eighth))
        return int(round(float(f_tick)))

    quantized: List[Dict[str, object]] = []
    for bn in bound_notes:
        f_st = (float(bn.start_sec) - float(downbeat_offset_sec)) / sec_per_tick
        f_ed = (float(bn.end_sec) - float(downbeat_offset_sec)) / sec_per_tick
        start_tick = _snap_eighth(f_st)
        end_tick = max(start_tick + 1, _snap_eighth(f_ed))
        if start_tick < 0:
            start_tick = 0
            end_tick = max(1, end_tick)
        if quantized:
            prev = quantized[-1]
            p_st = int(prev["start_tick"])
            if start_tick <= p_st:
                start_tick = p_st + 1
                end_tick = max(start_tick + 1, end_tick)
            if start_tick < int(prev["end_tick"]):
                prev["end_tick"] = start_tick

        quantized.append(
            {
                "pitch_midi": int(bn.pitch_midi),
                "start_tick": start_tick,
                "end_tick": end_tick,
                "f_ed": f_ed,
                "sec_gap": 0.0,
                "lyric": bn.lyric,
                "tie_to_next": bool(bn.tie_to_next),
                "slur_group_id": bn.slur_group_id,
                "is_phrase_start": bool(getattr(bn, "is_phrase_start", False)),
            }
        )

    for i in range(len(quantized) - 1):
        cur = quantized[i]
        nxt = quantized[i + 1]
        gap_ticks = int(nxt["start_tick"]) - int(cur["end_tick"])
        sec_gap = gap_ticks * sec_per_tick
        nxt_new = bool(nxt["is_phrase_start"])
        if 0 < gap_ticks <= 3 and not nxt_new and sec_gap <= 0.32:
            cur["end_tick"] = int(nxt["start_tick"])
        ed = int(cur["end_tick"])
        if bool(cur["lyric"]) and ed % measure_ticks == 1 and ed - int(cur["start_tick"]) >= 4:
            if i + 1 == len(quantized) - 1 or bool(quantized[i + 1]["is_phrase_start"]):
                cur["end_tick"] = ed - 1

    if not quantized:
        return [[{"is_rest": True, "in_bar_start": 0, "dur_ticks": measure_ticks}]], [0]

    raw_bars_notes: Dict[int, List[Dict[str, object]]] = {}
    note_uid_counter = 1

    for idx, qn in enumerate(quantized):
        st = int(qn["start_tick"])
        ed = max(st + 1, int(qn["end_tick"]))
        next_touches_same_pitch = (
            idx + 1 < len(quantized)
            and int(quantized[idx + 1]["start_tick"]) == ed
            and int(quantized[idx + 1]["pitch_midi"]) == int(qn["pitch_midi"])
        )
        tie_after_whole_note = bool(qn["tie_to_next"] and next_touches_same_pitch)

        cur_t = st
        rem_t = ed - st
        first_slice = True
        uid = note_uid_counter
        note_uid_counter += 1

        while rem_t > 0:
            orig_bar = cur_t // measure_ticks
            in_bar = cur_t % measure_ticks
            room = measure_ticks - in_bar
            chunk = min(rem_t, room)
            is_last_slice = (rem_t - chunk) == 0

            raw_bars_notes.setdefault(orig_bar, []).append(
                {
                    "is_rest": False,
                    "note_uid": uid,
                    "pitch_midi": int(qn["pitch_midi"]),
                    "in_bar_start": in_bar,
                    "dur_ticks": chunk,
                    "lyric": qn["lyric"] if first_slice else None,
                    "tie_forward": (not is_last_slice) or tie_after_whole_note,
                    "slur_group_id": qn["slur_group_id"],
                }
            )
            first_slice = False
            cur_t += chunk
            rem_t -= chunk

    if not raw_bars_notes:
        return [[{"is_rest": True, "in_bar_start": 0, "dur_ticks": measure_ticks}]], [0]

    first_bar = min(raw_bars_notes)
    last_bar = max(raw_bars_notes)
    # 人声进来前满两小节的前奏写进谱里，间奏空小节也保留，各份谱的小节号才能对齐。
    start_bar = 0 if first_bar >= 2 else first_bar
    active_orig_bars = list(range(start_bar, last_bar + 1))
    compact_bars: List[List[Dict[str, object]]] = []

    for orig_bar in active_orig_bars:
        bar_notes = sorted(raw_bars_notes.get(orig_bar, []), key=lambda x: int(x["in_bar_start"]))
        next_is_contiguous = (orig_bar + 1) in raw_bars_notes
        if not bar_notes:
            compact_bars.append(
                [{"is_rest": True, "in_bar_start": 0, "dur_ticks": measure_ticks}]
            )
            continue

        bar_events: List[Dict[str, object]] = []
        cursor_in_bar = 0
        for n_idx, bn_item in enumerate(bar_notes):
            ibs = int(bn_item["in_bar_start"])
            dur = int(bn_item["dur_ticks"])
            if ibs > cursor_in_bar:
                bar_events.append(
                    {
                        "is_rest": True,
                        "in_bar_start": cursor_in_bar,
                        "dur_ticks": ibs - cursor_in_bar,
                    }
                )
            is_last_in_bar = n_idx == len(bar_notes) - 1
            tie_fwd = bool(bn_item["tie_forward"])
            if is_last_in_bar and (ibs + dur == measure_ticks) and not next_is_contiguous:
                tie_fwd = False

            bar_events.append(
                {
                    "is_rest": False,
                    "note_uid": bn_item["note_uid"],
                    "pitch_midi": int(bn_item["pitch_midi"]),
                    "in_bar_start": ibs,
                    "dur_ticks": dur,
                    "lyric": bn_item["lyric"],
                    "tie_forward": tie_fwd,
                    "slur_group_id": bn_item["slur_group_id"],
                }
            )
            cursor_in_bar = ibs + dur

        if cursor_in_bar < measure_ticks:
            bar_events.append(
                {
                    "is_rest": True,
                    "in_bar_start": cursor_in_bar,
                    "dur_ticks": measure_ticks - cursor_in_bar,
                }
            )
        compact_bars.append(bar_events)

    return compact_bars, active_orig_bars


def build_compact_quantized_bars(
    bound_notes: Sequence,
    bpm: float,
    measure_ticks: int = 16,
    exact_bpm: Optional[float] = None,
    downbeat_offset_sec: float = 0.0,
) -> List[List[Dict[str, object]]]:
    bars, _ = build_compact_quantized_bars_with_orig_indices(
        bound_notes=bound_notes,
        bpm=bpm,
        measure_ticks=measure_ticks,
        exact_bpm=exact_bpm,
        downbeat_offset_sec=downbeat_offset_sec,
    )
    return bars


def _build_jianpu_measures(
    bound_notes: Sequence,
    bpm: float,
    key_label: str,
    exact_bpm: Optional[float] = None,
    downbeat_offset_sec: float = 0.0,
) -> Tuple[List[List[JianpuToken]], Dict[int, List[JianpuToken]], str, str]:
    """
    构建紧凑无留白的 4/4 拍简谱小节符号序列与连音线分组。
    返回: (measures_tokens, arc_groups, key_accidental, key_letter)
    """
    key_acc, key_letter, do_pc, prefer_flats = _parse_jianpu_do_key(key_label)
    compact_bars = build_compact_quantized_bars(
        bound_notes,
        bpm=bpm,
        measure_ticks=16,
        exact_bpm=exact_bpm,
        downbeat_offset_sec=downbeat_offset_sec,
    )

    all_pitches = [
        int(ev["pitch_midi"])
        for bar in compact_bars
        for ev in bar
        if not ev["is_rest"]
    ]
    base_do_midi = _choose_optimal_base_do_midi(do_pc, all_pitches)

    measures: List[List[JianpuToken]] = [[] for _ in range(len(compact_bars))]
    next_arc_id = 1
    slur_arc_map: Dict[int, int] = {}
    active_cross_tie_id: Optional[int] = None

    for bar_idx, bar_events in enumerate(compact_bars):
        for ev in bar_events:
            cur_in_bar = int(ev["in_bar_start"])
            rem_t = int(ev["dur_ticks"])

            if ev["is_rest"]:
                active_cross_tie_id = None
                while rem_t > 0:
                    beat_idx = cur_in_bar // 4
                    in_beat = cur_in_bar % 4
                    chunk = min(rem_t, 4 - in_beat)
                    for u_cnt, is_dot in _subbeat_slices(in_beat, chunk):
                        measures[bar_idx].append(
                            JianpuToken(
                                bar_idx=bar_idx,
                                beat_idx=beat_idx,
                                digit="0",
                                underlines=u_cnt,
                                dotted=is_dot,
                                weight=_weight_for_slot(u_cnt, is_dot),
                            )
                        )
                    cur_in_bar += chunk
                    rem_t -= chunk
                continue

            acc, digit, oct_shift = _midi_to_jianpu_pitch(
                int(ev["pitch_midi"]), base_do_midi, prefer_flats
            )
            lyric_val = ev["lyric"]
            slur_gid = ev["slur_group_id"]
            tie_fwd = bool(ev["tie_forward"])

            slur_arc_id: Optional[int] = None
            if slur_gid is not None:
                sg = int(slur_gid)
                if sg not in slur_arc_map:
                    slur_arc_map[sg] = next_arc_id
                    next_arc_id += 1
                slur_arc_id = slur_arc_map[sg]

            event_digit_tokens: List[JianpuToken] = []
            first_emitted = False

            while rem_t > 0:
                if (cur_in_bar % 4 == 0) and rem_t >= 4:
                    start_beat = cur_in_bar // 4
                    if rem_t == 6:
                        tok = JianpuToken(
                            bar_idx=bar_idx,
                            beat_idx=start_beat,
                            digit=digit,
                            accidental=acc,
                            octave=oct_shift,
                            underlines=0,
                            dotted=True,
                            lyric=str(lyric_val) if (not first_emitted and lyric_val) else None,
                            weight=_weight_for_slot(0, True),
                        )
                        measures[bar_idx].append(tok)
                        event_digit_tokens.append(tok)
                        first_emitted = True
                        cur_in_bar += 6
                        rem_t -= 6
                        continue

                    full_beats = rem_t // 4
                    tail_ticks = rem_t % 4

                    head_tok = JianpuToken(
                        bar_idx=bar_idx,
                        beat_idx=start_beat,
                        digit=digit,
                        accidental=acc,
                        octave=oct_shift,
                        underlines=0,
                        dotted=False,
                        lyric=str(lyric_val) if (not first_emitted and lyric_val) else None,
                        weight=_weight_for_slot(0, False),
                    )
                    measures[bar_idx].append(head_tok)
                    event_digit_tokens.append(head_tok)
                    first_emitted = True

                    for b_off in range(1, full_beats):
                        measures[bar_idx].append(
                            JianpuToken(
                                bar_idx=bar_idx,
                                beat_idx=start_beat + b_off,
                                digit="-",
                                weight=0.92,
                            )
                        )

                    consumed = full_beats * 4
                    cur_in_bar += consumed
                    rem_t -= consumed

                    if tail_ticks > 0:
                        tail_beat = cur_in_bar // 4
                        for u_cnt, is_dot in _subbeat_slices(0, tail_ticks):
                            t_tok = JianpuToken(
                                bar_idx=bar_idx,
                                beat_idx=tail_beat,
                                digit=digit,
                                accidental=acc,
                                octave=oct_shift,
                                underlines=u_cnt,
                                dotted=is_dot,
                                weight=_weight_for_slot(u_cnt, is_dot),
                            )
                            measures[bar_idx].append(t_tok)
                            event_digit_tokens.append(t_tok)
                        cur_in_bar += tail_ticks
                        rem_t -= tail_ticks
                else:
                    beat_idx = cur_in_bar // 4
                    in_beat = cur_in_bar % 4
                    chunk = min(rem_t, 4 - in_beat)
                    for u_cnt, is_dot in _subbeat_slices(in_beat, chunk):
                        s_tok = JianpuToken(
                            bar_idx=bar_idx,
                            beat_idx=beat_idx,
                            digit=digit,
                            accidental=acc,
                            octave=oct_shift,
                            underlines=u_cnt,
                            dotted=is_dot,
                            lyric=str(lyric_val) if (not first_emitted and lyric_val) else None,
                            weight=_weight_for_slot(u_cnt, is_dot),
                        )
                        measures[bar_idx].append(s_tok)
                        event_digit_tokens.append(s_tok)
                        first_emitted = True
                    cur_in_bar += chunk
                    rem_t -= chunk

            if event_digit_tokens:
                if slur_arc_id is not None:
                    for dt in event_digit_tokens:
                        if slur_arc_id not in dt.arc_ids:
                            dt.arc_ids.append(slur_arc_id)

                need_tie = (
                    active_cross_tie_id is not None
                    or len(event_digit_tokens) >= 2
                    or tie_fwd
                )
                if need_tie:
                    tie_id = active_cross_tie_id
                    if tie_id is None:
                        tie_id = next_arc_id
                        next_arc_id += 1
                    for dt in event_digit_tokens:
                        if slur_arc_id is None and tie_id not in dt.arc_ids:
                            dt.arc_ids.append(tie_id)
                    active_cross_tie_id = tie_id if tie_fwd else None
                else:
                    active_cross_tie_id = None

    arc_groups: Dict[int, List[JianpuToken]] = {}
    for bar in measures:
        for tok in bar:
            for aid in tok.arc_ids:
                arc_groups.setdefault(aid, []).append(tok)

    return measures, arc_groups, key_acc, key_letter


# ==============================================================================
# ReportLab 出版级声乐简谱绘制核心（对标国内标准简谱样式）
# ==============================================================================

def _draw_arc_between(
    c,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    peak_offset: float = 6.2,
) -> None:
    """绘制经典柳叶连音弧线（中间微厚、两端纤细）"""
    span = max(7.0, abs(x2 - x1))
    lift = min(11.5, max(5.0, peak_offset + span * 0.032))
    top_y = max(y1, y2) + lift
    cx1 = x1 + (x2 - x1) * 0.24
    cx2 = x1 + (x2 - x1) * 0.76

    c.saveState()
    c.setLineWidth(0.82)
    c.bezier(x1, y1, cx1, top_y, cx2, top_y, x2, y2)
    c.setLineWidth(0.50)
    c.bezier(x1, y1, cx1, top_y + 0.75, cx2, top_y + 0.75, x2, y2)
    c.restoreState()


def _draw_reference_header(
    c,
    page_w: float,
    page_h: float,
    margin_l: float,
    margin_r: float,
    song_title: str,
    key_acc: str,
    key_letter: str,
    bpm_int: int,
    singer: str,
    lyricist: str,
    composer: str,
    sans_bold: str,
    serif_reg: str,
) -> None:
    """
    严格按参考曲谱样式绘制首页谱头：
    - 顶部居中大号黑体歌名
    - 左上第一行：`1 = ᵇB` + 上下叠分式拍号 `4 / 4`
    - 左上第二行：`♩ = 65`
    - 中部（可选）：`演唱：xxx`（若未填则完全隐藏）
    - 右上（可选）：`作词：xxx` / `作曲：xxx`（哪个未填就隐藏哪个，全部未填则右侧完全留白）
    """
    c.saveState()
    c.setFillColorRGB(0.04, 0.04, 0.04)
    c.setStrokeColorRGB(0.04, 0.04, 0.04)

    # 1. 居中大标题
    title_y = page_h - 54.0
    c.setFont(sans_bold, 22.0)
    c.drawCentredString(page_w * 0.5, title_y, song_title)

    # 2. 左上调号 `1 = bB` 与上下叠分拍号 `4/4`
    row1_y = page_h - 92.0
    x_cur = margin_l + 6.0

    c.setFont(sans_bold, 13.5)
    c.drawString(x_cur, row1_y, "1")
    x_cur += 10.5
    c.setFont(sans_bold, 12.5)
    c.drawString(x_cur, row1_y + 0.5, "=")
    x_cur += 12.5

    if key_acc:
        # 左上角上标升降号（如 ᵇB / #F）
        c.setFont(sans_bold, 9.2)
        c.drawString(x_cur, row1_y + 5.8, key_acc)
        x_cur += 6.2

    c.setFont(sans_bold, 13.8)
    c.drawString(x_cur, row1_y, key_letter)
    x_cur += 18.0

    # 上下叠分式 4/4 拍号（分子 4 / 短横线 / 分母 4）
    ts_center_x = x_cur + 6.0
    c.setFont(sans_bold, 10.8)
    c.drawCentredString(ts_center_x, row1_y + 6.4, "4")
    c.setLineWidth(1.0)
    c.line(ts_center_x - 5.2, row1_y + 4.4, ts_center_x + 5.2, row1_y + 4.4)
    c.drawCentredString(ts_center_x, row1_y - 4.8, "4")

    # 3. 左上第二行：四分音符速度记号 `♩ = 65`
    row2_y = page_h - 111.0
    qx = margin_l + 9.0
    # 实心微倾斜椭圆符头 + 符干
    c.saveState()
    c.translate(qx, row2_y + 2.6)
    c.rotate(22)
    c.ellipse(-2.6, -1.8, 2.6, 1.8, stroke=0, fill=1)
    c.restoreState()
    c.setLineWidth(1.05)
    c.line(qx + 2.1, row2_y + 2.6, qx + 2.1, row2_y + 11.8)

    c.setFont(sans_bold, 12.2)
    c.drawString(qx + 7.5, row2_y, f"= {bpm_int}")

    # 4. 中部可选：演唱者（未填不显示）
    singer_clean = (singer or "").strip()
    if singer_clean:
        c.setFont(serif_reg, 11.2)
        c.drawCentredString(page_w * 0.5, row1_y + 1.0, f"演唱：{singer_clean}")

    # 5. 右上可选：词作者 / 曲作者（未填不显示，单项自动上移对齐）
    lyricist_clean = (lyricist or "").strip()
    composer_clean = (composer or "").strip()
    right_lines: List[str] = []
    if lyricist_clean:
        right_lines.append(f"作词：{lyricist_clean}")
    if composer_clean:
        right_lines.append(f"作曲：{composer_clean}")

    if right_lines:
        c.setFont(serif_reg, 11.2)
        # 计算右栏左对齐基准 X，使“作词：”与“作曲：”冒号整齐垂直对齐（与参考图一致）
        max_line_w = max(c.stringWidth(line, serif_reg, 11.2) for line in right_lines)
        right_col_x = page_w - margin_r - max_line_w - 4.0
        for idx_l, text_line in enumerate(right_lines):
            c.drawString(right_col_x, row1_y + 1.0 - idx_l * 16.5, text_line)

    c.restoreState()


def build_jianpu_pdf(
    bound_notes: Sequence,
    song_title: str,
    bpm: float,
    key_label: str,
    output_pdf_path: Path,
    singer: str = "",
    lyricist: str = "",
    composer: str = "",
    exact_bpm: Optional[float] = None,
    downbeat_offset_sec: float = 0.0,
) -> Path:
    """
    渲染标准 A4 出版级数字简谱 PDF 文件并保存至 output_pdf_path。
    """
    from reportlab.lib.pagesizes import A4
    from reportlab.pdfgen import canvas

    output_pdf_path = Path(output_pdf_path)
    output_pdf_path.parent.mkdir(parents=True, exist_ok=True)

    sans_reg, sans_bold, serif_reg = _ensure_chinese_fonts()
    bpm_int = max(30, min(240, int(round(float(bpm)))))

    measures, arc_groups, key_acc, key_letter = _build_jianpu_measures(
        bound_notes=bound_notes,
        bpm=bpm_int,
        key_label=key_label,
        exact_bpm=exact_bpm,
        downbeat_offset_sec=downbeat_offset_sec,
    )
    from chord_engine import label_score_sections, section_caption

    bar_sections = label_score_sections(
        ["".join((tok.lyric or "") for tok in bar if tok.digit != "0") for bar in measures]
    )

    page_w, page_h = A4  # 595.27 x 841.89 pt
    margin_l = 44.0
    margin_r = 44.0
    usable_w = page_w - margin_l - margin_r
    bars_per_row = 4
    row_step_h = 69.0  # 单页舒适容纳 9~10 行曲谱，紧凑不拥挤

    rows_of_bars: List[List[Tuple[int, List[JianpuToken]]]] = []
    for i in range(0, len(measures), bars_per_row):
        chunk = [
            (b_idx, measures[b_idx])
            for b_idx in range(i, min(len(measures), i + bars_per_row))
        ]
        rows_of_bars.append(chunk)

    first_page_top_y = page_h - 152.0
    other_page_top_y = page_h - 66.0
    bottom_limit_y = 58.0

    pages_plan: List[List[Tuple[int, float, List[Tuple[int, List[JianpuToken]]]]]] = []
    cur_page_rows: List[Tuple[int, float, List[Tuple[int, List[JianpuToken]]]]] = []
    cur_y = first_page_top_y

    for r_global_idx, row_bars in enumerate(rows_of_bars):
        if cur_y < bottom_limit_y and cur_page_rows:
            pages_plan.append(cur_page_rows)
            cur_page_rows = []
            cur_y = other_page_top_y
        cur_page_rows.append((r_global_idx, cur_y, row_bars))
        cur_y -= row_step_h

    if cur_page_rows:
        pages_plan.append(cur_page_rows)

    total_pages = max(1, len(pages_plan))
    c = canvas.Canvas(str(output_pdf_path), pagesize=A4)
    c.setTitle(f"{song_title} - 简谱")
    c.setAuthor(singer or lyricist or "Jianpu Tool")

    # 预计算所有音符的页面几何坐标（保证跨行/跨页连音弧线精确定位）
    row_x_bounds: Dict[int, Tuple[float, float]] = {}

    for p_idx, p_rows in enumerate(pages_plan):
        for r_global_idx, y_note, row_bars in p_rows:
            # 即使末行不足 4 小节也整行铺满对齐右边界（与参考附件末行排版一致）
            bar_weights = [
                max(3.6, sum(t.weight for t in b_tokens) + 0.5)
                for _, b_tokens in row_bars
            ]
            row_total_w = usable_w
            sum_bw = sum(bar_weights) or 1.0
            cur_bar_x = margin_l
            row_x_bounds[r_global_idx] = (margin_l, margin_l + row_total_w)

            for (_, b_tokens), bw in zip(row_bars, bar_weights):
                bar_w = row_total_w * (bw / sum_bw)
                inner_pad = min(11.5, max(6.5, bar_w * 0.065))
                avail_tok_w = max(10.0, bar_w - 2.0 * inner_pad)
                total_tw = sum(t.weight for t in b_tokens) or 1.0

                tx = cur_bar_x + inner_pad
                for tok in b_tokens:
                    slot_w = avail_tok_w * (tok.weight / total_tw)
                    tok.page_idx = p_idx
                    tok.row_idx = r_global_idx
                    tok.x = tx + slot_w * 0.46
                    tok.y_note = y_note
                    tx += slot_w

                cur_bar_x += bar_w

    # 逐页绘制矢量简谱
    prev_section = ""
    for p_idx, p_rows in enumerate(pages_plan):
        if p_idx == 0:
            _draw_reference_header(
                c=c,
                page_w=page_w,
                page_h=page_h,
                margin_l=margin_l,
                margin_r=margin_r,
                song_title=song_title,
                key_acc=key_acc,
                key_letter=key_letter,
                bpm_int=bpm_int,
                singer=singer,
                lyricist=lyricist,
                composer=composer,
                sans_bold=sans_bold,
                serif_reg=serif_reg,
            )
        else:
            disp_do = f"{key_acc}{key_letter}"
            c.setFillColorRGB(0.35, 0.35, 0.35)
            c.setFont(serif_reg, 9.5)
            c.drawString(margin_l, page_h - 36.0, f"{song_title}  (1 = {disp_do})")

        for r_global_idx, y_note, row_bars in p_rows:
            row_left_x, row_right_x = row_x_bounds[r_global_idx]
            bar_weights = [
                max(3.6, sum(t.weight for t in b_tokens) + 0.5)
                for _, b_tokens in row_bars
            ]
            sum_bw = sum(bar_weights) or 1.0
            row_total_w = row_right_x - row_left_x
            cur_bar_x = row_left_x

            # 注意：按照国内标准简谱规范（如参考图），行首第一小节左侧不画竖线，仅在小节间及行尾画小节线
            for (b_idx, b_tokens), bw in zip(row_bars, bar_weights):
                bar_w = row_total_w * (bw / sum_bw)
                bar_end_x = cur_bar_x + bar_w
                is_final_bar = b_idx == (len(measures) - 1)
                section = bar_sections[b_idx] if b_idx < len(bar_sections) else "verse"
                if section != prev_section:
                    c.setFillColorRGB(0.35, 0.28, 0.12)
                    c.setFont(sans_bold, 8.0)
                    c.drawString(cur_bar_x + 2.0, y_note + 22.0, section_caption(section))
                    prev_section = section

                # 1. 绘制简谱数字、升降号、增时线、附点、高低音点与歌词
                for tok in b_tokens:
                    c.setFillColorRGB(0.03, 0.03, 0.03)
                    c.setStrokeColorRGB(0.03, 0.03, 0.03)

                    if tok.digit == "-":
                        c.setLineWidth(1.4)
                        c.line(tok.x - 4.0, y_note + 4.8, tok.x + 4.0, y_note + 4.8)
                        continue

                    c.setFont(sans_bold, 13.6)
                    c.drawCentredString(tok.x, y_note, tok.digit)

                    if tok.accidental:
                        c.setFont(sans_bold, 8.2)
                        c.drawRightString(tok.x - 4.3, y_note + 4.8, tok.accidental)

                    if tok.dotted:
                        c.circle(tok.x + 6.3, y_note + 4.8, 1.35, stroke=0, fill=1)

                    if tok.octave > 0:
                        for od in range(min(3, tok.octave)):
                            c.circle(
                                tok.x,
                                y_note + 15.0 + od * 3.3,
                                1.28,
                                stroke=0,
                                fill=1,
                            )

                    if tok.octave < 0:
                        low_base_y = y_note - 4.2 - (tok.underlines * 2.7)
                        for od in range(min(3, abs(tok.octave))):
                            c.circle(
                                tok.x,
                                low_base_y - od * 3.3,
                                1.28,
                                stroke=0,
                                fill=1,
                            )

                    if tok.lyric:
                        lyr = tok.lyric
                        font_sz = 10.6 if len(lyr) <= 2 else max(7.5, 11.4 - len(lyr) * 0.85)
                        c.setFont(sans_reg, font_sz)
                        c.setFillColorRGB(0.06, 0.06, 0.06)
                        c.drawCentredString(tok.x, y_note - 20.5, lyr)

                # 2. 绘制拍内连写下划减时线
                c.setStrokeColorRGB(0.04, 0.04, 0.04)
                c.setLineWidth(0.95)
                for level, y_off in ((1, -2.7), (2, -5.3)):
                    idx_t = 0
                    n_toks = len(b_tokens)
                    while idx_t < n_toks:
                        tk = b_tokens[idx_t]
                        if tk.underlines < level:
                            idx_t += 1
                            continue
                        run_start = idx_t
                        run_beat = tk.beat_idx
                        while (
                            idx_t + 1 < n_toks
                            and b_tokens[idx_t + 1].beat_idx == run_beat
                            and b_tokens[idx_t + 1].underlines >= level
                        ):
                            idx_t += 1
                        run_end = idx_t
                        x_left = b_tokens[run_start].x - 4.4
                        x_right = b_tokens[run_end].x + (
                            6.6 if b_tokens[run_end].dotted else 4.4
                        )
                        c.line(x_left, y_note + y_off, x_right, y_note + y_off)
                        idx_t += 1

                # 3. 绘制小节线（全曲末尾绘制左细右粗终止线 ||）
                c.setStrokeColorRGB(0.08, 0.08, 0.08)
                if is_final_bar:
                    c.setLineWidth(0.85)
                    c.line(bar_end_x - 3.3, y_note - 5.2, bar_end_x - 3.3, y_note + 14.5)
                    c.setLineWidth(2.3)
                    c.line(bar_end_x, y_note - 5.2, bar_end_x, y_note + 14.5)
                else:
                    c.setLineWidth(0.88)
                    c.line(bar_end_x, y_note - 5.2, bar_end_x, y_note + 14.5)

                cur_bar_x = bar_end_x

        # 绘制连音线 / 圆滑线 (Tie & Slur)
        c.setStrokeColorRGB(0.06, 0.06, 0.06)
        for _, group_toks in arc_groups.items():
            if len(group_toks) < 2:
                continue
            t_first = group_toks[0]
            t_last = group_toks[-1]

            if (
                t_first.page_idx == p_idx
                and t_last.page_idx == p_idx
                and t_first.row_idx == t_last.row_idx
            ):
                max_oct = max(max(0, t.octave) for t in group_toks)
                y_arc = t_first.y_note + 14.8 + max_oct * 3.3
                _draw_arc_between(c, t_first.x, y_arc, t_last.x, y_arc)
            else:
                if t_first.page_idx == p_idx:
                    _, r_right = row_x_bounds[t_first.row_idx]
                    y_a1 = t_first.y_note + 14.8 + max(0, t_first.octave) * 3.3
                    _draw_arc_between(
                        c,
                        t_first.x,
                        y_a1,
                        min(r_right - 2.0, t_first.x + 24.0),
                        y_a1 + 2.2,
                        peak_offset=4.2,
                    )
                if t_last.page_idx == p_idx:
                    r_left, _ = row_x_bounds[t_last.row_idx]
                    y_a2 = t_last.y_note + 14.8 + max(0, t_last.octave) * 3.3
                    _draw_arc_between(
                        c,
                        max(r_left + 2.0, t_last.x - 24.0),
                        y_a2 + 2.2,
                        t_last.x,
                        y_a2,
                        peak_offset=4.2,
                    )

        # 单页曲谱保持底部纯净留白（与参考图一致），多页曲谱显示页码
        if total_pages > 1:
            c.setFillColorRGB(0.45, 0.45, 0.45)
            c.setFont(serif_reg, 8.8)
            c.drawCentredString(page_w * 0.5, 24.0, f"{p_idx + 1} / {total_pages}")

        c.showPage()

    c.save()
    return output_pdf_path


def render_pdf_to_png_bytes_list(
    pdf_path: Path,
    max_pages: int = 6,
    scale: float = 2.0,
) -> List[bytes]:
    """使用 pypdfium2 将简谱 PDF 渲染为高清 PNG 字节列表供页面预览"""
    pdf_path = Path(pdf_path)
    if not pdf_path.exists():
        return []

    import pypdfium2 as pdfium

    images_bytes: List[bytes] = []
    pdf_doc = pdfium.PdfDocument(str(pdf_path))
    try:
        n_pages = min(len(pdf_doc), max_pages)
        for i in range(n_pages):
            page = pdf_doc[i]
            bitmap = page.render(scale=scale)
            pil_img = bitmap.to_pil()
            buf = io.BytesIO()
            pil_img.save(buf, format="PNG")
            images_bytes.append(buf.getvalue())
            page.close()
    finally:
        pdf_doc.close()

    return images_bytes
