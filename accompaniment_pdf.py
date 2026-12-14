# -*- coding: utf-8 -*-
"""
accompaniment_pdf.py
路线 A 可选伴奏谱矢量渲染与 MusicXML 导出引擎：
1. 吉他弹唱六线谱 PDF + MusicXML（自动扒和弦 + 智能变调夹 Capo 选调 + 顶部和弦按法方格图 + 六线谱 TAB 伴奏 + 简谱旋律与歌词同步对齐）
2. 钢琴弹唱伴奏谱 PDF + MusicXML（支持「五线谱高低音大谱表 + 和弦 + 歌词 (+可选简谱提示)」与「双手简谱钢琴弹唱谱」两种模式）
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from chord_engine import (
    PITCH_NAMES_FLAT,
    PITCH_NAMES_SHARP,
    ChordEvent,
    GuitarVoicing,
    choose_guitar_capo,
    build_shared_bass_line,
    classify_bar_sections,
    estimate_song_chords_by_bar,
    generate_piano_lh_events_for_bar,
    generate_piano_rh_comp_events_for_bar,
    get_guitar_voicing,
    label_score_sections,
    parse_key_tonic_pc,
    section_caption,
)
from jianpu_pdf import (
    JianpuToken,
    _build_jianpu_measures,
    _choose_optimal_base_do_midi,
    _draw_arc_between,
    _ensure_chinese_fonts,
    _midi_to_jianpu_pitch,
    _parse_jianpu_do_key,
    build_compact_quantized_bars_with_orig_indices,
)


# ==============================================================================
# 通用简谱单行局部绘制辅助（供吉他谱下方旋律与双手简谱钢琴谱复用）
# ==============================================================================

def _draw_jianpu_tokens_in_bar(
    c,
    b_tokens: Sequence[JianpuToken],
    y_note: float,
    sans_reg: str,
    sans_bold: str,
    draw_lyrics: bool = True,
    lyric_y_offset: float = -18.5,
    font_scale: float = 0.94,
    fill_rgb: Tuple[float, float, float] = (0.04, 0.04, 0.04),
) -> None:
    digit_sz = 13.2 * font_scale
    acc_sz = 7.8 * font_scale

    for tok in b_tokens:
        c.setFillColorRGB(*fill_rgb)
        c.setStrokeColorRGB(*fill_rgb)

        if tok.digit == "-":
            c.setLineWidth(1.25 * font_scale)
            c.line(tok.x - 3.6, y_note + 4.4 * font_scale, tok.x + 3.6, y_note + 4.4 * font_scale)
            continue

        c.setFont(sans_bold, digit_sz)
        c.drawCentredString(tok.x, y_note, tok.digit)

        if tok.accidental:
            c.setFont(sans_bold, acc_sz)
            c.drawRightString(tok.x - 4.0 * font_scale, y_note + 4.5 * font_scale, tok.accidental)

        if tok.dotted:
            c.circle(tok.x + 5.8 * font_scale, y_note + 4.4 * font_scale, 1.25 * font_scale, stroke=0, fill=1)

        if tok.octave > 0:
            for od in range(min(3, tok.octave)):
                c.circle(
                    tok.x,
                    y_note + (14.2 + od * 3.1) * font_scale,
                    1.18 * font_scale,
                    stroke=0,
                    fill=1,
                )

        if tok.octave < 0:
            low_base_y = y_note - 3.9 * font_scale - (tok.underlines * 2.5 * font_scale)
            for od in range(min(3, abs(tok.octave))):
                c.circle(
                    tok.x,
                    low_base_y - od * 3.0 * font_scale,
                    1.18 * font_scale,
                    stroke=0,
                    fill=1,
                )

        if draw_lyrics and tok.lyric:
            lyr = tok.lyric
            l_sz = (10.2 if len(lyr) <= 2 else max(7.2, 10.8 - len(lyr) * 0.8)) * font_scale
            c.setFont(sans_reg, l_sz)
            c.setFillColorRGB(0.06, 0.06, 0.06)
            c.drawCentredString(tok.x, y_note + lyric_y_offset, lyr)

    # 拍内连写减时线
    c.setStrokeColorRGB(0.04, 0.04, 0.04)
    c.setLineWidth(0.88 * font_scale)
    for level, y_off in ((1, -2.5 * font_scale), (2, -4.9 * font_scale)):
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
            x_left = b_tokens[run_start].x - 4.0 * font_scale
            x_right = b_tokens[run_end].x + (6.0 if b_tokens[run_end].dotted else 4.0) * font_scale
            c.line(x_left, y_note + y_off, x_right, y_note + y_off)
            idx_t += 1


# ==============================================================================
# 一、吉他弹唱六线谱 PDF 渲染器（和弦图 + 变调夹选调 + 六线谱 TAB + 简谱歌词）
# ==============================================================================

def _draw_guitar_chord_diagram(
    c,
    x_left: float,
    y_top: float,
    voicing: GuitarVoicing,
    sans_bold: str,
    box_w: float = 34.0,
    box_h: float = 36.0,
) -> None:
    """绘制标准直立 6弦 × 4品 吉他和弦指法方格图"""
    c.saveState()
    c.setStrokeColorRGB(0.08, 0.08, 0.08)
    c.setFillColorRGB(0.05, 0.05, 0.05)

    # 和弦名称
    c.setFont(sans_bold, 9.8)
    c.drawCentredString(x_left + box_w * 0.5, y_top + 9.5, voicing.name)

    str_gap = box_w / 5.0
    fret_gap = box_h / 4.0

    # 顶部品丝（第1品画粗弦枕，高把位画细线并标注起始品数如 3fr）
    if voicing.base_fret <= 1:
        c.setLineWidth(2.2)
        c.line(x_left, y_top, x_left + box_w, y_top)
    else:
        c.setLineWidth(0.75)
        c.line(x_left, y_top, x_left + box_w, y_top)
        c.setFont(sans_bold, 6.8)
        c.drawRightString(x_left - 2.2, y_top - fret_gap * 0.72, f"{voicing.base_fret}fr")

    # 其余 4 条横品线
    c.setLineWidth(0.65)
    for f_i in range(1, 5):
        fy = y_top - f_i * fret_gap
        c.line(x_left, fy, x_left + box_w, fy)

    # 6 条竖琴弦 (左=6弦低音E -> 右=1弦高音E)
    for s_i in range(6):
        sx = x_left + s_i * str_gap
        c.line(sx, y_top, sx, y_top - box_h)

    # 绘制大横按 Barre 横条
    if voicing.barre is not None:
        b_fret, s_from_1, s_to_6 = voicing.barre
        rel_f = b_fret - voicing.base_fret + 1
        if 1 <= rel_f <= 4:
            # string 编号转换：1弦 -> index 5, 6弦 -> index 0
            idx_left = 6 - max(s_from_1, s_to_6)
            idx_right = 6 - min(s_from_1, s_to_6)
            bx1 = x_left + idx_left * str_gap
            bx2 = x_left + idx_right * str_gap
            by = y_top - (rel_f - 0.5) * fret_gap
            c.setLineWidth(3.2)
            c.line(bx1, by, bx2, by)

    # 绘制每根弦的闷音 'x'、空弦 'o' 或按弦实心圆点
    c.setLineWidth(0.75)
    for s_idx, fret_val in enumerate(voicing.frets):
        sx = x_left + s_idx * str_gap
        mark_y = y_top + 3.8
        if fret_val < 0:
            # 'x'
            d = 1.9
            c.line(sx - d, mark_y - d, sx + d, mark_y + d)
            c.line(sx - d, mark_y + d, sx + d, mark_y - d)
        elif fret_val == 0:
            # 'o'
            c.circle(sx, mark_y, 1.9, stroke=1, fill=0)
        else:
            rel_f = fret_val - voicing.base_fret + 1
            if 1 <= rel_f <= 4:
                by = y_top - (rel_f - 0.5) * fret_gap
                c.circle(sx, by, 2.35, stroke=0, fill=1)

    c.restoreState()


def _count_intro_bars(bound_notes: Sequence, bpm: float, downbeat_offset_sec: float) -> int:
    """人声进来之前的完整小节数。不足两小节就不单独提示。"""
    starts = [float(n.start_sec) for n in bound_notes if getattr(n, "lyric", None)]
    if not starts:
        return 0
    bar_sec = 240.0 / max(30.0, float(bpm))
    count = int((min(starts) - float(downbeat_offset_sec)) / bar_sec)
    return count if count >= 2 else 0


def _section_names(measures: Sequence[Sequence]) -> List[str]:
    lyrics = [
        "".join((tok.lyric or "") for tok in bar if getattr(tok, "digit", "0") != "0")
        for bar in measures
    ]
    return label_score_sections(lyrics)


def _leading_intro_caption(bar_sections: Sequence[str]) -> str:
    n = 0
    for section in bar_sections:
        if section == "intro":
            n += 1
        else:
            break
    return f"    含前奏 {n} 小节" if n else ""


def _piano_score_name(ensemble_role: str) -> str:
    if ensemble_role == "comp":
        return "钢琴合奏伴奏谱"
    if ensemble_role == "bass":
        return "钢琴低音分谱"
    return "钢琴独奏弹唱谱"


def _piano_role_tag(ensemble_role: str) -> str:
    if ensemble_role == "comp":
        return "合奏伴奏 · 右手和弦，左手与贝斯同音 · "
    if ensemble_role == "bass":
        return "合奏低音 · "
    return "独奏弹唱 · "


def _draw_tab_measure_pattern(
    c,
    bar_x0: float,
    bar_w: float,
    tab_top_y: float,
    line_gap: float,
    bar_chords: Sequence[ChordEvent],
    semitone_shift: int,
    prefer_flats: bool,
    guitar_style: str,
    sans_bold: str,
    section: str = "verse",
    ensemble_role: str = "solo",
    show_section_label: bool = False,
) -> None:
    """
    在单个 4/4 小节六线谱上绘制吉他伴奏型 + 和弦名称 + 下方节奏符干与八分连梁：
    - fingerpick (分解琶音): 经典 8 八分音符 [根音弦, 3弦, 2弦, 3弦, 1弦, 3弦, 2弦, 3弦] 真实品格数字
    - strum (民谣扫弦): 经典 '↓  ↓↑  ↑↓↑' 扫弦箭头与符干连梁
    """
    inner_pad = min(11.0, max(7.0, bar_w * 0.07))
    span_w = max(20.0, bar_w - 2.0 * inner_pad)
    tab_bottom_y = tab_top_y - 5.0 * line_gap
    stem_bottom_y = tab_bottom_y - 9.5

    c.saveState()
    # 1. 小节上方和弦符号
    for ce in bar_chords:
        sym = ce.format_symbol(semitone_shift=semitone_shift, prefer_flats=prefer_flats)
        cx = bar_x0 + inner_pad + span_w * ((ce.in_bar_beat + 0.35) / 4.0)
        c.setFillColorRGB(0.05, 0.05, 0.05)
        c.setFont(sans_bold, 8.0 if len(sym) > 6 else (9.0 if len(sym) > 4 else 10.4))
        c.drawCentredString(cx, tab_top_y + 7.5, sym)

    # 将整小节展开为 8 个八分音符槽位 (0..7)
    chord_at_eighth: List[ChordEvent] = []
    for e_idx in range(8):
        beat_pos = e_idx * 0.5
        active_ce = bar_chords[0]
        for ce in bar_chords:
            if beat_pos >= ce.in_bar_beat:
                active_ce = ce
        chord_at_eighth.append(active_ce)

    slot_xs = [bar_x0 + inner_pad + span_w * ((k + 0.45) / 8.0) for k in range(8)]

    if show_section_label:
        c.setFillColorRGB(0.35, 0.28, 0.12)
        c.setFont(sans_bold, 8.0)
        c.drawString(bar_x0 + 1.5, tab_top_y + 17.5, section_caption(section))

    if guitar_style == "strum":
        # 主歌留空拍，副歌用完整扫弦。槽位是八分音符 0..7。
        if section == "chorus":
            strum_plan = {0: "D", 2: "D", 3: "U", 5: "U", 6: "D", 7: "U"}
        else:
            strum_plan = {0: "D", 4: "D", 6: "U"}
        c.setStrokeColorRGB(0.10, 0.10, 0.10)
        for k, direction in strum_plan.items():
            sx = slot_xs[k]
            voicing = get_guitar_voicing(
                chord_at_eighth[k].format_symbol(semitone_shift, prefer_flats)
            )
            bass_s = voicing.bass_string_idx()  # 0=6弦 .. 5=1弦
            y_hi = tab_top_y - 0.2 * line_gap
            y_lo = tab_top_y - min(5.0, float(5 - bass_s) + 0.2) * line_gap if False else (tab_bottom_y + bass_s * line_gap)
            # 注：顶线为1弦(index 5)，底线为6弦(index 0)
            y_bass_line = tab_bottom_y + (0 if bass_s == 0 else (1 if bass_s == 1 else 2)) * line_gap
            c.setLineWidth(0.95)
            c.line(sx, y_bass_line, sx, y_hi)
            if direction == "D":
                # 向下扫弦(从低音6弦扫向高音1弦，视觉上箭头指向1弦上方或标准六线谱向上箭头)
                c.line(sx - 2.3, y_hi - 3.4, sx, y_hi + 0.4)
                c.line(sx + 2.3, y_hi - 3.4, sx, y_hi + 0.4)
            else:
                c.line(sx - 2.3, y_bass_line + 3.4, sx, y_bass_line - 0.4)
                c.line(sx + 2.3, y_bass_line + 3.4, sx, y_bass_line - 0.4)

            # 节奏短符干
            c.setLineWidth(0.75)
            c.line(sx, tab_bottom_y - 1.8, sx, stem_bottom_y)

        c.setLineWidth(1.3)
        for left, right in ((2, 3), (6, 7)):
            if left in strum_plan and right in strum_plan:
                c.line(slot_xs[left], stem_bottom_y, slot_xs[right], stem_bottom_y)
        if 5 in strum_plan and 6 not in strum_plan:
            c.line(slot_xs[5], stem_bottom_y, slot_xs[5] + 4.2, stem_bottom_y + 2.2)
        if 6 in strum_plan and 7 not in strum_plan:
            c.line(slot_xs[6], stem_bottom_y, slot_xs[6] + 4.2, stem_bottom_y + 2.2)

    else:
        # 经典抒情指弹分解琶音:
        # 单和弦整小节: [Bass, 3弦, 2弦, 3弦, 1弦, 3弦, 2弦, 3弦] (即 53231323 / 63231323)
        # 双和弦半小节: 前半 [Bass, 3弦, 2弦, 1弦], 后半 [Bass, 3弦, 2弦, 1弦]
        two_chords = len(bar_chords) >= 2
        for k in range(8):
            sx = slot_xs[k]
            voicing = get_guitar_voicing(
                chord_at_eighth[k].format_symbol(semitone_shift, prefer_flats)
            )
            bass_idx = voicing.bass_string_idx()  # 0=6弦, 1=5弦, 2=4弦

            if ensemble_role == "rhythm":
                # 合奏时低音交给钢琴，吉他只弹 3、2、1 弦。
                pattern_str_indices = [3, 4, 5, 4] if two_chords else [3, 4, 3, 5, 4, 3, 5, 3]
            elif two_chords:
                pattern_str_indices = [bass_idx, 3, 4, 5]
            else:
                pattern_str_indices = [bass_idx, 3, 4, 3, 5, 3, 4, 3]
            s_idx = pattern_str_indices[k % len(pattern_str_indices)]

            fret_num = max(0, voicing.frets[s_idx])
            # s_idx: 0=6弦(最底线) .. 5=1弦(最顶线)
            line_from_top = 5 - s_idx
            sy = tab_top_y - line_from_top * line_gap

            # 白底遮挡横线使品格数字清晰易读
            c.setFillColorRGB(1.0, 1.0, 1.0)
            c.rect(sx - 3.2, sy - 2.8, 6.4, 5.6, stroke=0, fill=1)

            c.setFillColorRGB(0.04, 0.04, 0.04)
            c.setFont(sans_bold, 7.6)
            c.drawCentredString(sx, sy - 2.5, str(fret_num))

            # 底部符干
            c.setStrokeColorRGB(0.12, 0.12, 0.12)
            c.setLineWidth(0.72)
            c.line(sx, tab_bottom_y - 2.0, sx, stem_bottom_y)

        # 每两拍(4个八分音符)一组连梁
        c.setStrokeColorRGB(0.08, 0.08, 0.08)
        c.setLineWidth(1.35)
        c.line(slot_xs[0], stem_bottom_y, slot_xs[3], stem_bottom_y)
        c.line(slot_xs[4], stem_bottom_y, slot_xs[7], stem_bottom_y)

    c.restoreState()


def build_guitar_tab_pdf(
    bound_notes: Sequence,
    song_title: str,
    bpm: float,
    key_label: str,
    output_pdf_path: Path,
    chords_by_bar: Sequence[Sequence[ChordEvent]],
    play_key_mode: str = "auto",
    guitar_style: str = "auto",
    singer: str = "",
    lyricist: str = "",
    composer: str = "",
    exact_bpm: Optional[float] = None,
    downbeat_offset_sec: float = 0.0,
    ensemble_role: str = "solo",
) -> Path:
    """
    渲染出版级《吉他弹唱六线谱》PDF：
    顶部自动排版原调/选调/变调夹提示、常用和弦按法方格图；
    每行 4 小节同步绘制：和弦标记 + 六线谱 TAB + 人声数字简谱 + 逐字对齐歌词。
    ensemble_role='rhythm' 时这是合奏里的节奏分谱，低音不写在六线上。
    """
    from reportlab.lib.pagesizes import A4
    from reportlab.pdfgen import canvas

    output_pdf_path = Path(output_pdf_path)
    output_pdf_path.parent.mkdir(parents=True, exist_ok=True)

    sans_reg, sans_bold, serif_reg = _ensure_chinese_fonts()
    bpm_int = max(30, min(240, int(round(float(bpm)))))

    measures, arc_groups, _, _ = _build_jianpu_measures(
        bound_notes=bound_notes,
        bpm=bpm_int,
        key_label=key_label,
        exact_bpm=exact_bpm,
        downbeat_offset_sec=downbeat_offset_sec,
    )
    bar_sections = _section_names(measures)
    n_bars = len(measures)
    if len(chords_by_bar) < n_bars:
        default_ce = ChordEvent(0, 4, 0, "")
        chords_by_bar = list(chords_by_bar) + [[default_ce]] * (n_bars - len(chords_by_bar))

    orig_disp, play_disp, capo_fret, semi_shift, prefer_flats = choose_guitar_capo(
        key_label=key_label,
        play_key_mode=play_key_mode,
        chords_by_bar=chords_by_bar,
    )
    resolved_style = (
        ("strum" if bpm_int >= 112 else "fingerpick")
        if guitar_style == "auto"
        else guitar_style
    )

    # 统计全曲实际用到的不重复和弦（按出现频次取前 8 个展示在谱头和弦图区）
    chord_counts: Dict[str, int] = {}
    for b_ces in chords_by_bar[:n_bars]:
        for ce in b_ces:
            sym = ce.format_symbol(semitone_shift=semi_shift, prefer_flats=prefer_flats)
            chord_counts[sym] = chord_counts.get(sym, 0) + 1
    top_chord_names = [
        k for k, _ in sorted(chord_counts.items(), key=lambda kv: (-kv[1], kv[0]))[:8]
    ]

    page_w, page_h = A4
    margin_l = 44.0
    margin_r = 44.0
    usable_w = page_w - margin_l - margin_r
    bars_per_row = 4
    tab_line_gap = 5.4
    system_step_h = 114.0  # 每套“和弦+六线谱+简谱+歌词”总行距

    rows_of_bars: List[List[Tuple[int, List[JianpuToken]]]] = []
    for i in range(0, n_bars, bars_per_row):
        rows_of_bars.append(
            [(b_i, measures[b_i]) for b_i in range(i, min(n_bars, i + bars_per_row))]
        )

    first_page_top_tab_y = page_h - (196.0 if top_chord_names else 142.0)
    other_page_top_tab_y = page_h - 68.0
    bottom_limit_y = 92.0

    pages_plan: List[List[Tuple[int, float, List[Tuple[int, List[JianpuToken]]]]]] = []
    cur_rows: List[Tuple[int, float, List[Tuple[int, List[JianpuToken]]]]] = []
    cur_y = first_page_top_tab_y

    for r_idx, r_bars in enumerate(rows_of_bars):
        if cur_y < bottom_limit_y and cur_rows:
            pages_plan.append(cur_rows)
            cur_rows = []
            cur_y = other_page_top_tab_y
        cur_rows.append((r_idx, cur_y, r_bars))
        cur_y -= system_step_h
    if cur_rows:
        pages_plan.append(cur_rows)

    total_pages = max(1, len(pages_plan))
    c = canvas.Canvas(str(output_pdf_path), pagesize=A4)
    c.setTitle(f"{song_title} - 吉他弹唱六线谱")

    row_x_bounds: Dict[int, Tuple[float, float]] = {}

    # 预计算所有简谱音符坐标
    for p_idx, p_rows in enumerate(pages_plan):
        for r_idx, tab_top_y, r_bars in p_rows:
            y_jianpu = tab_top_y - 5.0 * tab_line_gap - 27.5
            bar_weights = [
                max(4.0, sum(t.weight for t in b_toks) + 0.6)
                for _, b_toks in r_bars
            ]
            sum_bw = sum(bar_weights) or 1.0
            cur_bx = margin_l
            row_x_bounds[r_idx] = (margin_l, margin_l + usable_w)

            for (_, b_toks), bw in zip(r_bars, bar_weights):
                bar_w = usable_w * (bw / sum_bw)
                inner_pad = min(11.0, max(7.0, bar_w * 0.07))
                avail_w = max(10.0, bar_w - 2.0 * inner_pad)
                tot_tw = sum(t.weight for t in b_toks) or 1.0
                tx = cur_bx + inner_pad
                for tok in b_toks:
                    sw = avail_w * (tok.weight / tot_tw)
                    tok.page_idx = p_idx
                    tok.row_idx = r_idx
                    tok.x = tx + sw * 0.46
                    tok.y_note = y_jianpu
                    tx += sw
                cur_bx += bar_w

    # 逐页绘制
    prev_section = ""
    for p_idx, p_rows in enumerate(pages_plan):
        if p_idx == 0:
            # 谱头标题与变调夹参数栏
            c.setFillColorRGB(0.04, 0.04, 0.04)
            c.setFont(sans_bold, 21.0)
            c.drawCentredString(page_w * 0.5, page_h - 48.0, song_title)
            c.setFont(serif_reg, 10.2)
            c.setFillColorRGB(0.25, 0.25, 0.25)
            style_label = "民谣扫弦版" if resolved_style == "strum" else "抒情指弹分解版"
            if ensemble_role == "rhythm":
                style_label = f"合奏节奏分谱 · {style_label}"
            else:
                style_label = f"独奏弹唱谱 · {style_label}"
            c.drawCentredString(page_w * 0.5, page_h - 65.0, f"【吉他六线谱 · {style_label}】")

            c.setFillColorRGB(0.05, 0.05, 0.05)
            c.setFont(sans_bold, 10.8)
            capo_txt = f"变调夹：{capo_fret} 品 (Capo {capo_fret})" if capo_fret > 0 else "变调夹：免夹 (Capo 0)"
            c.drawString(
                margin_l,
                page_h - 88.0,
                f"原调：1 = {orig_disp}    选调：1 = {play_disp}    {capo_txt}",
            )
            c.setFont(sans_bold, 10.4)
            intro_txt = _leading_intro_caption(bar_sections)
            c.drawString(margin_l, page_h - 104.0, f"拍号：4/4    速度：♩ = {bpm_int}{intro_txt}")

            if (singer or "").strip():
                c.setFont(serif_reg, 10.6)
                c.drawCentredString(page_w * 0.5, page_h - 104.0, f"演唱：{singer.strip()}")

            rights: List[str] = []
            if (lyricist or "").strip():
                rights.append(f"作词：{lyricist.strip()}")
            if (composer or "").strip():
                rights.append(f"作曲：{composer.strip()}")
            if rights:
                c.setFont(serif_reg, 10.5)
                max_rw = max(c.stringWidth(rl, serif_reg, 10.5) for rl in rights)
                rx = page_w - margin_r - max_rw
                for idx_r, rl in enumerate(rights):
                    c.drawString(rx, page_h - 88.0 - idx_r * 15.5, rl)

            # 顶部常用和弦按法方格图阵列
            if top_chord_names:
                n_ch = len(top_chord_names)
                box_w = 32.0
                gap_w = min(28.0, max(12.0, (usable_w - n_ch * box_w) / max(1, n_ch)))
                tot_row_w = n_ch * box_w + (n_ch - 1) * gap_w
                start_cx = margin_l + (usable_w - tot_row_w) * 0.5
                diag_top_y = page_h - 129.0
                for idx_c, ch_sym in enumerate(top_chord_names):
                    voicing = get_guitar_voicing(ch_sym)
                    _draw_guitar_chord_diagram(
                        c,
                        x_left=start_cx + idx_c * (box_w + gap_w),
                        y_top=diag_top_y,
                        voicing=voicing,
                        sans_bold=sans_bold,
                        box_w=box_w,
                        box_h=34.0,
                    )
        else:
            c.setFillColorRGB(0.35, 0.35, 0.35)
            c.setFont(serif_reg, 9.2)
            c.drawString(
                margin_l,
                page_h - 34.0,
                f"{song_title} — 吉他弹唱谱 (选调 1={play_disp}, Capo {capo_fret})",
            )

        # 绘制本页每行（6线 TAB + 简谱旋律 + 歌词）
        for r_idx, tab_top_y, r_bars in p_rows:
            tab_bottom_y = tab_top_y - 5.0 * tab_line_gap
            y_jianpu = tab_bottom_y - 27.5

            # 1. 绘制 6 条水平吉他弦线与左侧竖排 T A B 字样
            c.setStrokeColorRGB(0.18, 0.18, 0.18)
            c.setLineWidth(0.58)
            for s_line in range(6):
                ly = tab_top_y - s_line * tab_line_gap
                c.line(margin_l, ly, margin_l + usable_w, ly)

            # 行首左侧连接竖线 + T A B 标识
            c.setStrokeColorRGB(0.08, 0.08, 0.08)
            c.setLineWidth(0.95)
            c.line(margin_l, tab_top_y, margin_l, y_jianpu - 4.5)

            c.setFillColorRGB(0.12, 0.12, 0.12)
            c.setFont(sans_bold, 7.8)
            for ch_idx, letter_t in enumerate(("T", "A", "B")):
                c.drawCentredString(
                    margin_l + 6.0,
                    tab_top_y - 6.8 - ch_idx * 8.2,
                    letter_t,
                )

            bar_weights = [
                max(4.0, sum(t.weight for t in b_toks) + 0.6)
                for _, b_toks in r_bars
            ]
            sum_bw = sum(bar_weights) or 1.0
            cur_bx = margin_l

            for i_in_row, ((b_idx, b_toks), bw) in enumerate(zip(r_bars, bar_weights)):
                bar_w = usable_w * (bw / sum_bw)
                bar_end_x = cur_bx + bar_w
                is_final_bar = b_idx == (n_bars - 1)

                # 首小节避开左侧 TAB 字母留出小偏移
                eff_x0 = cur_bx + (11.0 if i_in_row == 0 else 0.0)
                eff_w = bar_w - (11.0 if i_in_row == 0 else 0.0)

                section = bar_sections[b_idx] if b_idx < len(bar_sections) else "verse"
                _draw_tab_measure_pattern(
                    c=c,
                    bar_x0=eff_x0,
                    bar_w=eff_w,
                    tab_top_y=tab_top_y,
                    line_gap=tab_line_gap,
                    bar_chords=chords_by_bar[b_idx],
                    semitone_shift=semi_shift,
                    prefer_flats=prefer_flats,
                    guitar_style=resolved_style,
                    sans_bold=sans_bold,
                    section=section,
                    ensemble_role=ensemble_role,
                    show_section_label=(section != prev_section),
                )
                prev_section = section

                _draw_jianpu_tokens_in_bar(
                    c=c,
                    b_tokens=b_toks,
                    y_note=y_jianpu,
                    sans_reg=sans_reg,
                    sans_bold=sans_bold,
                    draw_lyrics=True,
                    lyric_y_offset=-18.0,
                    font_scale=0.92,
                )

                # 绘制小节线（同时穿过 TAB 与下方简谱）
                c.setStrokeColorRGB(0.10, 0.10, 0.10)
                if is_final_bar:
                    c.setLineWidth(0.8)
                    c.line(bar_end_x - 3.0, tab_top_y, bar_end_x - 3.0, tab_bottom_y)
                    c.line(bar_end_x - 3.0, y_jianpu - 4.5, bar_end_x - 3.0, y_jianpu + 13.0)
                    c.setLineWidth(2.2)
                    c.line(bar_end_x, tab_top_y, bar_end_x, tab_bottom_y)
                    c.line(bar_end_x, y_jianpu - 4.5, bar_end_x, y_jianpu + 13.0)
                else:
                    c.setLineWidth(0.8)
                    c.line(bar_end_x, tab_top_y, bar_end_x, tab_bottom_y)
                    c.line(bar_end_x, y_jianpu - 4.5, bar_end_x, y_jianpu + 13.0)

                cur_bx = bar_end_x

        # 绘制简谱连音线
        c.setStrokeColorRGB(0.08, 0.08, 0.08)
        for _, g_toks in arc_groups.items():
            if len(g_toks) < 2:
                continue
            tf, tl = g_toks[0], g_toks[-1]
            if tf.page_idx == p_idx and tl.page_idx == p_idx and tf.row_idx == tl.row_idx:
                max_oct = max(max(0, t.octave) for t in g_toks)
                ya = tf.y_note + 13.5 + max_oct * 2.9
                _draw_arc_between(c, tf.x, ya, tl.x, ya, peak_offset=5.2)

        if total_pages > 1:
            c.setFillColorRGB(0.45, 0.45, 0.45)
            c.setFont(serif_reg, 8.8)
            c.drawCentredString(page_w * 0.5, 22.0, f"{p_idx + 1} / {total_pages}")

        c.showPage()

    c.save()
    return output_pdf_path


# ==============================================================================
# 二、钢琴弹唱伴奏谱 PDF 渲染器（支持「五线谱大谱表」与「双手简谱」两种模式）
# ==============================================================================

_PC_TO_DIATONIC_SHARP = [
    (0, ""), (0, "#"), (1, ""), (1, "#"), (2, ""), (3, ""),
    (3, "#"), (4, ""), (4, "#"), (5, ""), (5, "#"), (6, ""),
]
_PC_TO_DIATONIC_FLAT = [
    (0, ""), (1, "b"), (1, ""), (2, "b"), (2, ""), (3, ""),
    (4, "b"), (4, ""), (5, "b"), (5, ""), (6, "b"), (6, ""),
]


def _midi_to_staff_step(midi_pitch: int, prefer_flats: bool) -> Tuple[int, str]:
    """
    将 MIDI 音高转换为绝对七声音级步数 diatonic_step (中央 C4 = MIDI 60 -> step = 28) 及临时升降号:
    高音谱表底线 E4 = step 30；低音谱表底线 G2 = step 18。
    每相差 1 个 step 对应五线谱上相邻线/间（半个线距 line_space * 0.5）。
    """
    octave = (int(midi_pitch) // 12) - 1
    pc = int(midi_pitch) % 12
    deg, acc = (_PC_TO_DIATONIC_FLAT if prefer_flats else _PC_TO_DIATONIC_SHARP)[pc]
    return octave * 7 + deg, acc


def _draw_piano_brace_and_clefs(
    c,
    x_left: float,
    treble_bottom_y: float,
    bass_bottom_y: float,
    line_sp: float,
    sans_bold: str,
) -> None:
    """绘制大谱表左侧连接竖线、花括号、高音 G 谱号与低音 F 谱号矢量图形"""
    treble_top_y = treble_bottom_y + 4.0 * line_sp
    bass_top_y = bass_bottom_y + 4.0 * line_sp

    c.saveState()
    c.setStrokeColorRGB(0.06, 0.06, 0.06)
    c.setFillColorRGB(0.06, 0.06, 0.06)

    # 大谱表左侧总竖线与双弧花括号
    c.setLineWidth(1.1)
    c.line(x_left, bass_bottom_y, x_left, treble_top_y)
    mid_y = 0.5 * (treble_top_y + bass_bottom_y)
    c.setLineWidth(1.25)
    c.bezier(x_left - 1.5, treble_top_y, x_left - 7.5, treble_top_y - 10.0, x_left - 2.0, mid_y + 8.0, x_left - 7.2, mid_y)
    c.bezier(x_left - 7.2, mid_y, x_left - 2.0, mid_y - 8.0, x_left - 7.5, bass_bottom_y + 10.0, x_left - 1.5, bass_bottom_y)

    # 矢量绘制高音谱号 (Treble G-Clef，围绕第2线 G4 = treble_bottom_y + line_sp)
    gx = x_left + 11.5
    gy = treble_bottom_y + line_sp
    c.setLineWidth(1.35)
    # 主干竖轴与底部尾钩
    c.bezier(gx + 1.5, treble_top_y + 5.5, gx - 2.0, treble_top_y + 1.0, gx + 0.5, treble_bottom_y - 4.0, gx - 1.5, treble_bottom_y - 6.0)
    c.circle(gx - 2.6, treble_bottom_y - 5.5, 1.4, stroke=0, fill=1)
    # 上环与围绕 G4 线的螺旋肚
    c.bezier(gx + 1.5, treble_top_y + 5.5, gx + 6.0, treble_top_y + 1.0, gx - 5.5, gy + 7.5, gx - 4.8, gy + 1.0)
    c.bezier(gx - 4.8, gy + 1.0, gx - 4.2, treble_bottom_y - 1.8, gx + 5.6, treble_bottom_y - 0.8, gx + 4.8, gy + 2.5)
    c.bezier(gx + 4.8, gy + 2.5, gx + 4.0, gy + 5.6, gx - 1.8, gy + 4.2, gx - 1.0, gy + 0.5)

    # 矢量绘制低音谱号 (Bass F-Clef，围绕第4线 F3 = bass_bottom_y + 3 * line_sp)
    fx = x_left + 9.5
    fy = bass_bottom_y + 3.0 * line_sp
    c.circle(fx - 1.2, fy, 2.1, stroke=0, fill=1)
    c.setLineWidth(1.45)
    c.bezier(fx - 1.2, fy, fx - 0.5, fy + 6.5, fx + 7.2, fy + 5.5, fx + 6.8, fy - 1.0)
    c.bezier(fx + 6.8, fy - 1.0, fx + 6.2, bass_bottom_y + 4.5, fx + 0.5, bass_bottom_y + 1.0, fx - 2.5, bass_bottom_y + 0.5)
    # 第4线上下两个圆点
    c.circle(fx + 9.4, fy + line_sp * 0.45, 1.15, stroke=0, fill=1)
    c.circle(fx + 9.4, fy - line_sp * 0.45, 1.15, stroke=0, fill=1)

    c.restoreState()


def _draw_five_line_note_or_rest(
    c,
    x: float,
    staff_bottom_y: float,
    bottom_line_step: int,
    line_sp: float,
    dur_ticks: int,
    is_rest: bool,
    pitches_midi: Sequence[int],
    prefer_flats: bool,
    sans_bold: str,
    stem_dir: int = 1,
) -> Tuple[float, float]:
    """
    在五线谱上绘制单个音符（或柱式和弦音符组）及加线、符干、符尾/休止符。
    返回 (stem_x, stem_tip_y) 供八分音符连梁使用。
    """
    half_sp = line_sp * 0.5
    c.saveState()
    c.setStrokeColorRGB(0.04, 0.04, 0.04)
    c.setFillColorRGB(0.04, 0.04, 0.04)

    if is_rest or not pitches_midi:
        mid_y = staff_bottom_y + 2.0 * line_sp
        if dur_ticks >= 16:
            c.rect(x - 3.5, staff_bottom_y + 3.0 * line_sp - 2.2, 7.0, 2.2, stroke=0, fill=1)
        elif dur_ticks >= 8:
            c.rect(x - 3.5, mid_y, 7.0, 2.2, stroke=0, fill=1)
        elif dur_ticks >= 4:
            # 四分休止符折线
            c.setLineWidth(1.2)
            c.line(x - 1.5, mid_y + 5.5, x + 2.0, mid_y + 2.0)
            c.line(x + 2.0, mid_y + 2.0, x - 1.8, mid_y - 1.0)
            c.line(x - 1.8, mid_y - 1.0, x + 1.5, mid_y - 4.8)
        else:
            # 八分/十六分休止符
            c.setLineWidth(1.0)
            c.circle(x - 1.2, mid_y + 2.2, 1.3, stroke=0, fill=1)
            c.line(x - 0.5, mid_y + 2.2, x + 1.8, mid_y + 3.5)
            c.line(x + 1.8, mid_y + 3.5, x - 0.8, mid_y - 4.2)
        c.restoreState()
        return x, mid_y

    is_hollow = dur_ticks >= 8
    is_whole = dur_ticks >= 16
    is_dotted = dur_ticks in (3, 6, 12)

    ys: List[float] = []
    for pm in pitches_midi:
        step, acc = _midi_to_staff_step(pm, prefer_flats)
        rel_steps = step - bottom_line_step
        ny = staff_bottom_y + rel_steps * half_sp
        ys.append(ny)

        # 上下加线 (Ledger lines: rel_steps <= -2 或 >= 10)
        c.setLineWidth(0.75)
        if rel_steps <= -2:
            for ls in range(-2, rel_steps - 1, -2):
                ly = staff_bottom_y + ls * half_sp
                c.line(x - 4.8, ly, x + 4.8, ly)
        elif rel_steps >= 10:
            for ls in range(10, rel_steps + 1, 2):
                ly = staff_bottom_y + ls * half_sp
                c.line(x - 4.8, ly, x + 4.8, ly)

        # 绘制符头
        c.saveState()
        c.translate(x, ny)
        c.rotate(18)
        if is_hollow:
            c.setLineWidth(1.15)
            c.ellipse(-3.1, -2.15, 3.1, 2.15, stroke=1, fill=0)
        else:
            c.ellipse(-3.0, -2.1, 3.0, 2.1, stroke=0, fill=1)
        c.restoreState()

        if acc:
            c.setFont(sans_bold, 7.2)
            c.drawRightString(x - 4.4, ny - 2.4, acc)

        if is_dotted:
            c.circle(x + 5.3, ny + 1.0, 1.15, stroke=0, fill=1)

    min_y, max_y = min(ys), max(ys)
    stem_x = x + (2.7 if stem_dir > 0 else -2.7)
    stem_tip_y = (max_y + 16.5) if stem_dir > 0 else (min_y - 16.5)

    if not is_whole:
        c.setLineWidth(0.88)
        if stem_dir > 0:
            c.line(stem_x, min_y, stem_x, stem_tip_y)
        else:
            c.line(stem_x, max_y, stem_x, stem_tip_y)

    c.restoreState()
    return stem_x, stem_tip_y


def build_piano_accompaniment_pdf(
    bound_notes: Sequence,
    song_title: str,
    bpm: float,
    key_label: str,
    output_pdf_path: Path,
    chords_by_bar: Sequence[Sequence[ChordEvent]],
    piano_notation_mode: str = "grand_staff_jianpu",
    piano_lh_style: str = "auto",
    singer: str = "",
    lyricist: str = "",
    composer: str = "",
    exact_bpm: Optional[float] = None,
    downbeat_offset_sec: float = 0.0,
    ensemble_role: str = "solo",
    shared_bass_by_bar: Optional[Sequence[Sequence[Dict[str, object]]]] = None,
) -> Path:
    """
    渲染《钢琴弹唱伴奏谱》矢量 PDF：
    - piano_notation_mode:
      * 'grand_staff_jianpu': 五线谱高低音大谱表 + 和弦 + 歌词 + 右手简谱数字对照提示（默认推荐）
      * 'grand_staff': 纯五线谱高低音大谱表 + 和弦 + 歌词
      * 'dual_jianpu': 双手数字简谱版钢琴弹唱谱（右手简谱歌词 + 左手简谱低音伴奏，零五线谱基础直弹）
    """
    from reportlab.lib.pagesizes import A4
    from reportlab.pdfgen import canvas

    output_pdf_path = Path(output_pdf_path)
    output_pdf_path.parent.mkdir(parents=True, exist_ok=True)

    sans_reg, sans_bold, serif_reg = _ensure_chinese_fonts()
    bpm_int = max(30, min(240, int(round(float(bpm)))))

    compact_bars, _ = build_compact_quantized_bars_with_orig_indices(
        bound_notes=bound_notes,
        bpm=bpm_int,
        measure_ticks=16,
        exact_bpm=exact_bpm,
        downbeat_offset_sec=downbeat_offset_sec,
    )
    measures_jp, arc_groups, key_acc, key_letter = _build_jianpu_measures(
        bound_notes=bound_notes,
        bpm=bpm_int,
        key_label=key_label,
        exact_bpm=exact_bpm,
        downbeat_offset_sec=downbeat_offset_sec,
    )
    bar_sections = _section_names(measures_jp)
    do_pc, _, prefer_flats = parse_key_tonic_pc(key_label)
    all_pitches = [
        int(ev["pitch_midi"]) for bar in compact_bars for ev in bar if not ev["is_rest"]
    ]
    base_do_midi = _choose_optimal_base_do_midi(do_pc, all_pitches)

    n_bars = len(compact_bars)
    if len(chords_by_bar) < n_bars:
        chords_by_bar = list(chords_by_bar) + [[ChordEvent(0, 4, do_pc, "")]] * (n_bars - len(chords_by_bar))
    if shared_bass_by_bar is None or len(shared_bass_by_bar) < n_bars:
        shared_bass_by_bar = build_shared_bass_line(list(chords_by_bar)[:n_bars], bar_sections)

    resolved_lh_style = (
        ("block" if bpm_int >= 118 else "arpeggio")
        if piano_lh_style == "auto"
        else piano_lh_style
    )

    page_w, page_h = A4
    margin_l = 46.0
    margin_r = 42.0
    usable_w = page_w - margin_l - margin_r
    bars_per_row = 4

    c = canvas.Canvas(str(output_pdf_path), pagesize=A4)
    score_name = _piano_score_name(ensemble_role)
    c.setTitle(f"{song_title} - {score_name}")

    # ==========================================================================
    # 分支 A：双手数字简谱钢琴弹唱谱 (dual_jianpu)
    # ==========================================================================
    if piano_notation_mode == "dual_jianpu":
        system_step_h = 104.0
        rows_idx = [list(range(i, min(n_bars, i + bars_per_row))) for i in range(0, n_bars, bars_per_row)]
        pages_plan_dj: List[List[Tuple[int, float, List[int]]]] = []
        cur_p: List[Tuple[int, float, List[int]]] = []
        cy = page_h - 146.0
        for r_i, b_indices in enumerate(rows_idx):
            if cy < 88.0 and cur_p:
                pages_plan_dj.append(cur_p)
                cur_p = []
                cy = page_h - 68.0
            cur_p.append((r_i, cy, b_indices))
            cy -= system_step_h
        if cur_p:
            pages_plan_dj.append(cur_p)

        tot_p = max(1, len(pages_plan_dj))
        prev_bass: Optional[int] = None
        prev_section = ""
        for p_idx, p_rows in enumerate(pages_plan_dj):
            if p_idx == 0:
                c.setFillColorRGB(0.04, 0.04, 0.04)
                c.setFont(sans_bold, 21.0)
                c.drawCentredString(page_w * 0.5, page_h - 48.0, song_title)
                c.setFont(serif_reg, 10.2)
                c.setFillColorRGB(0.25, 0.25, 0.25)
                role_tag = _piano_role_tag(ensemble_role)
                c.drawCentredString(page_w * 0.5, page_h - 65.0, f"【{score_name} · {role_tag}双手简谱直弹版】")
                c.setFillColorRGB(0.05, 0.05, 0.05)
                c.setFont(sans_bold, 11.5)
                intro_txt = _leading_intro_caption(bar_sections)
                c.drawString(margin_l, page_h - 92.0, f"1 = {key_acc}{key_letter}   4/4   ♩ = {bpm_int}{intro_txt}")
                if (singer or "").strip():
                    c.setFont(serif_reg, 10.8)
                    c.drawCentredString(page_w * 0.5, page_h - 92.0, f"演唱：{singer.strip()}")
                rights = [f"作词：{lyricist.strip()}" for _ in [0] if (lyricist or "").strip()] + [
                    f"作曲：{composer.strip()}" for _ in [0] if (composer or "").strip()
                ]
                if rights:
                    c.setFont(serif_reg, 10.5)
                    mw = max(c.stringWidth(r, serif_reg, 10.5) for r in rights)
                    for ir, rl in enumerate(rights):
                        c.drawString(page_w - margin_r - mw, page_h - 88.0 - ir * 15.0, rl)

            for r_i, y_rh, b_indices in p_rows:
                y_lh = y_rh - 42.0
                # 左侧双手连接竖线与标记
                c.setStrokeColorRGB(0.08, 0.08, 0.08)
                c.setLineWidth(1.1)
                c.line(margin_l, y_lh - 6.0, margin_l, y_rh + 13.5)
                c.setFont(serif_reg, 8.2)
                c.setFillColorRGB(0.30, 0.30, 0.30)
                c.drawRightString(margin_l - 4.0, y_rh + 1.0, "右手")
                c.drawRightString(margin_l - 4.0, y_lh + 1.0, "左手")

                b_weights = [max(4.0, sum(t.weight for t in measures_jp[bi]) + 0.6) for bi in b_indices]
                sbw = sum(b_weights) or 1.0
                cur_bx = margin_l

                for bi, bw in zip(b_indices, b_weights):
                    bar_w = usable_w * (bw / sbw)
                    bar_end_x = cur_bx + bar_w
                    inner_pad = min(10.0, max(6.5, bar_w * 0.065))
                    avail_w = max(10.0, bar_w - 2.0 * inner_pad)

                    # 和弦符号
                    for ce in chords_by_bar[bi]:
                        sym = ce.format_symbol(0, prefer_flats)
                        cx = cur_bx + inner_pad + avail_w * ((ce.in_bar_beat + 0.2) / 4.0)
                        c.setFillColorRGB(0.08, 0.08, 0.08)
                        c.setFont(sans_bold, 7.6 if len(sym) > 6 else (8.6 if len(sym) > 4 else 10.0))
                        c.drawString(cx, y_rh + 19.5, sym)

                    # 右手简谱 + 歌词
                    section = bar_sections[bi] if bi < len(bar_sections) else "verse"
                    b_toks = measures_jp[bi]
                    tot_tw = sum(t.weight for t in b_toks) or 1.0
                    tx = cur_bx + inner_pad
                    melody_y = y_rh + (13.0 if ensemble_role == "comp" else 0.0)
                    for tok in b_toks:
                        sw = avail_w * (tok.weight / tot_tw)
                        tok.page_idx = p_idx
                        tok.row_idx = r_i
                        tok.x = tx + sw * 0.46
                        tok.y_note = melody_y
                        tx += sw
                    _draw_jianpu_tokens_in_bar(
                        c, b_toks, melody_y, sans_reg, sans_bold,
                        draw_lyrics=True,
                        lyric_y_offset=-31.0 if ensemble_role == "comp" else -18.2,
                        font_scale=0.62 if ensemble_role == "comp" else 0.92,
                        fill_rgb=(0.45, 0.45, 0.45) if ensemble_role == "comp" else (0.04, 0.04, 0.04),
                    )
                    if ensemble_role == "comp":
                        comp_toks: List[JianpuToken] = []
                        for rev in generate_piano_rh_comp_events_for_bar(chords_by_bar[bi], section=section):
                            top = max(int(p) for p in rev["pitches"])
                            acc_c, dig_c, oct_c = _midi_to_jianpu_pitch(top, base_do_midi, prefer_flats)
                            ctok = JianpuToken(
                                bar_idx=bi,
                                beat_idx=int(rev["in_bar_start"]) // 4,
                                digit=dig_c,
                                accidental=acc_c,
                                octave=oct_c,
                                underlines=0,
                                weight=1.0,
                            )
                            ctok.x = cur_bx + inner_pad + avail_w * ((int(rev["in_bar_start"]) + int(rev["dur_ticks"]) * 0.45) / 16.0)
                            ctok.y_note = y_rh
                            comp_toks.append(ctok)
                        _draw_jianpu_tokens_in_bar(
                            c, comp_toks, y_rh, sans_reg, sans_bold, draw_lyrics=False, font_scale=0.9
                        )

                    if section != prev_section:
                        c.setFillColorRGB(0.35, 0.28, 0.12)
                        c.setFont(sans_bold, 8.0)
                        c.drawString(cur_bx + 2.0, y_rh + 30.0, section_caption(section))
                        prev_section = section
                    # 左手简谱低音伴奏
                    lh_evs, prev_bass = generate_piano_lh_events_for_bar(
                        chords_by_bar[bi],
                        style=resolved_lh_style,
                        is_final_bar=(bi == n_bars - 1),
                        prev_bass_midi=prev_bass,
                        ensemble_role=ensemble_role,
                        section=section,
                        anchor_events=shared_bass_by_bar[bi],
                    )
                    lh_toks: List[JianpuToken] = []
                    for lev in lh_evs:
                        ibs = int(lev["in_bar_start"])
                        dur_t = int(lev["dur_ticks"])
                        acc_l, dig_l, oct_l = _midi_to_jianpu_pitch(
                            int(lev["primary_midi"]), base_do_midi, prefer_flats
                        )
                        u_l = 0 if dur_t >= 4 else 1
                        ltok = JianpuToken(
                            bar_idx=bi,
                            beat_idx=ibs // 4,
                            digit=dig_l,
                            accidental=acc_l,
                            octave=oct_l,
                            underlines=u_l,
                            weight=1.0,
                        )
                        ltok.x = cur_bx + inner_pad + avail_w * ((ibs + dur_t * 0.45) / 16.0)
                        ltok.y_note = y_lh
                        lh_toks.append(ltok)
                    _draw_jianpu_tokens_in_bar(
                        c, lh_toks, y_lh, sans_reg, sans_bold, draw_lyrics=False, font_scale=0.88
                    )

                    # 小节线
                    c.setStrokeColorRGB(0.10, 0.10, 0.10)
                    is_final = bi == (n_bars - 1)
                    if is_final:
                        c.setLineWidth(0.8)
                        c.line(bar_end_x - 3.0, y_lh - 6.0, bar_end_x - 3.0, y_rh + 13.5)
                        c.setLineWidth(2.2)
                        c.line(bar_end_x, y_lh - 6.0, bar_end_x, y_rh + 13.5)
                    else:
                        c.setLineWidth(0.8)
                        c.line(bar_end_x, y_lh - 6.0, bar_end_x, y_rh + 13.5)
                    cur_bx = bar_end_x

            for _, g_toks in arc_groups.items():
                if len(g_toks) >= 2 and g_toks[0].page_idx == p_idx and g_toks[-1].page_idx == p_idx and g_toks[0].row_idx == g_toks[-1].row_idx:
                    ya = g_toks[0].y_note + 13.2 + max(max(0, t.octave) for t in g_toks) * 2.8
                    _draw_arc_between(c, g_toks[0].x, ya, g_toks[-1].x, ya, peak_offset=4.8)

            if tot_p > 1:
                c.setFillColorRGB(0.45, 0.45, 0.45)
                c.setFont(serif_reg, 8.8)
                c.drawCentredString(page_w * 0.5, 22.0, f"{p_idx + 1} / {tot_p}")
            c.showPage()

        c.save()
        return output_pdf_path

    # ==========================================================================
    # 分支 B：标准五线谱大谱表钢琴弹唱谱 (grand_staff / grand_staff_jianpu)
    # ==========================================================================
    show_jp_hint = piano_notation_mode == "grand_staff_jianpu"
    line_sp = 5.2            # 五线谱线间距 (4 * 5.2 = 20.8pt 谱表高)
    staff_gap = 46.0         # 高低音谱表之间只留符干空隙，歌词改画在低音谱下方
    system_step_h = 196.0

    rows_idx = [list(range(i, min(n_bars, i + bars_per_row))) for i in range(0, n_bars, bars_per_row)]
    pages_plan_gs: List[List[Tuple[int, float, List[int]]]] = []
    cur_gs: List[Tuple[int, float, List[int]]] = []
    cy = page_h - 188.0
    for r_i, b_indices in enumerate(rows_idx):
        if cy < 156.0 and cur_gs:
            pages_plan_gs.append(cur_gs)
            cur_gs = []
            cy = page_h - 108.0
        cur_gs.append((r_i, cy, b_indices))
        cy -= system_step_h
    if cur_gs:
        pages_plan_gs.append(cur_gs)

    tot_pages = max(1, len(pages_plan_gs))
    prev_bass = None
    prev_section = ""

    for p_idx, p_rows in enumerate(pages_plan_gs):
        if p_idx == 0:
            c.setFillColorRGB(0.04, 0.04, 0.04)
            c.setFont(sans_bold, 21.0)
            c.drawCentredString(page_w * 0.5, page_h - 48.0, song_title)
            c.setFont(serif_reg, 10.2)
            c.setFillColorRGB(0.25, 0.25, 0.25)
            sub_tag = "五线谱大谱表 + 和弦 + 简谱提示" if show_jp_hint else "标准五线谱高低音大谱表"
            sub_tag = f"{_piano_role_tag(ensemble_role)}{sub_tag}"
            c.drawCentredString(page_w * 0.5, page_h - 65.0, f"【{score_name} · {sub_tag}】")

            c.setFillColorRGB(0.05, 0.05, 0.05)
            c.setFont(sans_bold, 11.2)
            intro_txt = _leading_intro_caption(bar_sections)
            c.drawString(margin_l, page_h - 92.0, f"原调：1 = {key_acc}{key_letter}    4/4    ♩ = {bpm_int}{intro_txt}")
            if (singer or "").strip():
                c.setFont(serif_reg, 10.8)
                c.drawCentredString(page_w * 0.5, page_h - 92.0, f"演唱：{singer.strip()}")
            rights = [f"作词：{lyricist.strip()}" for _ in [0] if (lyricist or "").strip()] + [
                f"作曲：{composer.strip()}" for _ in [0] if (composer or "").strip()
            ]
            if rights:
                c.setFont(serif_reg, 10.5)
                mw = max(c.stringWidth(r, serif_reg, 10.5) for r in rights)
                for ir, rl in enumerate(rights):
                    c.drawString(page_w - margin_r - mw, page_h - 88.0 - ir * 15.0, rl)
        else:
            c.setFillColorRGB(0.35, 0.35, 0.35)
            c.setFont(serif_reg, 9.2)
            c.drawString(margin_l, page_h - 34.0, f"{song_title} — {score_name} (1 = {key_acc}{key_letter})")

        for _, treble_bottom_y, b_indices in p_rows:
            treble_top_y = treble_bottom_y + 4.0 * line_sp
            bass_top_y = treble_bottom_y - staff_gap
            bass_bottom_y = bass_top_y - 4.0 * line_sp
            chord_y = treble_top_y + 34.0
            jianpu_y = treble_top_y + 18.0
            row_lyrics: List[Tuple[float, str, float, Tuple[float, float, float]]] = []
            row_floor = bass_bottom_y

            # 1. 绘制高音 5 线与低音 5 线
            c.setStrokeColorRGB(0.16, 0.16, 0.16)
            c.setLineWidth(0.58)
            for l_i in range(5):
                ty = treble_bottom_y + l_i * line_sp
                by = bass_bottom_y + l_i * line_sp
                c.line(margin_l, ty, margin_l + usable_w, ty)
                c.line(margin_l, by, margin_l + usable_w, by)

            # 2. 绘制大谱表花括号与高低音谱号
            _draw_piano_brace_and_clefs(
                c,
                x_left=margin_l,
                treble_bottom_y=treble_bottom_y,
                bass_bottom_y=bass_bottom_y,
                line_sp=line_sp,
                sans_bold=sans_bold,
            )

            clef_pad = 24.0
            content_w = usable_w - clef_pad
            b_weights = [
                max(4.5, len(compact_bars[bi]) * 0.9 + 1.5)
                for bi in b_indices
            ]
            sbw = sum(b_weights) or 1.0
            cur_bx = margin_l + clef_pad

            for bi, bw in zip(b_indices, b_weights):
                bar_w = content_w * (bw / sbw)
                bar_end_x = cur_bx + bar_w
                inner_pad = min(10.0, max(6.5, bar_w * 0.07))
                span_w = max(14.0, bar_w - 2.0 * inner_pad)

                section = bar_sections[bi] if bi < len(bar_sections) else "verse"
                if section != prev_section:
                    c.setFillColorRGB(0.35, 0.28, 0.12)
                    c.setFont(sans_bold, 8.0)
                    c.drawString(cur_bx + 2.0, treble_top_y + (48.0 if show_jp_hint else 28.0), section_caption(section))
                    prev_section = section

                # A. 顶部和弦符号
                for ce in chords_by_bar[bi]:
                    sym = ce.format_symbol(0, prefer_flats)
                    cx = cur_bx + inner_pad + span_w * ((ce.in_bar_beat + 0.15) / 4.0)
                    c.setFillColorRGB(0.05, 0.05, 0.05)
                    c.setFont(sans_bold, 7.6 if len(sym) > 6 else (8.6 if len(sym) > 4 else 10.2))
                    c.drawString(cx, chord_y if show_jp_hint else treble_top_y + 10.0, sym)

                # B. 高音谱表右手主旋律音符 + 歌词 (+可选简谱数字提示)
                rh_beam_groups: Dict[int, List[Tuple[float, float, int]]] = {}
                for ev in compact_bars[bi]:
                    ibs = int(ev["in_bar_start"])
                    dur_t = int(ev["dur_ticks"])
                    nx = cur_bx + inner_pad + span_w * ((ibs + min(dur_t, 2) * 0.35) / 16.0)

                    if ensemble_role == "comp":
                        if not ev["is_rest"]:
                            pm = int(ev["pitch_midi"])
                            _, dig_h, oct_h = _midi_to_jianpu_pitch(pm, base_do_midi, prefer_flats)
                            oct_mark = ("'" * oct_h) if oct_h > 0 else (("," * abs(oct_h)) if oct_h < 0 else "")
                            c.setFillColorRGB(0.45, 0.45, 0.45)
                            c.setFont(sans_bold, 6.4)
                            c.drawCentredString(nx, jianpu_y, f"{dig_h}{oct_mark}")
                            if ev.get("lyric"):
                                lyr = str(ev["lyric"])
                                row_lyrics.append(
                                    (nx, lyr, 8.0 if len(lyr) <= 2 else 7.0, (0.2, 0.2, 0.2))
                                )
                        continue

                    if ev["is_rest"]:
                        _draw_five_line_note_or_rest(
                            c, nx, treble_bottom_y, 30, line_sp, dur_t, True, [], prefer_flats, sans_bold
                        )
                    else:
                        pm = int(ev["pitch_midi"])
                        stem_dir = -1 if pm >= 71 else 1
                        sx, sy_tip = _draw_five_line_note_or_rest(
                            c, nx, treble_bottom_y, 30, line_sp, dur_t, False, [pm], prefer_flats, sans_bold, stem_dir=stem_dir
                        )
                        if dur_t <= 3:
                            rh_beam_groups.setdefault((ibs // 4, stem_dir), []).append((sx, sy_tip, dur_t))

                        if show_jp_hint:
                            _, dig_h, oct_h = _midi_to_jianpu_pitch(pm, base_do_midi, prefer_flats)
                            oct_mark = ("'" * oct_h) if oct_h > 0 else (("," * abs(oct_h)) if oct_h < 0 else "")
                            step_h, _acc_h = _midi_to_staff_step(pm, prefer_flats)
                            note_y = treble_bottom_y + (step_h - 30) * (line_sp * 0.5)
                            stem_clear = note_y + (18.0 if stem_dir > 0 else 5.0)
                            hint_y = max(jianpu_y, stem_clear + 7.0)
                            c.setFillColorRGB(0.32, 0.32, 0.32)
                            c.setFont(sans_bold, 7.2)
                            c.drawCentredString(nx, hint_y, f"{dig_h}{oct_mark}")

                        if ev.get("lyric"):
                            lyr = str(ev["lyric"])
                            row_lyrics.append(
                                (nx, lyr, 9.6 if len(lyr) <= 2 else 8.0, (0.05, 0.05, 0.05))
                            )

                # 右手八分/十六分连梁或单音符尾钩
                c.setStrokeColorRGB(0.05, 0.05, 0.05)
                for (_, s_dir), pts in rh_beam_groups.items():
                    if len(pts) >= 2:
                        c.setLineWidth(1.45)
                        c.line(pts[0][0], pts[0][1], pts[-1][0], pts[-1][1])
                    elif len(pts) == 1:
                        sx0, sy0, dt0 = pts[0]
                        c.setLineWidth(1.0)
                        c.line(sx0, sy0, sx0 + 4.2, sy0 - s_dir * 4.5)
                        if dt0 == 1:
                            c.line(sx0, sy0 - s_dir * 2.8, sx0 + 4.2, sy0 - s_dir * 7.3)

                if ensemble_role == "comp":
                    for rev in generate_piano_rh_comp_events_for_bar(chords_by_bar[bi], section=section):
                        ibs = int(rev["in_bar_start"])
                        dur_t = int(rev["dur_ticks"])
                        nx = cur_bx + inner_pad + span_w * ((ibs + min(dur_t, 2) * 0.35) / 16.0)
                        _draw_five_line_note_or_rest(
                            c, nx, treble_bottom_y, 30, line_sp, dur_t, False,
                            list(rev["pitches"]), prefer_flats, sans_bold, stem_dir=-1,
                        )

                # C. 低音谱表左手伴奏 (底线 G2 = step 18)
                lh_evs, prev_bass = generate_piano_lh_events_for_bar(
                    chords_by_bar[bi],
                    style=resolved_lh_style,
                    is_final_bar=(bi == n_bars - 1),
                    prev_bass_midi=prev_bass,
                    ensemble_role=ensemble_role,
                    section=section,
                    anchor_events=shared_bass_by_bar[bi],
                )
                lh_stems: List[Tuple[float, float]] = []
                for lev in lh_evs:
                    ibs = int(lev["in_bar_start"])
                    dur_t = int(lev["dur_ticks"])
                    lx = cur_bx + inner_pad + span_w * ((ibs + min(dur_t, 2) * 0.35) / 16.0)
                    sx, sy_tip = _draw_five_line_note_or_rest(
                        c,
                        lx,
                        bass_bottom_y,
                        18,
                        line_sp,
                        dur_t,
                        False,
                        list(lev["pitches"]),
                        prefer_flats,
                        sans_bold,
                        stem_dir=-1,
                    )
                    row_floor = min(row_floor, sy_tip)
                    if dur_t <= 2:
                        lh_stems.append((sx, sy_tip))

                # 左手八分琶音每 4 个音符一组连梁
                if len(lh_stems) >= 4:
                    c.setStrokeColorRGB(0.05, 0.05, 0.05)
                    c.setLineWidth(1.45)
                    for g_start in range(0, len(lh_stems), 4):
                        grp = lh_stems[g_start : g_start + 4]
                        if len(grp) >= 2:
                            y_beam = min(pt[1] for pt in grp)
                            for gx, gy in grp:
                                c.setLineWidth(0.85)
                                c.line(gx, gy, gx, y_beam)
                            c.setLineWidth(1.5)
                            c.line(grp[0][0], y_beam, grp[-1][0], y_beam)

                # D. 贯穿高低音大谱表的小节线
                c.setStrokeColorRGB(0.08, 0.08, 0.08)
                is_final = bi == (n_bars - 1)
                if is_final:
                    c.setLineWidth(0.8)
                    c.line(bar_end_x - 3.0, bass_bottom_y, bar_end_x - 3.0, treble_top_y)
                    c.setLineWidth(2.2)
                    c.line(bar_end_x, bass_bottom_y, bar_end_x, treble_top_y)
                else:
                    c.setLineWidth(0.8)
                    c.line(bar_end_x, bass_bottom_y, bar_end_x, treble_top_y)

                cur_bx = bar_end_x

            # 歌词统一放在本行最低的低音符干之下，避免和低音音符叠在一起
            if row_lyrics:
                lyric_y = min(row_floor - 14.0, bass_bottom_y - 28.0)
                for lx, lyr, lsize, lrgb in row_lyrics:
                    c.setFillColorRGB(*lrgb)
                    c.setFont(sans_reg, lsize)
                    c.drawCentredString(lx, lyric_y, lyr)

        if tot_pages > 1:
            c.setFillColorRGB(0.45, 0.45, 0.45)
            c.setFont(serif_reg, 8.8)
            c.drawCentredString(page_w * 0.5, 22.0, f"{p_idx + 1} / {tot_pages}")
        c.showPage()

    c.save()
    return output_pdf_path


# ==============================================================================
# 三、双轨伴奏工程 MusicXML 导出（供 MuseScore / Guitar Pro / 宿主软件试听与精修）
# ==============================================================================

_STD_TICKS = (16, 12, 8, 6, 4, 3, 2, 1)


def _split_ticks(total_ticks: int) -> List[int]:
    out: List[int] = []
    rem = int(total_ticks)
    while rem > 0:
        for u in _STD_TICKS:
            if u <= rem:
                out.append(u)
                rem -= u
                break
    return out


def build_piano_musicxml(
    bound_notes: Sequence,
    song_title: str,
    bpm: float,
    key_label: str,
    output_xml_path: Path,
    chords_by_bar: Sequence[Sequence[ChordEvent]],
    piano_lh_style: str = "auto",
    singer: str = "",
    lyricist: str = "",
    composer: str = "",
    exact_bpm: Optional[float] = None,
    downbeat_offset_sec: float = 0.0,
    ensemble_role: str = "solo",
    shared_bass_by_bar: Optional[Sequence[Sequence[Dict[str, object]]]] = None,
) -> Path:
    """导出标准双谱表（右手旋律+和弦+歌词 & 左手低音伴奏）钢琴弹唱 .musicxml"""
    from music21 import chord as m21_chord
    from music21 import clef, harmony, instrument, layout, metadata, meter, note, stream, tempo
    from music21.musicxml.m21ToXml import GeneralObjectExporter
    from pipeline import parse_key_to_music21

    output_xml_path = Path(output_xml_path)
    output_xml_path.parent.mkdir(parents=True, exist_ok=True)
    bpm_int = max(30, min(240, int(round(float(bpm)))))
    _, _, prefer_flats = parse_key_tonic_pc(key_label)
    compact_bars, _ = build_compact_quantized_bars_with_orig_indices(
        bound_notes,
        bpm=bpm_int,
        exact_bpm=exact_bpm,
        downbeat_offset_sec=downbeat_offset_sec,
    )
    resolved_lh_style = ("block" if bpm_int >= 118 else "arpeggio") if piano_lh_style == "auto" else piano_lh_style
    bar_sections = label_score_sections(
        [
            "".join(str(ev.get("lyric") or "") for ev in bar if not ev.get("is_rest"))
            for bar in compact_bars
        ]
    )
    if shared_bass_by_bar is None or len(shared_bass_by_bar) < len(compact_bars):
        padded = list(chords_by_bar)
        if len(padded) < len(compact_bars):
            padded = padded + [[ChordEvent(0, 4, 0, "")]] * (len(compact_bars) - len(padded))
        shared_bass_by_bar = build_shared_bass_line(padded[: len(compact_bars)], bar_sections)

    score = stream.Score()
    md = metadata.Metadata()
    role_name = "钢琴合奏伴奏谱" if ensemble_role == "comp" else ("钢琴低音分谱" if ensemble_role == "bass" else "钢琴独奏弹唱谱")
    md.title = f"{song_title} ({role_name})"
    if (composer or "").strip():
        md.composer = composer.strip()
    if (lyricist or "").strip():
        md.lyricist = lyricist.strip()
    if (singer or "").strip():
        md.addContributor(metadata.Contributor(role="performer", name=singer.strip()))
    score.metadata = md

    rh_part = stream.PartStaff()
    rh_part.id = "PianoRH"
    rh_part.insert(0, instrument.Piano())
    lh_part = stream.PartStaff()
    lh_part.id = "PianoLH"
    lh_part.insert(0, instrument.Piano())

    prev_bass: Optional[int] = None
    for b_idx, bar_evs in enumerate(compact_bars):
        m_rh = stream.Measure(number=b_idx + 1)
        m_lh = stream.Measure(number=b_idx + 1)
        if b_idx == 0:
            m_rh.append(clef.TrebleClef())
            m_rh.append(parse_key_to_music21(key_label))
            m_rh.append(meter.TimeSignature("4/4"))
            m_rh.append(tempo.MetronomeMark(number=bpm_int))

            m_lh.append(clef.BassClef())
            m_lh.append(parse_key_to_music21(key_label))
            m_lh.append(meter.TimeSignature("4/4"))

        # 和弦标记插入到对应拍位
        if b_idx < len(chords_by_bar):
            for ce in chords_by_bar[b_idx]:
                m21_sym = ce.format_symbol(0, prefer_flats).replace("b", "-")
                try:
                    cs = harmony.ChordSymbol(m21_sym)
                    m_rh.insert(float(ce.in_bar_beat), cs)
                except Exception:
                    pass

        b_ces = chords_by_bar[b_idx] if b_idx < len(chords_by_bar) else [ChordEvent(0, 4, 0, "")]
        section = bar_sections[b_idx] if b_idx < len(bar_sections) else "verse"
        if ensemble_role == "comp":
            from ensemble_parts import _append_pitched_events

            rh_evs = generate_piano_rh_comp_events_for_bar(b_ces, section=section)
            _append_pitched_events(m_rh, rh_evs, as_chord=True)
        else:
            for ev in bar_evs:
                pieces = _split_ticks(int(ev["dur_ticks"]))
                if ev["is_rest"]:
                    for st in pieces:
                        m_rh.append(note.Rest(quarterLength=st * 0.25))
                else:
                    for pi, st in enumerate(pieces):
                        n_obj = note.Note(int(ev["pitch_midi"]), quarterLength=st * 0.25)
                        if pi == 0 and ev.get("lyric"):
                            n_obj.lyric = str(ev["lyric"])
                        m_rh.append(n_obj)

        lh_evs, prev_bass = generate_piano_lh_events_for_bar(
            b_ces,
            style=resolved_lh_style,
            is_final_bar=(b_idx == len(compact_bars) - 1),
            prev_bass_midi=prev_bass,
            ensemble_role=ensemble_role,
            section=section,
            anchor_events=shared_bass_by_bar[b_idx],
        )
        for lev in lh_evs:
            pitches = [int(x) for x in lev["pitches"]]
            ql = int(lev["dur_ticks"]) * 0.25
            if len(pitches) == 1:
                m_lh.append(note.Note(pitches[0], quarterLength=ql))
            else:
                m_lh.append(m21_chord.Chord(pitches, quarterLength=ql))

        rh_part.append(m_rh)
        lh_part.append(m_lh)

    score.insert(0, rh_part)
    score.insert(0, lh_part)
    staff_grp = layout.StaffGroup([rh_part, lh_part], name="Piano", abbreviation="Pno.", symbol="brace")
    score.insert(0, staff_grp)

    output_xml_path.write_bytes(GeneralObjectExporter(score).parse())
    return output_xml_path


def build_guitar_musicxml(
    bound_notes: Sequence,
    song_title: str,
    bpm: float,
    key_label: str,
    output_xml_path: Path,
    chords_by_bar: Sequence[Sequence[ChordEvent]],
    play_key_mode: str = "auto",
    singer: str = "",
    lyricist: str = "",
    composer: str = "",
    exact_bpm: Optional[float] = None,
    downbeat_offset_sec: float = 0.0,
    ensemble_role: str = "solo",
) -> Path:
    """导出双声部（人声旋律歌词 + 木吉他分解和弦伴奏轨）吉他弹唱 .musicxml（可直接拖入 Guitar Pro / MuseScore）"""
    from music21 import clef, harmony, instrument, metadata, meter, note, stream, tempo
    from music21.musicxml.m21ToXml import GeneralObjectExporter
    from pipeline import parse_key_to_music21

    output_xml_path = Path(output_xml_path)
    output_xml_path.parent.mkdir(parents=True, exist_ok=True)
    bpm_int = max(30, min(240, int(round(float(bpm)))))
    _, play_disp, capo_fret, semi_shift, prefer_flats = choose_guitar_capo(
        key_label, play_key_mode, chords_by_bar=chords_by_bar
    )
    compact_bars, _ = build_compact_quantized_bars_with_orig_indices(
        bound_notes,
        bpm=bpm_int,
        exact_bpm=exact_bpm,
        downbeat_offset_sec=downbeat_offset_sec,
    )

    # 标准吉他 6 弦空弦 MIDI: E2(40), A2(45), D3(50), G3(55), B3(59), E4(64)
    open_tuning = [40, 45, 50, 55, 59, 64]

    score = stream.Score()
    md = metadata.Metadata()
    capo_note = f"Capo {capo_fret}" if capo_fret > 0 else "No Capo"
    role = "合奏节奏" if ensemble_role == "rhythm" else "独奏弹唱"
    md.title = f"{song_title} (吉他{role} {play_disp}调 · {capo_note})"
    if (composer or "").strip():
        md.composer = composer.strip()
    if (lyricist or "").strip():
        md.lyricist = lyricist.strip()
    score.metadata = md

    vocal_part = stream.Part()
    vocal_part.id = "Vocal"
    vocal_part.partName = "人声主旋律"
    vocal_part.insert(0, instrument.Vocalist())

    gtr_part = stream.Part()
    gtr_part.id = "AcousticGuitar"
    gtr_part.partName = f"吉他 ({play_disp}调指法 {capo_note})"
    gtr_part.insert(0, instrument.AcousticGuitar())

    for b_idx, bar_evs in enumerate(compact_bars):
        mv = stream.Measure(number=b_idx + 1)
        mg = stream.Measure(number=b_idx + 1)
        if b_idx == 0:
            mv.append(clef.TrebleClef())
            mv.append(parse_key_to_music21(key_label))
            mv.append(meter.TimeSignature("4/4"))
            mv.append(tempo.MetronomeMark(number=bpm_int))

            mg.append(clef.Treble8vbClef())
            mg.append(parse_key_to_music21(key_label))
            mg.append(meter.TimeSignature("4/4"))

        b_ces = chords_by_bar[b_idx] if b_idx < len(chords_by_bar) else [ChordEvent(0, 4, 0, "")]
        for ce in b_ces:
            disp_sym = ce.format_symbol(semi_shift, prefer_flats).replace("b", "-")
            try:
                mg.insert(float(ce.in_bar_beat), harmony.ChordSymbol(disp_sym))
            except Exception:
                pass

        for ev in bar_evs:
            pieces = _split_ticks(int(ev["dur_ticks"]))
            if ev["is_rest"]:
                for st in pieces:
                    mv.append(note.Rest(quarterLength=st * 0.25))
            else:
                for pi, st in enumerate(pieces):
                    n_obj = note.Note(int(ev["pitch_midi"]), quarterLength=st * 0.25)
                    if pi == 0 and ev.get("lyric"):
                        n_obj.lyric = str(ev["lyric"])
                    mv.append(n_obj)

        # 生成 8 个八分音符实际实音吉他琶音 (自动加上变调夹半音)
        two_c = len(b_ces) >= 2
        for k in range(8):
            ce_cur = b_ces[0] if (not two_c or k < 4) else b_ces[-1]
            v = get_guitar_voicing(ce_cur.format_symbol(semi_shift, prefer_flats))
            b_str = v.bass_string_idx()
            if ensemble_role == "rhythm":
                pattern = [3, 4, 5, 4] if two_c else [3, 4, 3, 5, 4, 3, 5, 3]
            elif two_c:
                pattern = [b_str, 3, 4, 5]
            else:
                pattern = [b_str, 3, 4, 3, 5, 3, 4, 3]
            s_idx = pattern[k % len(pattern)]
            fret_val = max(0, v.frets[s_idx])
            sounding_midi = open_tuning[s_idx] + capo_fret + fret_val
            mg.append(note.Note(sounding_midi, quarterLength=0.5))

        vocal_part.append(mv)
        gtr_part.append(mg)

    score.append(vocal_part)
    score.append(gtr_part)
    output_xml_path.write_bytes(GeneralObjectExporter(score).parse())
    return output_xml_path
