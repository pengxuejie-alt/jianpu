# -*- coding: utf-8 -*-
"""合奏分谱：贝斯、鼓、主奏旋律。

贝斯音高写回合奏共用的和弦低音。鼓和主奏不另起一套和声。
主奏只在「其余」声部明显是单旋律时才出谱，不把古筝、笛子写死在标题上。
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from chord_engine import ChordEvent, section_caption


def refine_chords_with_bass_stem(
    chords_by_bar: Sequence[Sequence[ChordEvent]],
    bass_wav: Path,
    bpm: float,
    downbeat_offset_sec: float,
    active_orig_bars: Sequence[int],
    exact_bpm: Optional[float] = None,
) -> bool:
    """贝斯轨能量够、音高清楚时，把半小节低音写进 ChordEvent。不够则保持原和弦低音。"""
    import librosa

    bass_wav = Path(bass_wav)
    if not bass_wav.exists() or bass_wav.stat().st_size < 2048:
        return False
    y, sr = librosa.load(str(bass_wav), sr=22050, mono=True)
    if y.size < sr or float(np.sqrt(np.mean(np.square(y)))) < 0.012:
        return False

    f0, voiced, _ = librosa.pyin(
        y,
        fmin=float(librosa.note_to_hz("C1")),
        fmax=float(librosa.note_to_hz("G3")),
        sr=sr,
        frame_length=2048,
        hop_length=512,
    )
    voiced_arr = np.asarray(voiced, dtype=bool)
    f0_arr = np.asarray(f0, dtype=np.float64)
    if voiced_arr.size == 0 or float(np.mean(voiced_arr)) < 0.15:
        return False
    times = librosa.times_like(f0_arr, sr=sr, hop_length=512)
    eff = float(exact_bpm) if exact_bpm and 25.0 <= float(exact_bpm) <= 240.0 else float(bpm)
    sec_per_beat = 60.0 / max(30.0, min(240.0, eff))

    saved = [(ce, ce.bass_pc, getattr(ce, "bass_midi", None)) for bar in chords_by_bar for ce in bar]
    voiced_halves = 0
    halves = 0
    for b_pos, orig in enumerate(active_orig_bars):
        if b_pos >= len(chords_by_bar):
            break
        for ce in chords_by_bar[b_pos]:
            halves += 1
            t0 = float(downbeat_offset_sec) + (int(orig) * 4.0 + float(ce.in_bar_beat)) * sec_per_beat
            t1 = t0 + float(ce.dur_beats) * sec_per_beat
            mask = (times >= t0) & (times < t1) & voiced_arr & np.isfinite(f0_arr)
            if int(np.sum(mask)) < 3:
                continue
            midi_f = 69.0 + 12.0 * np.log2(f0_arr[mask] / 440.0)
            midi = int(round(float(np.median(midi_f))))
            while midi > 57:
                midi -= 12
            while midi < 36:
                midi += 12
            ce.bass_pc = midi % 12
            ce.bass_midi = midi
            voiced_halves += 1

    if halves == 0 or voiced_halves / float(halves) < 0.28:
        for ce, pc, midi in saved:
            ce.bass_pc = pc
            ce.bass_midi = midi
        return False
    return True


def transcribe_drum_grid(
    drums_wav: Path,
    bpm: float,
    downbeat_offset_sec: float,
    active_orig_bars: Sequence[int],
    exact_bpm: Optional[float] = None,
) -> Optional[List[List[Dict[str, object]]]]:
    """底鼓、军鼓、踩镲落到同一套小节。声部太弱就不出鼓谱。"""
    import librosa

    drums_wav = Path(drums_wav)
    if not drums_wav.exists() or drums_wav.stat().st_size < 2048:
        return None
    y, sr = librosa.load(str(drums_wav), sr=22050, mono=True)
    if y.size < sr or float(np.sqrt(np.mean(np.square(y)))) < 0.01:
        return None
    onset_frames = librosa.onset.onset_detect(y=y, sr=sr, units="frames", backtrack=False)
    onset_times = librosa.frames_to_time(onset_frames, sr=sr, hop_length=512)
    if len(onset_times) < 8:
        return None

    spec = np.abs(librosa.stft(y, n_fft=2048, hop_length=512))
    freqs = librosa.fft_frequencies(sr=sr, n_fft=2048)
    low = (freqs >= 40.0) & (freqs <= 140.0)
    mid = (freqs >= 180.0) & (freqs <= 450.0)
    high = freqs >= 5000.0
    eff = float(exact_bpm) if exact_bpm and 25.0 <= float(exact_bpm) <= 240.0 else float(bpm)
    sec_per_tick = (60.0 / max(30.0, min(240.0, eff))) / 4.0
    by_bar: Dict[int, Dict[int, set]] = {}
    n_frames = spec.shape[1]
    for t in onset_times:
        rel = float(t) - float(downbeat_offset_sec)
        if rel < -0.03:
            continue
        tick = int(round(max(0.0, rel) / sec_per_tick / 2.0) * 2)
        orig_bar = tick // 16
        in_bar = tick % 16
        frame = int(round(float(t) * sr / 512.0))
        frame = max(0, min(n_frames - 1, frame))
        column = spec[:, frame]
        e_low = float(np.sum(column[low]))
        e_mid = float(np.sum(column[mid]))
        e_high = float(np.sum(column[high]))
        if e_low >= e_mid and e_low >= e_high * 0.8:
            kind = "kick"
        elif e_high > e_mid * 1.15 and e_high > e_low:
            kind = "hat"
        else:
            kind = "snare"
        by_bar.setdefault(orig_bar, {}).setdefault(in_bar, set()).add(kind)

    grid: List[List[Dict[str, object]]] = []
    hits = 0
    for orig in active_orig_bars:
        slot = by_bar.get(int(orig), {})
        events = []
        for in_bar, kinds in sorted(slot.items()):
            events.append({"in_bar_start": int(in_bar), "dur_ticks": 2, "kinds": sorted(kinds)})
            hits += len(kinds)
        grid.append(events)
    if hits < 8:
        return None
    return grid


def transcribe_featured_lead(
    other_wav: Path,
    bpm: float,
    downbeat_offset_sec: float,
):
    """其余声部若是一条清楚的单旋律，就听写成音符。和声铺底不出这份谱。"""
    import librosa
    from pipeline import BoundNote

    other_wav = Path(other_wav)
    if not other_wav.exists() or other_wav.stat().st_size < 2048:
        return None
    y, sr = librosa.load(str(other_wav), sr=22050, mono=True)
    if y.size < sr * 2:
        return None
    chroma = librosa.feature.chroma_cqt(y=y, sr=sr, hop_length=512)
    counts = []
    for i in range(chroma.shape[1]):
        col = chroma[:, i]
        peak = float(np.max(col)) + 1e-8
        counts.append(int(np.sum(col / peak > 0.45)))
    if not counts or float(np.median(counts)) > 2.4:
        return None

    f0, voiced, _ = librosa.pyin(
        y,
        fmin=float(librosa.note_to_hz("C4")),
        fmax=float(librosa.note_to_hz("C7")),
        sr=sr,
        frame_length=2048,
        hop_length=512,
    )
    voiced_arr = np.asarray(voiced, dtype=bool)
    f0_arr = np.asarray(f0, dtype=np.float64)
    if voiced_arr.size == 0:
        return None
    ratio = float(np.mean(voiced_arr))
    if ratio < 0.22:
        return None
    times = librosa.times_like(f0_arr, sr=sr, hop_length=512)
    hop_sec = 512.0 / float(sr)

    notes: List[BoundNote] = []
    cur_midi: Optional[int] = None
    cur_start = 0.0
    cur_end = 0.0

    def _flush(phrase_gap: bool) -> None:
        nonlocal cur_midi
        if cur_midi is None:
            return
        if cur_end - cur_start >= 0.16 and 55 <= cur_midi <= 96:
            is_start = phrase_gap or not notes or (cur_start - notes[-1].end_sec) > 0.35
            notes.append(
                BoundNote(
                    pitch_midi=int(cur_midi),
                    start_sec=float(cur_start),
                    end_sec=float(cur_end),
                    lyric=None,
                    is_phrase_start=bool(is_start),
                )
            )
        cur_midi = None

    for t, hz, is_voiced in zip(times, f0_arr, voiced_arr):
        if (not is_voiced) or (not np.isfinite(hz)) or hz <= 0:
            _flush(True)
            continue
        midi = int(round(69.0 + 12.0 * np.log2(float(hz) / 440.0)))
        t = float(t)
        if cur_midi is None:
            cur_midi, cur_start, cur_end = midi, t, t + hop_sec
        elif abs(midi - cur_midi) <= 1:
            cur_end = t + hop_sec
        else:
            _flush(False)
            cur_midi, cur_start, cur_end = midi, t, t + hop_sec
    _flush(False)

    if len(notes) < 12 or len(notes) > 500:
        return None
    median_midi = float(np.median([n.pitch_midi for n in notes]))
    if median_midi < 60.0 or median_midi > 90.0:
        return None
    return notes


def _append_pitched_events(measure, events: Sequence[Dict[str, object]], as_chord: bool) -> None:
    from music21 import chord as m21_chord
    from music21 import note

    cursor = 0
    ordered = sorted(events, key=lambda ev: int(ev["in_bar_start"]))
    for ev in ordered:
        start = int(ev["in_bar_start"])
        dur = int(ev["dur_ticks"])
        if start < cursor:
            continue
        if start > cursor:
            measure.append(note.Rest(quarterLength=(start - cursor) * 0.25))
        pitches = [int(p) for p in ev["pitches"]]
        ql = dur * 0.25
        if as_chord and len(pitches) > 1:
            measure.append(m21_chord.Chord(pitches, quarterLength=ql))
        else:
            measure.append(note.Note(pitches[0], quarterLength=ql))
        cursor = start + dur
    if cursor < 16:
        measure.append(note.Rest(quarterLength=(16 - cursor) * 0.25))


def build_bass_scores(
    song_title: str,
    bpm: float,
    key_label: str,
    output_pdf_path: Path,
    output_xml_path: Path,
    chords_by_bar: Sequence[Sequence[ChordEvent]],
    shared_bass_by_bar: Sequence[Sequence[Dict[str, object]]],
    sections: Sequence[str],
    singer: str = "",
    lyricist: str = "",
    composer: str = "",
) -> Tuple[Path, Path]:
    _build_bass_pdf(
        song_title, bpm, key_label, output_pdf_path, chords_by_bar, shared_bass_by_bar, sections, singer, lyricist, composer
    )
    _build_single_staff_musicxml(
        song_title=f"{song_title}（贝斯分谱）",
        bpm=bpm,
        key_label=key_label,
        output_xml_path=output_xml_path,
        chords_by_bar=chords_by_bar,
        events_by_bar=shared_bass_by_bar,
        clef_name="bass",
        part_name="贝斯",
        composer=composer,
        lyricist=lyricist,
        singer=singer,
        as_chord=False,
    )
    return output_pdf_path, output_xml_path


def build_drum_scores(
    song_title: str,
    bpm: float,
    key_label: str,
    output_pdf_path: Path,
    output_xml_path: Path,
    drum_grid: Sequence[Sequence[Dict[str, object]]],
    sections: Sequence[str],
    singer: str = "",
    lyricist: str = "",
    composer: str = "",
) -> Tuple[Path, Path]:
    _build_drum_pdf(song_title, bpm, output_pdf_path, drum_grid, sections, singer, lyricist, composer)
    drum_events = []
    kind_midi = {"kick": 36, "snare": 38, "hat": 42}
    for bar in drum_grid:
        merged: Dict[int, List[int]] = {}
        for ev in bar:
            pitches = [kind_midi[k] for k in ev["kinds"] if k in kind_midi]
            if pitches:
                merged.setdefault(int(ev["in_bar_start"]), []).extend(pitches)
        events = [
            {"in_bar_start": start, "dur_ticks": 2, "pitches": sorted(set(pitches)), "primary_midi": min(pitches)}
            for start, pitches in sorted(merged.items())
        ]
        drum_events.append(events)
    _build_single_staff_musicxml(
        song_title=f"{song_title}（鼓谱）",
        bpm=bpm,
        key_label=key_label,
        output_xml_path=output_xml_path,
        chords_by_bar=[],
        events_by_bar=drum_events,
        clef_name="percussion",
        part_name="鼓",
        composer=composer,
        lyricist=lyricist,
        singer=singer,
        as_chord=True,
    )
    return output_pdf_path, output_xml_path


def build_lead_scores(
    notes,
    song_title: str,
    bpm: float,
    key_label: str,
    output_pdf_path: Path,
    output_xml_path: Path,
    singer: str = "",
    lyricist: str = "",
    composer: str = "",
    exact_bpm: Optional[float] = None,
    downbeat_offset_sec: float = 0.0,
) -> Tuple[Path, Path]:
    from jianpu_pdf import build_jianpu_pdf
    from pipeline import build_musicxml

    title = f"{song_title} · 主奏旋律"
    build_jianpu_pdf(
        bound_notes=notes,
        song_title=title,
        bpm=bpm,
        key_label=key_label,
        output_pdf_path=output_pdf_path,
        singer=singer,
        lyricist=lyricist,
        composer=composer,
        exact_bpm=exact_bpm,
        downbeat_offset_sec=downbeat_offset_sec,
    )
    build_musicxml(
        bound_notes=notes,
        song_title=title,
        bpm=bpm,
        key_label=key_label,
        output_xml_path=output_xml_path,
        singer=singer,
        lyricist=lyricist,
        composer=composer,
        exact_bpm=exact_bpm,
        downbeat_offset_sec=downbeat_offset_sec,
    )
    return output_pdf_path, output_xml_path


def _build_single_staff_musicxml(
    song_title: str,
    bpm: float,
    key_label: str,
    output_xml_path: Path,
    chords_by_bar: Sequence[Sequence[ChordEvent]],
    events_by_bar: Sequence[Sequence[Dict[str, object]]],
    clef_name: str,
    part_name: str,
    composer: str,
    lyricist: str,
    singer: str,
    as_chord: bool,
) -> Path:
    from music21 import clef, harmony, instrument, metadata, meter, stream, tempo
    from music21.musicxml.m21ToXml import GeneralObjectExporter
    from pipeline import parse_key_to_music21

    output_xml_path = Path(output_xml_path)
    output_xml_path.parent.mkdir(parents=True, exist_ok=True)
    bpm_int = max(30, min(240, int(round(float(bpm)))))
    score = stream.Score()
    md = metadata.Metadata()
    md.title = song_title
    if (composer or "").strip():
        md.composer = composer.strip()
    if (lyricist or "").strip():
        md.lyricist = lyricist.strip()
    score.metadata = md
    part = stream.Part()
    part.partName = part_name
    if clef_name == "percussion":
        part.insert(0, instrument.SnareDrum())
    elif clef_name == "bass":
        part.insert(0, instrument.ElectricBass())
    else:
        part.insert(0, instrument.Piano())

    for b_idx, events in enumerate(events_by_bar):
        measure = stream.Measure(number=b_idx + 1)
        if b_idx == 0:
            if clef_name == "percussion":
                measure.append(clef.PercussionClef())
            elif clef_name == "bass":
                measure.append(clef.BassClef())
            else:
                measure.append(clef.TrebleClef())
            if clef_name != "percussion":
                measure.append(parse_key_to_music21(key_label))
            measure.append(meter.TimeSignature("4/4"))
            measure.append(tempo.MetronomeMark(number=bpm_int))
        if b_idx < len(chords_by_bar):
            for ce in chords_by_bar[b_idx]:
                try:
                    measure.insert(float(ce.in_bar_beat), harmony.ChordSymbol(ce.format_symbol(0, True).replace("b", "-")))
                except Exception:
                    pass
        _append_pitched_events(measure, events, as_chord=as_chord)
        part.append(measure)
    score.append(part)
    output_xml_path.write_bytes(GeneralObjectExporter(score).parse())
    return output_xml_path


def _header(c, page_w, page_h, margin_l, margin_r, title, subtitle, bpm_int, key_label, singer, lyricist, composer, sans_bold, serif_reg) -> None:
    c.setFillColorRGB(0.04, 0.04, 0.04)
    c.setFont(sans_bold, 20.0)
    c.drawCentredString(page_w * 0.5, page_h - 46.0, title)
    c.setFillColorRGB(0.25, 0.25, 0.25)
    c.setFont(serif_reg, 10.0)
    c.drawCentredString(page_w * 0.5, page_h - 64.0, subtitle)
    c.setFillColorRGB(0.05, 0.05, 0.05)
    c.setFont(sans_bold, 11.0)
    c.drawString(margin_l, page_h - 88.0, f"{key_label}    4/4    ♩ = {bpm_int}")
    if (singer or "").strip():
        c.setFont(serif_reg, 10.5)
        c.drawCentredString(page_w * 0.5, page_h - 88.0, f"演唱：{singer.strip()}")
    rights = []
    if (lyricist or "").strip():
        rights.append(f"作词：{lyricist.strip()}")
    if (composer or "").strip():
        rights.append(f"作曲：{composer.strip()}")
    if rights:
        c.setFont(serif_reg, 10.2)
        width = max(c.stringWidth(line, serif_reg, 10.2) for line in rights)
        for i, line in enumerate(rights):
            c.drawString(page_w - margin_r - width, page_h - 84.0 - i * 14.0, line)


def _build_bass_pdf(
    song_title, bpm, key_label, output_pdf_path, chords_by_bar, shared_bass_by_bar, sections, singer, lyricist, composer
) -> Path:
    from reportlab.lib.pagesizes import A4
    from reportlab.pdfgen import canvas

    from accompaniment_pdf import _draw_five_line_note_or_rest
    from chord_engine import parse_key_tonic_pc
    from jianpu_pdf import _ensure_chinese_fonts

    output_pdf_path = Path(output_pdf_path)
    output_pdf_path.parent.mkdir(parents=True, exist_ok=True)
    sans_reg, sans_bold, serif_reg = _ensure_chinese_fonts()
    _, _, prefer_flats = parse_key_tonic_pc(key_label)
    bpm_int = max(30, min(240, int(round(float(bpm)))))
    page_w, page_h = A4
    margin_l, margin_r = 48.0, 42.0
    usable_w = page_w - margin_l - margin_r
    line_sp = 5.6
    n_bars = len(shared_bass_by_bar)
    bars_per_row = 4
    c = canvas.Canvas(str(output_pdf_path), pagesize=A4)
    c.setTitle(f"{song_title} - 贝斯分谱")
    prev_section = ""
    for page_start in range(0, max(1, n_bars), 16):
        if page_start:
            c.showPage()
        _header(
            c, page_w, page_h, margin_l, margin_r, song_title,
            "【贝斯分谱 · 听写 · 与钢琴左手、吉他低音同一条】",
            bpm_int, key_label, singer, lyricist, composer, sans_bold, serif_reg,
        )
        for row in range(4):
            b0 = page_start + row * bars_per_row
            if b0 >= n_bars:
                break
            indices = list(range(b0, min(n_bars, b0 + bars_per_row)))
            bottom = page_h - 150.0 - row * 150.0
            c.setStrokeColorRGB(0.16, 0.16, 0.16)
            c.setLineWidth(0.6)
            for line_i in range(5):
                c.line(margin_l, bottom + line_i * line_sp, margin_l + usable_w, bottom + line_i * line_sp)
            c.setFillColorRGB(0.1, 0.1, 0.1)
            c.setFont(sans_bold, 9)
            c.drawString(margin_l + 2, bottom + 8, "低")
            bar_w = usable_w / bars_per_row
            for i, bi in enumerate(indices):
                x0 = margin_l + i * bar_w
                x1 = x0 + bar_w
                section = sections[bi] if bi < len(sections) else "verse"
                if section != prev_section:
                    c.setFillColorRGB(0.35, 0.28, 0.12)
                    c.setFont(sans_bold, 8)
                    c.drawString(x0 + 2, bottom + 5 * line_sp + 16, section_caption(section))
                    prev_section = section
                for ce in chords_by_bar[bi] if bi < len(chords_by_bar) else []:
                    sym = ce.format_symbol(0, prefer_flats)
                    cx = x0 + 8 + (bar_w - 16) * ((ce.in_bar_beat + 0.1) / 4.0)
                    c.setFillColorRGB(0.05, 0.05, 0.05)
                    c.setFont(sans_bold, 8 if len(sym) > 5 else 10)
                    c.drawString(cx, bottom + 5 * line_sp + 4, sym)
                for ev in shared_bass_by_bar[bi]:
                    dur = int(ev["dur_ticks"])
                    ibs = int(ev["in_bar_start"])
                    nx = x0 + 10 + (bar_w - 20) * ((ibs + min(dur, 4) * 0.25) / 16.0)
                    _draw_five_line_note_or_rest(
                        c, nx, bottom, 18, line_sp, dur, False, list(ev["pitches"]), prefer_flats, sans_bold, stem_dir=-1
                    )
                c.setStrokeColorRGB(0.08, 0.08, 0.08)
                c.setLineWidth(2.0 if bi == n_bars - 1 else 0.8)
                c.line(x1, bottom, x1, bottom + 4 * line_sp)
    c.save()
    return output_pdf_path


def _build_drum_pdf(song_title, bpm, output_pdf_path, drum_grid, sections, singer, lyricist, composer) -> Path:
    from reportlab.lib.pagesizes import A4
    from reportlab.pdfgen import canvas
    from jianpu_pdf import _ensure_chinese_fonts

    output_pdf_path = Path(output_pdf_path)
    output_pdf_path.parent.mkdir(parents=True, exist_ok=True)
    _, sans_bold, serif_reg = _ensure_chinese_fonts()
    bpm_int = max(30, min(240, int(round(float(bpm)))))
    page_w, page_h = A4
    margin_l, margin_r = 48.0, 42.0
    usable_w = page_w - margin_l - margin_r
    line_sp = 6.0
    n_bars = len(drum_grid)
    kind_step = {"hat": 4.2, "snare": 2.0, "kick": -0.6}
    c = canvas.Canvas(str(output_pdf_path), pagesize=A4)
    c.setTitle(f"{song_title} - 鼓谱")
    prev_section = ""
    for page_start in range(0, max(1, n_bars), 16):
        if page_start:
            c.showPage()
        _header(
            c, page_w, page_h, margin_l, margin_r, song_title,
            "【鼓谱 · 听写 · 底鼓 / 军鼓 / 踩镲】",
            bpm_int, "4/4", singer, lyricist, composer, sans_bold, serif_reg,
        )
        for row in range(4):
            b0 = page_start + row * 4
            if b0 >= n_bars:
                break
            indices = list(range(b0, min(n_bars, b0 + 4)))
            bottom = page_h - 148.0 - row * 150.0
            c.setStrokeColorRGB(0.16, 0.16, 0.16)
            c.setLineWidth(0.6)
            for line_i in range(5):
                c.line(margin_l, bottom + line_i * line_sp, margin_l + usable_w, bottom + line_i * line_sp)
            c.setFillColorRGB(0.15, 0.15, 0.15)
            c.setFont(serif_reg, 7.5)
            c.drawString(margin_l, bottom + 5 * line_sp + 22, "踩镲 ×    军鼓 ●    底鼓 ●")
            bar_w = usable_w / 4.0
            for i, bi in enumerate(indices):
                x0 = margin_l + i * bar_w
                section = sections[bi] if bi < len(sections) else "verse"
                if section != prev_section:
                    c.setFillColorRGB(0.35, 0.28, 0.12)
                    c.setFont(sans_bold, 8)
                    c.drawString(x0 + 2, bottom + 5 * line_sp + 8, section_caption(section))
                    prev_section = section
                for ev in drum_grid[bi]:
                    nx = x0 + 12 + (bar_w - 24) * ((int(ev["in_bar_start"]) + 1) / 16.0)
                    for kind in ev["kinds"]:
                        y = bottom + kind_step.get(kind, 2.0) * line_sp
                        c.setFillColorRGB(0.05, 0.05, 0.05)
                        c.setStrokeColorRGB(0.05, 0.05, 0.05)
                        if kind == "hat":
                            c.setFont(sans_bold, 8)
                            c.drawCentredString(nx, y, "×")
                        else:
                            c.circle(nx, y, 2.3, stroke=0, fill=1)
                        c.setLineWidth(0.8)
                        c.line(nx + 2.2, y, nx + 2.2, y + 11)
                c.setStrokeColorRGB(0.08, 0.08, 0.08)
                c.setLineWidth(2.0 if bi == n_bars - 1 else 0.8)
                c.line(x0 + bar_w, bottom, x0 + bar_w, bottom + 4 * line_sp)
    c.save()
    return output_pdf_path
