# -*- coding: utf-8 -*-
"""
app.py
本地 / 公网多用户通用的「批量 MP3 + 歌词自动对齐生成简谱 / 吉他谱 / 钢琴谱」Streamlit Web 工作台
"""

from __future__ import annotations

import hashlib
import importlib
import io
import warnings

# resampy 仍通过 pkg_resources 读数据；setuptools>=81 会在服务器日志里刷这条警告
warnings.filterwarnings(
    "ignore",
    message="pkg_resources is deprecated as an API",
    category=UserWarning,
)
import os
import shutil
import threading
import uuid
import zipfile
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd
import streamlit as st

import accompaniment_pdf as _accompaniment_pdf_mod
import chord_engine as _chord_engine_mod
import ensemble_parts as _ensemble_parts_mod
import jianpu_pdf as _jianpu_pdf_mod
import pipeline as _pipeline_mod

# 每次打开页面都重新加载本地模块，避免黑色窗口里留着旧的出谱代码
for _mod in (
    _jianpu_pdf_mod,
    _chord_engine_mod,
    _ensemble_parts_mod,
    _accompaniment_pdf_mod,
    _pipeline_mod,
):
    importlib.reload(_mod)

from jianpu_pdf import render_pdf_to_png_bytes_list
from pipeline import (
    KEY_OPTIONS,
    SongProcessResult,
    cleanup_expired_sessions,
    decode_text_bytes,
    extract_credits_from_lyrics,
    get_compute_device,
    parse_lyrics_tokens,
    process_single_song,
    regenerate_song_musicxml,
    sanitize_windows_name,
)

# 强制 UTF-8 环境
os.environ.setdefault("PYTHONUTF8", "1")
os.environ.setdefault("PYTHONIOENCODING", "utf-8")

BASE_DIR = Path(__file__).resolve().parent
CACHE_DIR = BASE_DIR / "cache"
OUTPUT_DIR = BASE_DIR / "output"
SHARED_MODELS_DIR = CACHE_DIR / "_models"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
SHARED_MODELS_DIR.mkdir(parents=True, exist_ok=True)

MAX_BATCH_SONGS = 20

GUITAR_KEY_LABELS = {
    "auto": "智能变调夹选调 (自动优选 C/G 调，推荐)",
    "C": "强制 C 调指法 (自动算变调夹)",
    "G": "强制 G 调指法 (自动算变调夹)",
    "orig": "原调指法 (不夹变调夹 Capo 0)",
}
GUITAR_STYLE_LABELS = {
    "auto": "智能匹配 (慢中速 53231323 分解 / 快歌民谣扫弦)",
    "fingerpick": "抒情指弹分解琶音 (六线谱品格数字)",
    "strum": "民谣扫弦律动 (六线谱上下扫弦箭头)",
}
PIANO_MODE_LABELS = {
    "grand_staff_jianpu": "五线谱高低音大谱表 + 和弦 + 简谱数字提示 (推荐)",
    "grand_staff": "标准五线谱高低音大谱表 + 和弦",
    "dual_jianpu": "双手数字简谱直弹版 (右手旋律+左手低音简谱)",
}
PIANO_LH_LABELS = {
    "auto": "智能匹配 (慢中速根五八度分解琶音 / 快歌柱式和弦)",
    "arpeggio": "抒情根五八度分解琶音",
    "block": "律动柱式和弦推进",
}


# ==============================================================================
# 公网多用户并发推理互斥锁与会话隔离
# ==============================================================================

@st.cache_resource
def get_global_inference_lock() -> threading.Lock:
    """进程级全局推理队列锁：防止公网多用户同时触发 GPU/CPU 重度音频分离导致显存或内存溢出"""
    return threading.Lock()


def _init_state() -> None:
    if "session_id" not in st.session_state:
        st.session_state["session_id"] = uuid.uuid4().hex[:12]
        cleanup_expired_sessions(CACHE_DIR, OUTPUT_DIR, max_age_hours=12.0)

    if "song_results" not in st.session_state:
        st.session_state["song_results"] = {}
    else:
        # 兼容升级热重载前旧版会话中的 SongProcessResult 实例
        upgraded = {}
        for k, v in st.session_state["song_results"].items():
            if not hasattr(v, "enable_jianpu"):
                upgraded[k] = SongProcessResult(
                    song_name=v.song_name,
                    mp3_path=v.mp3_path,
                    vocals_path=v.vocals_path,
                    pdf_path=getattr(v, "pdf_path", None),
                    musicxml_path=getattr(v, "musicxml_path", None),
                    cache_song_dir=v.cache_song_dir,
                    bpm=v.bpm,
                    key_label=v.key_label,
                    note_count=v.note_count,
                    lyric_char_count=v.lyric_char_count,
                    lyrics_text=v.lyrics_text,
                    whisper_model=v.whisper_model,
                    min_note_duration=v.min_note_duration,
                    aligned_chars=v.aligned_chars,
                    raw_notes=v.raw_notes,
                    singer=getattr(v, "singer", ""),
                    lyricist=getattr(v, "lyricist", ""),
                    composer=getattr(v, "composer", ""),
                    output_dir=v.pdf_path.parent if getattr(v, "pdf_path", None) else OUTPUT_DIR,
                    enable_jianpu=True,
                    enable_guitar=getattr(v, "enable_guitar", False),
                    enable_piano=getattr(v, "enable_piano", False),
                )
            else:
                upgraded[k] = v
        st.session_state["song_results"] = upgraded
    if "song_order" not in st.session_state:
        st.session_state["song_order"] = []
    if "song_credits_draft" not in st.session_state:
        st.session_state["song_credits_draft"] = {}


def _get_session_dirs() -> Tuple[Path, Path]:
    sid = st.session_state["session_id"]
    s_cache = CACHE_DIR / "sessions" / sid
    s_out = OUTPUT_DIR / "sessions" / sid
    s_cache.mkdir(parents=True, exist_ok=True)
    s_out.mkdir(parents=True, exist_ok=True)
    return s_cache, s_out


def _iter_score_files(res: SongProcessResult):
    """当前歌曲已经生成、并且文件还在的谱。"""
    rows = []

    def add(enabled: bool, key: str, label: str, pdf: Optional[Path], xml: Optional[Path]) -> None:
        if enabled and pdf is not None:
            rows.append((key, label, pdf, xml))

    add(res.enable_jianpu, "jianpu", "📄 简谱", res.pdf_path, res.musicxml_path)
    add(res.enable_guitar, "gsolo", "🎸 吉他独奏", res.guitar_pdf_path, res.guitar_xml_path)
    add(
        res.enable_guitar,
        "gens",
        "🎸 吉他合奏",
        getattr(res, "guitar_ensemble_pdf_path", None),
        getattr(res, "guitar_ensemble_xml_path", None),
    )
    add(res.enable_piano, "psolo", "🎹 钢琴独奏", res.piano_pdf_path, res.piano_xml_path)
    add(
        res.enable_piano,
        "pens",
        "🎹 钢琴合奏",
        getattr(res, "piano_ensemble_pdf_path", None),
        getattr(res, "piano_ensemble_xml_path", None),
    )
    add(True, "bass", "🎵 贝斯", getattr(res, "bass_pdf_path", None), getattr(res, "bass_xml_path", None))
    add(True, "drum", "🥁 鼓", getattr(res, "drum_pdf_path", None), getattr(res, "drum_xml_path", None))
    add(True, "lead", "🎶 主奏旋律", getattr(res, "lead_pdf_path", None), getattr(res, "lead_xml_path", None))
    return rows


def _mirror_to_local_output(res: SongProcessResult) -> None:
    """同步镜像已勾选生成的曲谱到根目录 ./output 方便本地桌面直接查看"""
    pairs = []
    for _, _, pdf, xml in _iter_score_files(res):
        if pdf is not None:
            pairs.append((pdf, OUTPUT_DIR / pdf.name))
        if xml is not None:
            pairs.append((xml, OUTPUT_DIR / xml.name))
    for src, dst in pairs:
        try:
            if src is not None and src.exists() and src.resolve() != dst.resolve():
                shutil.copy2(src, dst)
        except Exception:
            pass


# ==============================================================================
# 页面基础配置
# ==============================================================================
st.set_page_config(
    page_title="批量 MP3 + 歌词自动生成简谱 / 吉他谱 / 钢琴谱工作台",
    page_icon="🎵",
    layout="wide",
)

st.markdown(
    """
    <style>
    .block-container { padding-top: 1.4rem; padding-bottom: 2.5rem; }
    div[data-testid="stMetricValue"] { font-size: 1.35rem; }
    </style>
    """,
    unsafe_allow_html=True,
)


def _pair_uploaded_files(
    uploaded_files: List,
) -> Tuple[Dict[str, Tuple[object, object]], List[str], List[str]]:
    mp3_map: Dict[str, object] = {}
    txt_map: Dict[str, object] = {}

    for uf in uploaded_files:
        p = Path(uf.name)
        ext = p.suffix.lower()
        stem = p.stem.strip()
        if ext == ".mp3":
            mp3_map[stem] = uf
        elif ext == ".txt":
            txt_map[stem] = uf

    all_stems = sorted(set(mp3_map.keys()) | set(txt_map.keys()))
    paired: Dict[str, Tuple[object, object]] = {}
    only_mp3: List[str] = []
    only_txt: List[str] = []

    for stem in all_stems:
        has_mp3 = stem in mp3_map
        has_txt = stem in txt_map
        if has_mp3 and has_txt:
            paired[stem] = (mp3_map[stem], txt_map[stem])
        elif has_mp3:
            only_mp3.append(mp3_map[stem].name)
        elif has_txt:
            only_txt.append(txt_map[stem].name)

    return paired, only_mp3, only_txt


def _build_zip_bytes(
    results: Dict[str, SongProcessResult],
    order: List[str],
    mode: str = "both",
) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name in order:
            res = results.get(name)
            if not res:
                continue
            for _, _, pdf, xml in _iter_score_files(res):
                if mode in ("both", "pdf") and pdf is not None and pdf.exists():
                    zf.write(pdf, arcname=pdf.name)
                if mode in ("both", "xml") and xml is not None and xml.exists():
                    zf.write(xml, arcname=xml.name)
    buf.seek(0)
    return buf.getvalue()


_init_state()

# ==============================================================================
# 侧边栏：全局参数设置与运行状态
# ==============================================================================
with st.sidebar:
    st.header("⚙️ 全局参数设置")

    device_code, device_desc = get_compute_device()
    if device_code == "cuda":
        st.success(f"⚡ 硬件检测：{device_desc}")
    else:
        st.info(f"💻 硬件检测：{device_desc}")

    min_note_duration = st.slider(
        "最小音符时值过滤阈值（秒）",
        min_value=0.05,
        max_value=0.25,
        value=0.11,
        step=0.01,
        help="过滤人声颤音、呼吸杂音产生的极短碎音符；数值越大曲谱越简洁，数值越小保留转音细节越多。",
    )

    fix_bpm_range = st.checkbox(
        "开启 BPM 倍速折半修正 (限制在 65-145 区间)",
        value=True,
        help="勾选后自动对 >145 BPM 折半、对 <65 BPM 翻倍，避免鼓点双倍速误判。",
    )

    whisper_model_name = st.selectbox(
        "Whisper 对齐模型大小",
        options=["small", "medium", "large-v3"],
        index=0,
        help="small 速度最快、显存占用低；medium / large-v3 咬字边界更精细但耗时增加。",
    )

    st.divider()
    st.caption(f"📁 本地曲谱输出目录：`{OUTPUT_DIR}`")
    st.caption("💡 伴奏和弦识别直接复用当前音频特征引擎，无需额外大模型、零额外显存占用。")


# ==============================================================================
# 主界面头部与上传配对区
# ==============================================================================
st.title("🎼 批量 MP3 + 歌词自动生成简谱 / 吉他谱 / 钢琴谱工作台")
st.markdown(
    "支持一次性拖入多首 **同名 `.mp3` 音频与 `.txt` 纯文本歌词**，自动完成：**纯人声分离 → BPM/调性/和弦识别 → "
    "逐字时间轴强制对齐 → 同一套小节写出简谱、独奏谱和合奏分谱。歌里有贝斯、鼓或一条清楚的主奏旋律时，会多出对应分谱**。"
)

st.subheader("1️⃣ 批量文件拖拽上传与曲谱署名（可选）")
uploaded_files = st.file_uploader(
    "请同时拖入一首或多首同名 `.mp3` 与 `.txt` 文件（例如：`青花瓷.mp3` + `青花瓷.txt`）",
    type=["mp3", "txt"],
    accept_multiple_files=True,
)

paired_songs: Dict[str, Tuple[object, object]] = {}
decoded_lyrics_cache: Dict[str, str] = {}

if uploaded_files:
    paired_songs, unmatched_mp3, unmatched_txt = _pair_uploaded_files(uploaded_files)

    col_stat1, col_stat2, col_stat3 = st.columns(3)
    col_stat1.metric("✅ 已成功配对歌曲", f"{len(paired_songs)} 首")
    col_stat2.metric("⚠️ 缺少同名歌词 (.txt)", f"{len(unmatched_mp3)} 个")
    col_stat3.metric("⚠️ 缺少同名音频 (.mp3)", f"{len(unmatched_txt)} 个")

    if unmatched_mp3 or unmatched_txt:
        warn_parts: List[str] = []
        if unmatched_mp3:
            warn_parts.append(f"**缺少同名 `.txt` 歌词的音频**：{', '.join(unmatched_mp3)}")
        if unmatched_txt:
            warn_parts.append(f"**缺少同名 `.mp3` 音频的歌词**：{', '.join(unmatched_txt)}")
        st.warning("检测到未配对文件（请核对文件名是否完全一致）：\n\n" + "\n\n".join(warn_parts))

    if len(paired_songs) > MAX_BATCH_SONGS:
        st.warning(f"单次最多批量处理 {MAX_BATCH_SONGS} 首歌曲，当前将仅取前 {MAX_BATCH_SONGS} 首配对歌曲。")
        paired_songs = dict(list(paired_songs.items())[:MAX_BATCH_SONGS])

    if paired_songs:
        st.caption(
            "💡 **可选曲谱署名**：双击下方表格中的 **歌手 / 词作者 / 曲作者** 单元格即可填写（若 `.txt` 含 `演唱：/作词：/作曲：` 会自动识别）；**留空则曲谱上自动隐藏不显示**。"
        )
        pair_rows = []
        credits_draft: Dict[str, Dict[str, str]] = st.session_state["song_credits_draft"]

        for s_name, (mp3_uf, txt_uf) in paired_songs.items():
            raw_txt = txt_uf.getvalue()
            txt_str = decode_text_bytes(raw_txt)
            decoded_lyrics_cache[s_name] = txt_str
            char_cnt = len(parse_lyrics_tokens(txt_str))
            size_mb = len(mp3_uf.getvalue()) / (1024 * 1024)

            if s_name not in credits_draft:
                credits_draft[s_name] = extract_credits_from_lyrics(txt_str)

            cur_c = credits_draft[s_name]
            pair_rows.append(
                {
                    "歌名": s_name,
                    "歌手 (可选)": cur_c.get("singer", ""),
                    "词作者 (可选)": cur_c.get("lyricist", ""),
                    "曲作者 (可选)": cur_c.get("composer", ""),
                    "音频大小": f"{size_mb:.2f} MB",
                    "有效歌词字数": char_cnt,
                }
            )

        edited_pair_df = st.data_editor(
            pd.DataFrame(pair_rows),
            key="paired_credits_editor",
            width="stretch",
            hide_index=True,
            disabled=["歌名", "音频大小", "有效歌词字数"],
            column_config={
                "歌名": st.column_config.TextColumn("歌名", width="medium"),
                "歌手 (可选)": st.column_config.TextColumn(
                    "歌手 (可选，未填不显示)", default="", max_chars=40
                ),
                "词作者 (可选)": st.column_config.TextColumn(
                    "词作者 (可选，未填不显示)", default="", max_chars=40
                ),
                "曲作者 (可选)": st.column_config.TextColumn(
                    "曲作者 (可选，未填不显示)", default="", max_chars=40
                ),
            },
        )

        for _, r in edited_pair_df.iterrows():
            sn = str(r["歌名"])
            credits_draft[sn] = {
                "singer": "" if pd.isna(r["歌手 (可选)"]) else str(r["歌手 (可选)"]).strip(),
                "lyricist": "" if pd.isna(r["词作者 (可选)"]) else str(r["词作者 (可选)"]).strip(),
                "composer": "" if pd.isna(r["曲作者 (可选)"]) else str(r["曲作者 (可选)"]).strip(),
            }


# ==============================================================================
# 输出曲谱种类自由选择（默认选中简谱，可取消；可单选或多选简谱 / 吉他谱 / 钢琴谱）
# ==============================================================================
st.subheader("2️⃣ 选择要输出的曲谱类型（可单选或多选）")

col_opt_v, col_opt_g, col_opt_p = st.columns(3)
with col_opt_v:
    batch_enable_jianpu = st.checkbox(
        "📄 简谱 (.pdf + .musicxml)",
        value=True,
        help="标准数字简谱（带高低音点/减时线/连音线/歌词）。默认勾选，若只需要吉他谱或钢琴谱可取消勾选。",
    )
with col_opt_g:
    batch_enable_guitar = st.checkbox(
        "🎸 吉他谱 (.pdf + .musicxml)",
        value=False,
        help="吉他同时出独奏弹唱谱和合奏节奏谱。合奏吉他只弹中高音弦，低音和钢琴、贝斯用同一条。",
    )
with col_opt_p:
    batch_enable_piano = st.checkbox(
        "🎹 钢琴谱 (.pdf + .musicxml)",
        value=False,
        help="钢琴同时出独奏弹唱谱和合奏伴奏谱。独奏右手是旋律；合奏右手是和弦，左手与贝斯同一条低音。",
    )

any_score_selected = batch_enable_jianpu or batch_enable_guitar or batch_enable_piano
if not any_score_selected:
    st.warning("⚠️ 请至少勾选一种要生成的曲谱类型（简谱 / 吉他谱 / 钢琴谱）。")

batch_guitar_play_key = "auto"
batch_guitar_style = "auto"
batch_piano_mode = "grand_staff_jianpu"
batch_piano_lh_style = "auto"

if batch_enable_guitar or batch_enable_piano:
    with st.container(border=True):
        c_sub1, c_sub2 = st.columns(2)
        if batch_enable_guitar:
            with c_sub1:
                st.markdown("**🎸 吉他弹唱谱细节偏好**")
                batch_guitar_play_key = st.selectbox(
                    "吉他选调与变调夹 (Capo) 策略",
                    options=list(GUITAR_KEY_LABELS.keys()),
                    format_func=lambda k: GUITAR_KEY_LABELS[k],
                    index=0,
                    key="batch_g_key",
                )
                batch_guitar_style = st.selectbox(
                    "六线谱右手伴奏型",
                    options=list(GUITAR_STYLE_LABELS.keys()),
                    format_func=lambda k: GUITAR_STYLE_LABELS[k],
                    index=0,
                    key="batch_g_style",
                )
        if batch_enable_piano:
            with c_sub2:
                st.markdown("**🎹 钢琴弹唱伴奏谱细节偏好**")
                batch_piano_mode = st.selectbox(
                    "钢琴谱面记谱模式",
                    options=list(PIANO_MODE_LABELS.keys()),
                    format_func=lambda k: PIANO_MODE_LABELS[k],
                    index=0,
                    key="batch_p_mode",
                )
                batch_piano_lh_style = st.selectbox(
                    "左手低音伴奏织体",
                    options=list(PIANO_LH_LABELS.keys()),
                    format_func=lambda k: PIANO_LH_LABELS[k],
                    index=0,
                    key="batch_p_lh",
                )
        st.caption("勾选吉他或钢琴后，会同时给出独奏谱和合奏谱。贝斯、鼓、主奏旋律按歌里实际听到的声音生成，没有就不写。")

start_btn = st.button(
    "🚀 开始批量处理已配对歌曲",
    type="primary",
    disabled=(len(paired_songs) == 0 or not any_score_selected),
    width="stretch",
)

if start_btn and paired_songs and any_score_selected:
    session_cache_dir, session_output_dir = _get_session_dirs()
    infer_lock = get_global_inference_lock()
    queue_placeholder = st.empty()

    acquired_immediately = infer_lock.acquire(blocking=False)
    if not acquired_immediately:
        queue_placeholder.info(
            "⏳ 当前服务器正在处理前序音频任务，您的任务已自动进入安全排队队列，请勿关闭页面，马上开始..."
        )
        infer_lock.acquire()
    queue_placeholder.empty()

    try:
        total_songs = len(paired_songs)
        overall_bar = st.progress(0.0, text=f"准备处理，共 {total_songs} 首歌曲...")
        stage_box = st.status("正在启动音频与歌词对齐流水线...", expanded=True)

        new_results: Dict[str, SongProcessResult] = dict(st.session_state["song_results"])
        new_order: List[str] = list(st.session_state["song_order"])
        failures: List[Tuple[str, str]] = []
        credits_draft = st.session_state["song_credits_draft"]

        for idx, (song_name, (mp3_uf, txt_uf)) in enumerate(paired_songs.items(), start=1):
            safe_name = sanitize_windows_name(song_name)
            mp3_bytes = mp3_uf.getvalue()
            audio_fp = hashlib.md5(
                mp3_bytes[:65536] + str(len(mp3_bytes)).encode("utf-8")
            ).hexdigest()[:10]
            content_cache_root = CACHE_DIR / "by_audio" / audio_fp
            content_cache_root.mkdir(parents=True, exist_ok=True)

            legacy_song_cache = CACHE_DIR / safe_name
            target_song_cache = content_cache_root / safe_name
            target_song_cache.mkdir(parents=True, exist_ok=True)
            if (
                not (target_song_cache / "vocals.wav").exists()
                and (legacy_song_cache / "vocals.wav").exists()
                and (legacy_song_cache / f"{safe_name}.mp3").exists()
                and (legacy_song_cache / f"{safe_name}.mp3").stat().st_size == len(mp3_bytes)
            ):
                for fname in ("vocals.wav", "raw_basic_pitch_notes.json"):
                    src_f = legacy_song_cache / fname
                    if src_f.exists():
                        shutil.copy2(src_f, target_song_cache / fname)
                for af in legacy_song_cache.glob("align_*.json"):
                    shutil.copy2(af, target_song_cache / af.name)

            saved_mp3_path = session_cache_dir / f"{safe_name}.mp3"
            saved_mp3_path.write_bytes(mp3_bytes)

            lyrics_text = decoded_lyrics_cache.get(
                song_name, decode_text_bytes(txt_uf.getvalue())
            )
            (session_cache_dir / f"{safe_name}.txt").write_text(
                lyrics_text, encoding="utf-8"
            )

            c_info = credits_draft.get(song_name, {})

            def _on_stage(
                step_num: int,
                step_desc: str,
                s_idx: int = idx,
                s_title: str = song_name,
            ) -> None:
                frac = ((s_idx - 1) + (step_num - 1) / 4.0) / total_songs
                overall_bar.progress(
                    min(0.99, frac),
                    text=f"[{s_idx}/{total_songs}] 《{s_title}》 — {step_desc}",
                )
                stage_box.update(
                    label=f"正在处理 [{s_idx}/{total_songs}] 《{s_title}》：{step_desc}",
                    state="running",
                )
                stage_box.write(f"🎵 **《{s_title}》** → {step_desc}")

            try:
                res = process_single_song(
                    song_name=song_name,
                    mp3_path=saved_mp3_path,
                    lyrics_text=lyrics_text,
                    cache_dir=content_cache_root,
                    output_dir=session_output_dir,
                    models_dir=SHARED_MODELS_DIR,
                    min_note_duration=min_note_duration,
                    fix_bpm_range=fix_bpm_range,
                    whisper_model_name=whisper_model_name,
                    singer=c_info.get("singer", ""),
                    lyricist=c_info.get("lyricist", ""),
                    composer=c_info.get("composer", ""),
                    enable_jianpu=batch_enable_jianpu,
                    enable_guitar=batch_enable_guitar,
                    enable_piano=batch_enable_piano,
                    guitar_play_key=batch_guitar_play_key,
                    guitar_style=batch_guitar_style,
                    piano_notation_mode=batch_piano_mode,
                    piano_lh_style=batch_piano_lh_style,
                    stage_callback=_on_stage,
                )
                _mirror_to_local_output(res)
                new_results[song_name] = res
                if song_name not in new_order:
                    new_order.append(song_name)
            except Exception as exc:
                failures.append((song_name, str(exc)))
                stage_box.write(f"❌ **《{song_name}》处理失败**：`{exc}`")

            overall_bar.progress(
                idx / total_songs,
                text=f"已完成 {idx}/{total_songs} 首歌曲",
            )

        st.session_state["song_results"] = new_results
        st.session_state["song_order"] = new_order

        if failures:
            stage_box.update(
                label=f"批量处理结束：成功 {total_songs - len(failures)} 首，失败 {len(failures)} 首",
                state="error",
                expanded=True,
            )
            for f_name, f_err in failures:
                st.error(f"《{f_name}》跳过，原因：{f_err}")
        else:
            stage_box.update(
                label=f"✅ 全部 {total_songs} 首歌曲处理完成！已输出所选曲谱 (.pdf + .musicxml)",
                state="complete",
                expanded=False,
            )
            st.toast(f"已完成 {total_songs} 首歌曲的曲谱生成！", icon="🎉")
    finally:
        infer_lock.release()


# ==============================================================================
# 交互式结果工作台：表格自由增减简谱/吉他谱/钢琴谱 + 多标签在线预览 + 打包下载
# ==============================================================================
song_results: Dict[str, SongProcessResult] = st.session_state["song_results"]
song_order: List[str] = [s for s in st.session_state["song_order"] if s in song_results]

if song_order:
    st.divider()
    st.subheader("3️⃣ 交互式结果工作台")

    col_hdr1, col_hdr2, col_hdr3 = st.columns([2.1, 1.05, 1.05])
    with col_hdr1:
        st.caption(
            "💡 双击表格可修改 **BPM / 调性 / 署名**，也可随时勾选或取消 **简谱 / 吉他谱 / 钢琴谱** 列一键重生成！"
        )
    with col_hdr2:
        pdf_zip_bytes = _build_zip_bytes(song_results, song_order, mode="pdf")
        ts_str = datetime.now().strftime("%Y%m%d_%H%M%S")
        st.download_button(
            label="📄 一键下载全部已选 PDF (.zip)",
            data=pdf_zip_bytes,
            file_name=f"曲谱PDF合集_{ts_str}.zip",
            mime="application/zip",
            type="primary",
            width="stretch",
        )
    with col_hdr3:
        all_zip_bytes = _build_zip_bytes(song_results, song_order, mode="both")
        st.download_button(
            label="📦 打包下载 PDF + MusicXML (.zip)",
            data=all_zip_bytes,
            file_name=f"曲谱PDF与MusicXML全套_{ts_str}.zip",
            mime="application/zip",
            width="stretch",
        )

    table_records = []
    for name in song_order:
        r = song_results[name]
        table_records.append(
            {
                "歌名": r.song_name,
                "BPM": int(r.bpm),
                "调性": r.key_label if r.key_label in KEY_OPTIONS else KEY_OPTIONS[0],
                "📄 简谱": bool(r.enable_jianpu),
                "🎸 吉他谱": bool(r.enable_guitar),
                "🎹 钢琴谱": bool(r.enable_piano),
                "歌手 (可选)": r.singer,
                "词作者 (可选)": r.lyricist,
                "曲作者 (可选)": r.composer,
                "音符数": r.note_count,
            }
        )

    df_summary = pd.DataFrame(table_records)
    edited_df = st.data_editor(
        df_summary,
        key="result_table_editor",
        width="stretch",
        hide_index=True,
        disabled=["歌名", "音符数"],
        column_config={
            "BPM": st.column_config.NumberColumn(
                "BPM (拍/分)", min_value=30, max_value=240, step=1, format="%d"
            ),
            "调性": st.column_config.SelectboxColumn(
                "调性 (首调 1=X)", options=KEY_OPTIONS, required=True
            ),
            "📄 简谱": st.column_config.CheckboxColumn(
                "📄 简谱", help="是否输出标准数字简谱"
            ),
            "🎸 吉他谱": st.column_config.CheckboxColumn(
                "🎸 吉他谱", help="是否输出吉他弹唱六线谱"
            ),
            "🎹 钢琴谱": st.column_config.CheckboxColumn(
                "🎹 钢琴谱", help="是否输出钢琴弹唱伴奏谱"
            ),
            "歌手 (可选)": st.column_config.TextColumn(
                "歌手 (未填不显示)", default="", max_chars=40
            ),
            "词作者 (可选)": st.column_config.TextColumn(
                "词作者 (未填不显示)", default="", max_chars=40
            ),
            "曲作者 (可选)": st.column_config.TextColumn(
                "曲作者 (未填不显示)", default="", max_chars=40
            ),
        },
    )

    changed_rows = []
    empty_selection_songs: List[str] = []
    for _, row in edited_df.iterrows():
        s_name = str(row["歌名"])
        new_bpm = int(row["BPM"])
        new_key = str(row["调性"])
        new_ej = bool(row["📄 简谱"])
        new_eg = bool(row["🎸 吉他谱"])
        new_ep = bool(row["🎹 钢琴谱"])
        new_singer = "" if pd.isna(row["歌手 (可选)"]) else str(row["歌手 (可选)"]).strip()
        new_lyricist = "" if pd.isna(row["词作者 (可选)"]) else str(row["词作者 (可选)"]).strip()
        new_composer = "" if pd.isna(row["曲作者 (可选)"]) else str(row["曲作者 (可选)"]).strip()

        if not (new_ej or new_eg or new_ep):
            empty_selection_songs.append(s_name)

        orig = song_results[s_name]
        if (
            new_bpm != int(orig.bpm)
            or new_key != orig.key_label
            or new_ej != bool(orig.enable_jianpu)
            or new_eg != bool(orig.enable_guitar)
            or new_ep != bool(orig.enable_piano)
            or new_singer != orig.singer
            or new_lyricist != orig.lyricist
            or new_composer != orig.composer
        ):
            changed_rows.append(
                (s_name, new_bpm, new_key, new_ej, new_eg, new_ep, new_singer, new_lyricist, new_composer)
            )

    if empty_selection_songs:
        st.warning(f"⚠️ 《{'》、《'.join(empty_selection_songs)}》请至少勾选一种曲谱类型（简谱 / 吉他谱 / 钢琴谱）。")

    if st.button(
        f"💾 应用表格修改并快速重生成 ({len(changed_rows)} 首待更新)",
        disabled=(len(changed_rows) == 0 or len(empty_selection_songs) > 0),
    ):
        with st.spinner("正在快速刷新所选曲谱..."):
            for s_name, nbpm, nkey, nej, neg, nep, nsinger, nlyr, ncomp in changed_rows:
                updated = regenerate_song_musicxml(
                    prev_result=song_results[s_name],
                    new_bpm=nbpm,
                    new_key_label=nkey,
                    min_note_duration=min_note_duration,
                    new_singer=nsinger,
                    new_lyricist=nlyr,
                    new_composer=ncomp,
                    enable_jianpu=nej,
                    enable_guitar=neg,
                    enable_piano=nep,
                )
                _mirror_to_local_output(updated)
                st.session_state["song_results"][s_name] = updated
                st.session_state["song_credits_draft"][s_name] = {
                    "singer": nsinger,
                    "lyricist": nlyr,
                    "composer": ncomp,
                }
        st.success(f"已按最新参数与谱种选择更新 {len(changed_rows)} 首歌曲！")
        st.rerun()

    # ==========================================================================
    # 单曲深度试听、多谱种分标签在线预览与细节微调工作台
    # ==========================================================================
    st.markdown("### 🔍 单曲试听、曲谱预览与细节微调")
    selected_song = st.selectbox(
        "选择要查看曲谱或微调的歌曲：",
        options=song_order,
        index=0,
    )
    cur_res = song_results[selected_song]

    col_audio1, col_audio2 = st.columns(2)
    with col_audio1:
        st.caption("🎧 原曲音频 (.mp3)")
        if cur_res.mp3_path.exists():
            st.audio(str(cur_res.mp3_path), format="audio/mp3")
    with col_audio2:
        st.caption("🎤 分离纯人声 (vocals.wav)")
        if cur_res.vocals_path.exists():
            st.audio(str(cur_res.vocals_path), format="audio/wav")

    score_files = [
        (key, label, pdf, xml)
        for key, label, pdf, xml in _iter_score_files(cur_res)
        if pdf is not None and pdf.exists()
    ]
    heard = []
    if getattr(cur_res, "has_bass", False):
        heard.append("贝斯")
    if getattr(cur_res, "has_drums", False):
        heard.append("鼓")
    if getattr(cur_res, "has_lead", False):
        heard.append("主奏旋律")
    if cur_res.enable_guitar or cur_res.enable_piano:
        if heard:
            st.caption("这首歌的合奏里另外写出了：" + "、".join(heard) + "。吉他、钢琴和贝斯用的是同一条低音。")
        else:
            st.caption("这首歌没有分出足够清楚的贝斯、鼓或单旋律主奏，所以合奏包里只有吉他和钢琴。")
    if score_files:
        tabs = st.tabs([label for _, label, _, _ in score_files])
        for tab_obj, (kind, label, pdf, xml) in zip(tabs, score_files):
            with tab_obj:
                d1, d2 = st.columns(2)
                with d1:
                    st.download_button(
                        label=f"下载 {label} PDF",
                        data=pdf.read_bytes(),
                        file_name=pdf.name,
                        mime="application/pdf",
                        type="primary",
                        key=f"dl_pdf_{kind}_{selected_song}",
                        width="stretch",
                    )
                with d2:
                    if xml is not None and xml.exists():
                        st.download_button(
                            label=f"下载 {label} MusicXML",
                            data=xml.read_bytes(),
                            file_name=xml.name,
                            mime="application/vnd.recordare.musicxml+xml",
                            key=f"dl_xml_{kind}_{selected_song}",
                            width="stretch",
                        )
                for p_i, png_data in enumerate(
                    render_pdf_to_png_bytes_list(pdf, max_pages=4, scale=1.6), start=1
                ):
                    st.image(
                        png_data,
                        caption=f"《{selected_song}》{label} — 第 {p_i} 页",
                        width="stretch",
                    )

    with st.expander(
        f"✏️ 微调《{selected_song}》输出谱种（简谱 / 吉他谱 / 钢琴谱）、伴奏织体、署名与歌词",
        expanded=False,
    ):
        st.markdown("##### 📄🎸🎹 输出谱种开关与伴奏细节（无需重新分离人声，秒级出谱）")
        ck1, ck2, ck3 = st.columns(3)
        with ck1:
            single_en_jianpu = st.checkbox(
                "📄 输出《简谱》",
                value=bool(cur_res.enable_jianpu),
                key=f"s_ej_{selected_song}",
            )
        with ck2:
            single_en_guitar = st.checkbox(
                "🎸 输出《吉他谱》",
                value=bool(cur_res.enable_guitar),
                key=f"s_eg_{selected_song}",
            )
        with ck3:
            single_en_piano = st.checkbox(
                "🎹 输出《钢琴谱》",
                value=bool(cur_res.enable_piano),
                key=f"s_ep_{selected_song}",
            )

        single_any = single_en_jianpu or single_en_guitar or single_en_piano
        if not single_any:
            st.warning("⚠️ 请至少勾选一种要输出的曲谱类型。")

        ca1, ca2 = st.columns(2)
        with ca1:
            g_keys_list = list(GUITAR_KEY_LABELS.keys())
            single_g_key = st.selectbox(
                "吉他选调 / 变调夹策略",
                options=g_keys_list,
                index=g_keys_list.index(cur_res.guitar_play_key) if cur_res.guitar_play_key in g_keys_list else 0,
                format_func=lambda k: GUITAR_KEY_LABELS[k],
                disabled=(not single_en_guitar),
                key=f"s_gk_{selected_song}",
            )
            g_styles_list = list(GUITAR_STYLE_LABELS.keys())
            single_g_style = st.selectbox(
                "吉他右手伴奏型",
                options=g_styles_list,
                index=g_styles_list.index(cur_res.guitar_style) if cur_res.guitar_style in g_styles_list else 0,
                format_func=lambda k: GUITAR_STYLE_LABELS[k],
                disabled=(not single_en_guitar),
                key=f"s_gs_{selected_song}",
            )
        with ca2:
            p_modes_list = list(PIANO_MODE_LABELS.keys())
            single_p_mode = st.selectbox(
                "钢琴谱面记谱模式",
                options=p_modes_list,
                index=p_modes_list.index(cur_res.piano_notation_mode) if cur_res.piano_notation_mode in p_modes_list else 0,
                format_func=lambda k: PIANO_MODE_LABELS[k],
                disabled=(not single_en_piano),
                key=f"s_pm_{selected_song}",
            )
            p_lhs_list = list(PIANO_LH_LABELS.keys())
            single_p_lh = st.selectbox(
                "钢琴左手伴奏织体",
                options=p_lhs_list,
                index=p_lhs_list.index(cur_res.piano_lh_style) if cur_res.piano_lh_style in p_lhs_list else 0,
                format_func=lambda k: PIANO_LH_LABELS[k],
                disabled=(not single_en_piano),
                key=f"s_pl_{selected_song}",
            )

        st.caption("重生成时，勾选的吉他和钢琴都会同时写出独奏谱和合奏谱。")

        st.divider()
        c_meta1, c_meta2, c_meta3 = st.columns(3)
        with c_meta1:
            edit_singer = st.text_input(
                "歌手 / 演唱（可选，留空不显示）",
                value=cur_res.singer,
                key=f"singer_input_{selected_song}",
                placeholder="不填则谱头不显示",
            )
        with c_meta2:
            edit_lyricist = st.text_input(
                "词作者（可选，留空不显示）",
                value=cur_res.lyricist,
                key=f"lyricist_input_{selected_song}",
                placeholder="不填则谱头不显示",
            )
        with c_meta3:
            edit_composer = st.text_input(
                "曲作者（可选，留空不显示）",
                value=cur_res.composer,
                key=f"composer_input_{selected_song}",
                placeholder="不填则谱头不显示",
            )

        edited_lyrics = st.text_area(
            f"《{selected_song}》歌词编辑区（可在长转音汉字后加 `-` 延长连音占位）",
            value=cur_res.lyrics_text,
            height=190,
            key=f"lyrics_editor_{selected_song}",
        )

        if st.button(
            f"🔄 应用并单曲重生成《{selected_song}》",
            key=f"btn_regen_{selected_song}",
            type="primary",
            disabled=(not single_any),
            width="stretch",
        ):
            with st.spinner(f"正在生成《{selected_song}》所选曲谱 (.pdf + .musicxml) ..."):
                refreshed = regenerate_song_musicxml(
                    prev_result=cur_res,
                    new_bpm=cur_res.bpm,
                    new_key_label=cur_res.key_label,
                    new_lyrics_text=edited_lyrics,
                    min_note_duration=min_note_duration,
                    new_singer=edit_singer,
                    new_lyricist=edit_lyricist,
                    new_composer=edit_composer,
                    enable_jianpu=single_en_jianpu,
                    enable_guitar=single_en_guitar,
                    enable_piano=single_en_piano,
                    guitar_play_key=single_g_key,
                    guitar_style=single_g_style,
                    piano_notation_mode=single_p_mode,
                    piano_lh_style=single_p_lh,
                )
                _mirror_to_local_output(refreshed)
                st.session_state["song_results"][selected_song] = refreshed
                st.session_state["song_credits_draft"][selected_song] = {
                    "singer": edit_singer.strip(),
                    "lyricist": edit_lyricist.strip(),
                    "composer": edit_composer.strip(),
                }
            st.success(f"《{selected_song}》所选曲谱已刷新！")
            st.rerun()
