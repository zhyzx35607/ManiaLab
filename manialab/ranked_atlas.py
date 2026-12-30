"""Strictly read-only local osu!mania Ranked/online pattern atlas for Few-Shot RAG.

Scans a local ``osu!\\Songs`` folder (read-only!) to index compact 4-bar ASCII
excerpts of genuine human-mapped 6–10K charts into ``data_root/ranked_atlas.json``.
Exemplars serve purely as spatial/ergonomic aesthetic references for the LLM
co-mapper — never copied verbatim and never committed to Git.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import json
import math
import os
from pathlib import Path
import re
import tempfile
import threading
import time
from typing import Any


ATLAS_SCHEMA_VERSION = 1
ATLAS_FILENAME = "ranked_atlas.json"

_EXCLUDED_TOKENS = ("manialab", "mug", "krr")
_CJK_RE = re.compile(r"[\u4e00-\u9fff]")
_MODE_RE = re.compile(r"^\s*Mode\s*:\s*(\d+)", re.MULTILINE)
_CS_RE = re.compile(r"^\s*CircleSize\s*:\s*([0-9]+(?:\.[0-9]+)?)", re.MULTILINE)
_SETID_RE = re.compile(r"^\s*BeatmapSetID\s*:\s*(-?\d+)", re.MULTILINE)
_TITLE_U_RE = re.compile(r"^\s*TitleUnicode\s*:\s*(.+)", re.MULTILINE)
_TITLE_RE = re.compile(r"^\s*Title\s*:\s*(.+)", re.MULTILINE)
_ARTIST_U_RE = re.compile(r"^\s*ArtistUnicode\s*:\s*(.+)", re.MULTILINE)
_ARTIST_RE = re.compile(r"^\s*Artist\s*:\s*(.+)", re.MULTILINE)
_CREATOR_RE = re.compile(r"^\s*Creator\s*:\s*(.+)", re.MULTILINE)
_VERSION_RE = re.compile(r"^\s*Version\s*:\s*(.+)", re.MULTILINE)

_CACHE_LOCK = threading.RLock()
_ATLAS_CACHE: dict[str, tuple[float, int, dict[str, Any]]] = {}


def default_osu_songs_dir() -> Path | None:
    """Read-only probe of common Windows osu! Songs locations."""
    candidates: list[Path] = [
        Path(r"D:\Program Files\osu!\Songs"),
        Path(r"C:\Program Files\osu!\Songs"),
        Path(r"D:\osu!\Songs"),
        Path(r"C:\osu!\Songs"),
    ]
    local_app = os.environ.get("LOCALAPPDATA")
    if local_app:
        candidates.append(Path(local_app) / "osu!" / "Songs")
    for cand in candidates:
        try:
            if cand.is_dir():
                return cand
        except OSError:
            continue
    return None


def _match_str(pattern: re.Pattern[str], text: str) -> str:
    m = pattern.search(text)
    return m.group(1).strip() if m else ""


def _parse_header(path: Path) -> dict[str, Any] | None:
    try:
        with path.open("rb") as fh:
            head_bytes = fh.read(4096)
    except OSError:
        return None
    text = head_bytes.decode("utf-8", errors="ignore")
    m_mode = _MODE_RE.search(text)
    if not m_mode or int(m_mode.group(1)) != 3:
        return None
    m_cs = _CS_RE.search(text)
    if not m_cs:
        return None
    keys_f = float(m_cs.group(1))
    keys = int(round(keys_f))
    if not (6 <= keys <= 10) or abs(keys_f - keys) > 0.01:
        return None
    m_sid = _SETID_RE.search(text)
    if not m_sid:
        return None
    set_id = int(m_sid.group(1))
    if set_id <= 0:
        return None

    creator = _match_str(_CREATOR_RE, text)
    version = _match_str(_VERSION_RE, text)
    low_meta = f"{creator} {version}".lower()
    if any(tok in low_meta for tok in _EXCLUDED_TOKENS):
        return None

    title = _match_str(_TITLE_U_RE, text) or _match_str(_TITLE_RE, text) or path.stem
    artist = _match_str(_ARTIST_U_RE, text) or _match_str(_ARTIST_RE, text)
    is_cjk = bool(_CJK_RE.search(title + artist))
    return {
        "path": path,
        "keys": keys,
        "beatmapset_id": set_id,
        "title": title[:80],
        "artist": artist[:80],
        "creator": creator[:48],
        "version": version[:64],
        "is_cjk": is_cjk,
    }


def _parse_full_osu(path: Path, keys: int) -> tuple[float, float, int, list[tuple[int, int, int]]] | None:
    try:
        text = path.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return None

    tp_idx = text.find("[TimingPoints]")
    ho_idx = text.find("[HitObjects]")
    if tp_idx < 0 or ho_idx < 0:
        return None

    tp_end = text.find("\n[", tp_idx + 14)
    tp_block = text[tp_idx + 14 : tp_end if tp_end > tp_idx else len(text)]
    redlines: list[tuple[float, float, int]] = []
    for line in tp_block.splitlines():
        parts = line.strip().split(",")
        if len(parts) < 2:
            continue
        try:
            off = float(parts[0])
            beat_len = float(parts[1])
            meter = int(parts[2]) if len(parts) >= 3 and int(parts[2]) > 0 else 4
            uninh = int(parts[6]) if len(parts) >= 7 else (1 if beat_len > 0 else 0)
        except (TypeError, ValueError):
            continue
        if uninh == 1 and 10.0 <= beat_len <= 4000.0 and math.isfinite(off):
            redlines.append((off, beat_len, max(3, min(7, meter))))
    if not redlines:
        return None

    ho_block = text[ho_idx + 12 :]
    ho_end = ho_block.find("\n[")
    if ho_end >= 0:
        ho_block = ho_block[:ho_end]

    notes: list[tuple[int, int, int]] = []
    for line in ho_block.splitlines():
        parts = line.strip().split(",")
        if len(parts) < 5:
            continue
        try:
            x = float(parts[0])
            start = int(round(float(parts[2])))
            obj_type = int(parts[3])
            if obj_type & 128 and len(parts) >= 6:
                end = int(round(float(parts[5].split(":")[0])))
                if end < start:
                    end = start
            else:
                end = start
        except (TypeError, ValueError):
            continue
        lane = max(0, min(keys - 1, int(x * keys / 512.0)))
        notes.append((start, lane, end))
    if not notes:
        return None
    notes.sort(key=lambda item: (item[0], item[1], item[2]))

    # Choose the redline covering the longest time span of notes.
    last_t = max(n[2] for n in notes)
    redlines.sort(key=lambda r: r[0])
    best_rl = redlines[0]
    best_span = -1.0
    for idx, (off, bl, m) in enumerate(redlines):
        nxt_off = redlines[idx + 1][0] if idx + 1 < len(redlines) else last_t
        span = max(0.0, min(nxt_off, last_t) - max(off, notes[0][0]))
        if span > best_span:
            best_span = span
            best_rl = (off, bl, m)
    off, bl, meter = best_rl
    bpm = 60000.0 / bl
    if not (45.0 <= bpm <= 320.0):
        return None
    return bpm, off, meter, notes


def _render_compact_4bars(
    window_notes: list[tuple[int, int, int]],
    *,
    keys: int,
    bpm: float,
    offset_ms: float,
    meter: int,
    start_bar: int,
    bars: int = 4,
    division: int = 4,
) -> str:
    beat_ms = 60000.0 / max(10.0, bpm)
    step_ms = beat_ms / division
    bar_steps = meter * division
    lines: list[str] = []
    for rel_b in range(bars):
        b = start_bar + rel_b
        b_start = offset_ms + b * meter * beat_ms
        lines.append(f"=== b{rel_b} ===")
        for s in range(bar_steps):
            t = b_start + s * step_ms
            half = step_ms * 0.45
            cols: list[str] = []
            has_event = False
            for lane in range(keys):
                ch = "."
                for ns, nl, ne in window_notes:
                    if nl != lane:
                        continue
                    if ne <= ns:
                        if abs(ns - t) <= half:
                            ch = "o"
                            has_event = True
                            break
                    else:
                        if abs(ns - t) <= half:
                            ch = "H"
                            has_event = True
                            break
                        if abs(ne - t) <= half:
                            ch = "^"
                            has_event = True
                            break
                        if ns + half < t < ne - half:
                            ch = "|"
                            break
                cols.append(ch)
            if has_event or (s % division == 0):
                lbl = f"{rel_b}.{(s // division) + 1}" if s % division == 0 else f" .{s % division}"
                lines.append(f"{lbl:>4}|{' '.join(cols)}|")
    return "\n".join(lines)


def _score_and_tag_window(
    window_notes: list[tuple[int, int, int]],
    *,
    keys: int,
    bpm: float,
    bar_ms: float,
    meter: int,
) -> tuple[float, list[str], float, float] | None:
    if len(window_notes) < 12:
        return None
    dur_s = max(0.5, (4.0 * bar_ms) / 1000.0)
    nps = len(window_notes) / dur_s
    lns = [n for n in window_notes if n[2] > n[0]]
    ln_ratio = len(lns) / float(len(window_notes))

    # Hand balance (exclude exact center lane on odd key counts).
    mid = keys // 2
    odd = (keys % 2 == 1)
    left_c = sum(1 for _, l, _ in window_notes if l < mid)
    right_c = sum(1 for _, l, _ in window_notes if (l > mid if odd else l >= mid))
    sided = left_c + right_c
    if sided < 6:
        return None
    left_ratio = left_c / float(sided)
    if left_ratio < 0.30 or left_ratio > 0.70:
        return None
    hand_balance = 1.0 - abs(left_ratio - 0.5) * 2.0

    # Release-on-press coordination.
    onset_times = [n[0] for n in window_notes]
    rop_hits = 0
    for ns, nl, ne in lns:
        if any(nl != on_l and abs(on_s - ne) <= 28 for on_s, on_l, _ in window_notes):
            rop_hits += 1
    rop_ratio = (rop_hits / float(len(lns))) if lns else 0.0

    # Check empty bars inside the 4-bar phrase & monotonous jack penalty.
    t0 = window_notes[0][0]
    by_lane: dict[int, list[int]] = defaultdict(list)
    for ns, nl, _ in window_notes:
        by_lane[nl].append(ns)
    rapid_jacks = 0
    for times in by_lane.values():
        times.sort()
        run = 1
        for a, b in zip(times, times[1:]):
            if b - a <= 175:
                run += 1
                if run >= 3:
                    rapid_jacks += 1
            else:
                run = 1
    if rapid_jacks >= 4:
        return None

    # Geometric descriptors: reward asymmetric polyphonic interlock, reject palindromic Christmas trees.
    rows: dict[int, list[int]] = defaultdict(list)
    for ns, nl, _ in window_notes:
        rows[round(ns / 20) * 20].append(nl)
    row_times = sorted(rows)
    palindromic_rows = 0
    interlock_rows = 0
    for rt in row_times:
        lanes = set(rows[rt])
        if len(lanes) >= 2 and all((keys - 1 - l) in lanes for l in lanes):
            palindromic_rows += 1
        elif len(lanes) >= 2 and any((keys - 1 - l) not in lanes for l in lanes):
            interlock_rows += 1
    palindromic_ratio = palindromic_rows / float(max(1, len(row_times)))
    if len(row_times) >= 6 and palindromic_ratio >= 0.55:
        return None
    asymmetric_interlock_ratio = interlock_rows / float(max(1, len(row_times)))

    centroids = [sum(rows[rt]) / len(rows[rt]) for rt in row_times]
    shifts = sum(1 for a, b in zip(centroids, centroids[1:]) if 0.35 <= abs(b - a) <= 2.5)
    shift_ratio = shifts / float(max(1, len(centroids) - 1))

    long_holds = sum(1 for ns, _, ne in lns if (ne - ns) >= bar_ms * 0.45)
    outer_long = sum(1 for ns, nl, ne in lns if (nl == 0 or nl == keys - 1) and (ne - ns) >= bar_ms * 0.45)

    # Distinct chords / density + Ticket #35 sculpted 7K geometry tags.
    avg_chord = len(window_notes) / float(max(1, len(row_times)))
    tags: list[str] = []
    if rop_ratio >= 0.35 and len(lns) >= 4:
        tags.append("release_gate")
    if asymmetric_interlock_ratio >= 0.35:
        tags.append("asymmetric_flow")
    if palindromic_ratio >= 0.30:
        tags.append("symmetrical_frame")
    if shift_ratio >= 0.45:
        tags.append("progressive_shift")
    if outer_long >= 2 and len(window_notes) >= 16:
        tags.append("anchor_flow")
    if nps >= (11.0 if keys >= 8 else 9.0) or (len(row_times) >= 24 and avg_chord <= 1.8):
        tags.append("high_density_dump")
    if nps <= 5.5:
        tags.append("sparse_breath")
    if avg_chord <= 1.6 and nps <= 7.0:
        tags.append("sparse_palette")
    if ln_ratio >= 0.72:
        tags.append("full_ln")
    elif ln_ratio >= 0.22:
        tags.append("hybrid_ln")

    # Hybrid 3K+ chords, fan/convergent releases, pillar waves, breath contrast, local mirror landmarks.
    by_rt_full: dict[int, list[tuple[int, int, int]]] = defaultdict(list)
    for wn in window_notes:
        by_rt_full[round(wn[0] / 20) * 20].append(wn)
    c3_hyb = c3_tot = 0
    has_fan = False
    for grp in by_rt_full.values():
        g_lns = [x for x in grp if x[2] > x[0]]
        g_taps = [x for x in grp if x[2] <= x[0]]
        if len(grp) >= 3:
            c3_tot += 1
            if g_lns and g_taps:
                c3_hyb += 1
        if len(g_lns) >= 3:
            ls_g = sorted(g_lns, key=lambda x: x[1])
            es_g = [x[2] for x in ls_g]
            ds_g = [b - a for a, b in zip(es_g, es_g[1:])]
            if all(d >= 20 for d in ds_g) or all(d <= -20 for d in ds_g):
                has_fan = True
    if c3_tot >= 2 and (c3_hyb / float(c3_tot)) >= 0.45:
        tags.append("hybrid_chord")
    if has_fan:
        tags.append("fan_release")

    step_ms_win = (bar_ms / float(max(1, meter))) / 4.0
    srt_rts = sorted(by_rt_full)
    has_conv = False
    has_pillar_wave = False
    for idx_w in range(len(srt_rts) - 2):
        w3 = srt_rts[idx_w : idx_w + 3]
        if all(30 <= (w3[k + 1] - w3[k]) <= step_ms_win * 1.9 for k in range(2)):
            rls3 = [[x for x in by_rt_full[t_w] if x[2] > x[0]] for t_w in w3]
            if all(rls3):
                reps3 = [rl[0] for rl in rls3]
                if max(x[2] for x in reps3) - min(x[2] for x in reps3) <= 25:
                    has_conv = True
                durs3 = [x[2] - x[0] for x in reps3]
                med3 = sorted(durs3)[1]
                if med3 > 0 and sum(1 for d in durs3 if d >= max(step_ms_win * 4.0, med3 * 2.0)) == 1:
                    has_pillar_wave = True
    if has_conv:
        tags.append("convergent_release")
    if has_pillar_wave:
        tags.append("pillar_wave")

    ints_w = sorted((wn[0], max(wn[0] + 15, wn[2])) for wn in window_notes)
    merged_w: list[list[int]] = []
    for s_w, e_w in ints_w:
        if not merged_w or s_w > merged_w[-1][1]:
            merged_w.append([s_w, e_w])
        else:
            merged_w[-1][1] = max(merged_w[-1][1], e_w)
    if any((s2 - e1) >= (bar_ms / float(max(1, meter))) * 0.50 for (_, e1), (s2, _) in zip(merged_w, merged_w[1:])):
        tags.append("breath_contrast")

    if palindromic_ratio < 0.45 and len(row_times) >= 6:
        bar_p: dict[int, list[bool]] = defaultdict(list)
        for rt in row_times:
            ls_p = set(rows[rt])
            bar_p[int((rt - t0) // max(1.0, bar_ms))].append(len(ls_p) >= 2 and all((keys - 1 - l) in ls_p for l in ls_p))
        for b_k in bar_p:
            sub = bar_p[b_k] + bar_p.get(b_k + 1, [])
            if len(sub) >= 4 and (sum(sub) / float(len(sub))) >= 0.50:
                tags.append("local_mirror_landmark")
                break

    sculpt_bonus = 0.0
    for tg in ("hybrid_chord", "fan_release", "convergent_release", "pillar_wave", "breath_contrast", "local_mirror_landmark"):
        if tg in tags:
            sculpt_bonus += 0.05

    geom_bonus = min(1.0, asymmetric_interlock_ratio * 0.95 + shift_ratio * 0.55 + (0.20 if outer_long >= 2 else 0.0))
    score = (
        hand_balance * 0.30
        + rop_ratio * 0.34
        + geom_bonus * 0.32
        + sculpt_bonus
        + (0.12 if 0.25 <= ln_ratio <= 0.85 else 0.0)
        - palindromic_ratio * 0.45
        - rapid_jacks * 0.15
    )
    del t0, onset_times, long_holds, meter
    return round(score, 4), tags, round(nps, 2), round(ln_ratio, 3)


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, ensure_ascii=False, separators=(",", ":"))
        Path(tmp_name).replace(path)
    finally:
        Path(tmp_name).unlink(missing_ok=True)


def build_ranked_atlas(
    songs_dir: str | Path,
    output_path: str | Path,
    *,
    max_maps: int = 800,
    max_excerpts_per_key: int = 180,
    min_notes: int = 400,
) -> dict[str, Any]:
    """Read-only indexer scanning ``songs_dir`` and writing compact 4-bar ASCII exemplars."""
    root = Path(songs_dir)
    if not root.is_dir():
        raise ValueError(f"osu! Songs 目录不存在：{root}")
    out_file = Path(output_path)

    by_key_headers: dict[int, list[dict[str, Any]]] = defaultdict(list)
    maps_scanned = 0
    for osu_path in root.rglob("*.osu"):
        maps_scanned += 1
        meta = _parse_header(osu_path)
        if meta is None:
            continue
        by_key_headers[meta["keys"]].append(meta)

    # Balance across keys 6..10, prioritizing CJK songs & unique beatmapsets.
    selected: list[dict[str, Any]] = []
    per_key_cap = max(20, int(math.ceil(max_maps / max(1, len(by_key_headers))))) if by_key_headers else 0
    for k in sorted(by_key_headers):
        pool = by_key_headers[k]
        pool.sort(key=lambda m: (0 if m["is_cjk"] else 1, m["beatmapset_id"], m["path"].name))
        seen_sets: Counter[int] = Counter()
        picked = 0
        # First pass: at most 2 diffs per beatmapset for diversity.
        for meta in pool:
            if picked >= per_key_cap:
                break
            if seen_sets[meta["beatmapset_id"]] >= 2:
                continue
            seen_sets[meta["beatmapset_id"]] += 1
            selected.append(meta)
            picked += 1

    excerpts_by_key: dict[int, list[dict[str, Any]]] = defaultdict(list)
    maps_indexed = 0
    for meta in selected:
        parsed = _parse_full_osu(meta["path"], meta["keys"])
        if parsed is None:
            continue
        bpm, off, meter, notes = parsed
        if not (min_notes <= len(notes) <= 5500):
            continue
        maps_indexed += 1
        beat_ms = 60000.0 / bpm
        bar_ms = beat_ms * meter
        total_bars = int(max(0.0, (notes[-1][2] - off) / bar_ms)) + 1
        start_scan = max(0, int(total_bars * 0.15))
        end_scan = max(start_scan + 4, int(total_bars * 0.90))

        best_windows: list[tuple[float, dict[str, Any]]] = []
        for b in range(start_scan, max(start_scan + 1, end_scan - 3), 4):
            w0 = off + b * bar_ms
            w1 = w0 + 4.0 * bar_ms
            win = [n for n in notes if w0 - 15.0 <= n[0] < w1 - 15.0]
            scored = _score_and_tag_window(win, keys=meta["keys"], bpm=bpm, bar_ms=bar_ms, meter=meter)
            if scored is None:
                continue
            score, tags, nps, ln_ratio = scored
            if not tags:
                continue
            ascii_txt = _render_compact_4bars(
                win,
                keys=meta["keys"],
                bpm=bpm,
                offset_ms=off,
                meter=meter,
                start_bar=b,
                bars=4,
                division=4,
            )
            best_windows.append((
                score,
                {
                    "beatmapset_id": meta["beatmapset_id"],
                    "title": meta["title"],
                    "creator": meta["creator"],
                    "version": meta["version"],
                    "keys": meta["keys"],
                    "bpm": round(bpm, 1),
                    "nps": nps,
                    "ln_ratio": ln_ratio,
                    "is_cjk": meta["is_cjk"],
                    "score": score,
                    "tags": tags,
                    "ascii": ascii_txt,
                },
            ))
        best_windows.sort(key=lambda item: -item[0])
        for _sc, entry in best_windows[:2]:
            excerpts_by_key[meta["keys"]].append(entry)

    final_excerpts: dict[str, list[dict[str, Any]]] = {}
    by_keys_counts: dict[str, int] = {}
    total_excerpts = 0
    for k in sorted(excerpts_by_key):
        items = excerpts_by_key[k]
        # Prefer CJK + high craftsmanship while keeping diverse beatmapsets (<= 2 per set).
        items.sort(key=lambda x: (-x["score"] - (0.08 if x["is_cjk"] else 0.0), x["beatmapset_id"]))
        kept: list[dict[str, Any]] = []
        per_set: Counter[int] = Counter()
        for it in items:
            if len(kept) >= max_excerpts_per_key:
                break
            if per_set[it["beatmapset_id"]] >= 2:
                continue
            per_set[it["beatmapset_id"]] += 1
            kept.append(it)
        final_excerpts[str(k)] = kept
        by_keys_counts[str(k)] = len(kept)
        total_excerpts += len(kept)

    updated_at = time.time()
    payload = {
        "schema_version": ATLAS_SCHEMA_VERSION,
        "songs_dir": str(root),
        "maps_scanned": maps_scanned,
        "maps_indexed": maps_indexed,
        "excerpt_count": total_excerpts,
        "by_keys": by_keys_counts,
        "updated_at": updated_at,
        "excerpts": final_excerpts,
    }
    _atomic_write_json(out_file, payload)
    with _CACHE_LOCK:
        _ATLAS_CACHE.pop(str(out_file.resolve()), None)
    return {
        "exists": True,
        "schema_version": ATLAS_SCHEMA_VERSION,
        "songs_dir": str(root),
        "maps_scanned": maps_scanned,
        "maps_indexed": maps_indexed,
        "excerpt_count": total_excerpts,
        "by_keys": by_keys_counts,
        "updated_at": updated_at,
    }


def atlas_status(data_root: str | Path, songs_dir: str | None = None) -> dict[str, Any]:
    path = Path(data_root).resolve() / ATLAS_FILENAME
    detected = songs_dir.strip() if isinstance(songs_dir, str) and songs_dir.strip() else ""
    auto_dir = str(default_osu_songs_dir() or "")
    base = {
        "exists": False,
        "songs_dir": detected or auto_dir,
        "detected_songs_dir": auto_dir,
        "maps_scanned": 0,
        "maps_indexed": 0,
        "excerpt_count": 0,
        "by_keys": {},
        "updated_at": None,
    }
    if not path.is_file():
        return base
    try:
        data = _load_atlas_cached(path)
    except (OSError, ValueError, json.JSONDecodeError):
        return base
    return {
        "exists": True,
        "schema_version": data.get("schema_version", ATLAS_SCHEMA_VERSION),
        "songs_dir": str(data.get("songs_dir") or detected or auto_dir),
        "detected_songs_dir": auto_dir,
        "maps_scanned": int(data.get("maps_scanned") or 0),
        "maps_indexed": int(data.get("maps_indexed") or 0),
        "excerpt_count": int(data.get("excerpt_count") or 0),
        "by_keys": dict(data.get("by_keys") or {}),
        "updated_at": data.get("updated_at"),
    }


def _load_atlas_cached(path: Path) -> dict[str, Any]:
    resolved = str(path.resolve())
    st = path.stat()
    with _CACHE_LOCK:
        cached = _ATLAS_CACHE.get(resolved)
        if cached is not None and cached[0] == st.st_mtime and cached[1] == st.st_size:
            return cached[2]
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("schema_version") != ATLAS_SCHEMA_VERSION:
        raise ValueError("ranked_atlas.json schema mismatch")
    with _CACHE_LOCK:
        _ATLAS_CACHE[resolved] = (st.st_mtime, st.st_size, data)
    return data


def retrieve_ranked_exemplars(
    data_root: str | Path | None,
    *,
    keys: int,
    bpm: float,
    nps: float = 6.0,
    ln_ratio: float = 0.5,
    role: str = "chorus",
    style_hint: str = "",
    top_k: int = 2,
) -> list[dict[str, Any]]:
    """Retrieve diverse, matching 4-bar Ranked human ASCII exemplars for Few-Shot RAG."""
    if data_root is None or top_k <= 0:
        return []
    path = Path(data_root).resolve() / ATLAS_FILENAME
    if not path.is_file():
        return []
    try:
        data = _load_atlas_cached(path)
    except (OSError, ValueError, json.JSONDecodeError):
        return []
    pool = (data.get("excerpts") or {}).get(str(int(keys))) or []
    if not pool:
        return []

    role_l = str(role or "").lower()
    hint_l = str(style_hint or "").lower()
    preferred_tags: set[str] = set()
    if "chorus" in role_l and "pre" not in role_l:
        preferred_tags.update({"release_gate", "asymmetric_flow", "anchor_flow", "hybrid_chord", "fan_release", "local_mirror_landmark"})
    elif "pre" in role_l:
        preferred_tags.update({"progressive_shift", "hybrid_ln", "asymmetric_flow", "convergent_release", "breath_contrast"})
    elif role_l in ("verse", "intro", "outro"):
        preferred_tags.update({"sparse_breath", "sparse_palette", "hybrid_ln", "breath_contrast"})
    if any(k in hint_l for k in ("赛图", "tourney", "放手", "release")):
        preferred_tags.update({"release_gate", "full_ln", "convergent_release"})
    if any(k in hint_l for k in ("dump", "塞", "爆发", "高能", "雕塑", "sculpt")):
        preferred_tags.update({"high_density_dump", "hybrid_chord", "pillar_wave"})

    safe_bpm = max(20.0, float(bpm))
    ranked: list[tuple[float, dict[str, Any]]] = []
    for ex in pool:
        ex_bpm = max(20.0, float(ex.get("bpm") or 120.0))
        bpm_dist = abs(math.log2(safe_bpm / ex_bpm))
        # Allow half/double-time equivalence for Chinese ballads (e.g. 60 vs 120 BPM).
        bpm_dist = min(bpm_dist, abs(math.log2(safe_bpm / (ex_bpm * 2.0))), abs(math.log2(safe_bpm / (ex_bpm * 0.5))))
        nps_dist = abs(float(nps) - float(ex.get("nps") or 6.0)) / 4.0
        ln_dist = abs(float(ln_ratio) - float(ex.get("ln_ratio") or 0.5)) * 2.0
        tag_overlap = len(preferred_tags & set(ex.get("tags") or ()))
        cjk_bonus = 0.25 if ex.get("is_cjk") else 0.0
        cost = bpm_dist * 1.4 + nps_dist + ln_dist - tag_overlap * 0.35 - cjk_bonus - float(ex.get("score") or 0.0) * 0.25
        ranked.append((cost, ex))

    ranked.sort(key=lambda item: item[0])
    chosen: list[dict[str, Any]] = []
    used_sets: set[int] = set()
    for _cost, ex in ranked:
        sid = int(ex.get("beatmapset_id") or 0)
        if sid and sid in used_sets:
            continue
        used_sets.add(sid)
        chosen.append({
            "title": ex.get("title", ""),
            "creator": ex.get("creator", ""),
            "version": ex.get("version", ""),
            "bpm": ex.get("bpm", 120.0),
            "nps": ex.get("nps", 0.0),
            "ln_ratio": ex.get("ln_ratio", 0.0),
            "tags": list(ex.get("tags") or []),
            "ascii": ex.get("ascii", ""),
        })
        if len(chosen) >= top_k:
            break
    return chosen
