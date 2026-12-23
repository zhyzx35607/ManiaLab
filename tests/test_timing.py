from dataclasses import replace
import numpy as np
import pytest

from manialab.audio_analysis import rhythmic_evidence, fuse_attacks
from manialab.audio_config import SR
from manialab.domain import Note
from manialab.timing import (
    BeatClock,
    chart_clock_notes,
    estimate_timing,
    analysis_timing_diagnostics,
    align_candidates,
    normalize_bpm,
    refit_offset,
    grid_report,
    cover_missing_timing_windows,
    _score,
)


def test_original_red_lines_change_period_and_ignore_inherited_velocity():
    clock = BeatClock(['1000,500,4,2,0,70,1,0', '2000,-50,4,2,0,70,0,0',
                       '3000,250,4,2,0,70,1,0', 'bad', '4000,nan,4,2,0,70,1,0'])
    assert [clock(t) for t in (0, 1000, 2999, 3000, 5000)] == [500, 500, 500, 250, 250]
    assert BeatClock([], 400)(1000) == 400


def test_grid_report_uses_local_redlines_and_ignores_kiai_inherited_points():
    timing_points = [
        "0,500,4,2,0,70,1,0",
        "2000,-100,4,2,0,100,0,1",
        "2000,600,3,2,0,70,1,0",
    ]
    notes = [Note(500, 1000, 0), Note(2150, 2300, 1)]

    report = grid_report(
        notes,
        {"bpm": 120, "offset": 0, "division": 4},
        timing_points=timing_points,
    )

    assert report["timing_source"] == "native_redlines"
    assert report["redline_count"] == 2
    assert report["division"] == 4
    assert report["endpoints"] == 4
    assert report["off_grid"] == 0
    assert grid_report(
        [Note(2220, 2220, 2)],
        {"bpm": 120, "offset": 0, "division": 4},
        timing_points=timing_points,
    )["off_grid"] == 1


def test_mapping_clock_is_explicit_and_keeps_raw_audio_evidence():
    notes = [Note(115, 865, id='tone'), Note(5, 5, id='intro')]
    before = [n.data() for n in notes]
    converted = chart_clock_notes(notes, 22.5)
    assert [(n.start,n.end) for n in converted] == [(93,843),(0,0)]
    assert [n.data() for n in notes] == before
    zero_shift = chart_clock_notes(notes, 0)
    assert [(n.start, n.end) for n in zero_shift] == [(n.start, n.end) for n in notes]
    assert [n.audio_start for n in zero_shift] == [115, 5]
    with pytest.raises(ValueError):
        chart_clock_notes(notes,float('nan'))


def click_track(bpm, seconds=100, offset=.347):
    y = np.zeros(SR * seconds, dtype=np.float32)
    times = np.arange(offset, seconds - .1, 60 / bpm)
    t = np.arange(500) / SR
    click = (np.sin(2 * np.pi * 1000 * t) * np.exp(-t * 120)).astype(np.float32)
    for at in times:
        i = round(at * SR)
        y[i:i + len(click)] += click
    return y, times * 1000


@pytest.mark.parametrize('bpm', [90, 120, 137, 174.5, 273.25])
def test_precision_and_last_beat_drift(bpm):
    y, expected = click_track(bpm)
    notes, result = rhythmic_evidence(y, beats_ms=expected + 27)
    assert abs(result['bpm'] - bpm) < .01
    beat = 60000 / result['bpm']
    errors = (expected - result['offset'] + beat / 2) % beat - beat / 2
    assert np.max(np.abs(errors)) < 5
    assert result['stable']
    assert len(notes) >= len(expected) - 1


def test_subdivisions_and_silence_intro():
    beat = 60000 / 133.7
    notes = [Note(round(7347 + i * beat / 2), round(7347 + i * beat / 2),
                  strength=1 if i % 2 == 0 else .3) for i in range(400)]
    result = estimate_timing(notes, 100)
    # A deliberately nonstandard tempo can still be entered exactly by hand.
    match = refit_offset(notes, 133.7)
    assert match['bpm'] == 133.7
    assert match['coverage'] > .99
    assert all(c['bpm'] == normalize_bpm(c['bpm']) for c in result['candidates'])


def test_variable_tempo_does_not_claim_safe_grid():
    times = list(np.arange(347, 60000, 500)) + list(np.arange(60347, 120000, 60000 / 137))
    notes = [Note(round(t), round(t), strength=1) for t in times]
    result = estimate_timing(notes, 120)
    assert not result['stable']
    assert any(s['suspect'] for s in result['sections'])
    with pytest.raises(ValueError, match='Timing'):
        align_candidates(notes, result)


def test_sparse_nonempty_window_blocks_automatic_timing():
    notes = [Note(t, t) for t in range(100, 12000, 500)]
    notes.extend(Note(t, t) for t in (12100, 14500, 16900, 19300))
    notes.extend(Note(t, t) for t in range(24100, 36000, 500))

    result = estimate_timing(notes, 36)

    assert result['bpm'] == 120
    assert not result['stable']
    assert result['sparse_windows'] == [dict(start_ms=12000, end_ms=24000, attacks=4)]
    diagnostics = analysis_timing_diagnostics(
        dict(duration=36, timing_attacks=[note.data() for note in notes]), result)
    assert diagnostics['status'] == 'partial'
    assert diagnostics['insufficient_windows'] == result['sparse_windows']
    with pytest.raises(ValueError, match='Timing'):
        align_candidates(notes, result)
    align_candidates(notes, result, confirmed=True)


def test_silent_window_does_not_block_automatic_timing():
    notes = [Note(t, t) for t in range(100, 12000, 500)]
    notes.extend(Note(t, t) for t in range(24100, 36000, 500))

    result = estimate_timing(notes, 36, [127 + i * 500 for i in range(72)])

    assert result['bpm'] == 120
    assert result['stable']
    assert result['sparse_windows'] == []


def test_triplet_grid_does_not_claim_support_from_unrepresentable_half_beats():
    times = np.arange(100, 40100, 250, dtype=float)
    weights = np.ones(len(times))
    straight = _score(times, weights, 120, 100, 4)
    triplet = _score(times, weights, 120, 100, 3)
    sixths = _score(times, weights, 120, 100, 6)
    assert straight['coverage'] == sixths['coverage'] == 1
    assert triplet['coverage'] == .5
    assert triplet['score'] < straight['score'] - .2
    assert sixths['score'] == straight['score']


def test_real_triplets_keep_more_support_than_a_straight_grid():
    times = 100 + np.arange(240) * (500 / 3)
    weights = np.ones(len(times))
    triplet = _score(times, weights, 120, 100, 3)
    straight = _score(times, weights, 120, 100, 4)
    assert triplet['coverage'] == 1
    assert triplet['score'] > straight['score'] + .2


def test_all_endpoints_snap_including_far_attacks_and_releases():
    notes = [Note(1014, 2020, source='pitch'), Note(1170, 1170), Note(1508, 1508), Note(1493, 1498)]
    tempo = dict(bpm=120, offset=0, division=4, stable=True)
    aligned, report = align_candidates(notes, tempo)
    assert aligned[0].start == 1000 and aligned[0].end == 2000
    assert aligned[1].start == 1125
    assert aligned[2].start == aligned[2].end == 1500
    assert aligned[3].start == aligned[3].end == 1500
    assert report['large_attack_shifts'] == 1
    assert report['collapsed_holds'] == 1
    assert grid_report(aligned, tempo)['off_grid'] == 0


@pytest.mark.parametrize('raw,expected', [(210.00073,210),(104.9996,105),(174.501,174.5),
    (166.66687,166.667),(133.3328,133.333),(273.251,273.25),(99.749,99.75),
    (133.7,134),(120.1,120),(119.998,120)])
def test_bpm_music_rounding(raw,expected):
    assert normalize_bpm(raw) == expected


def test_offset_refit_after_bpm_rounding():
    notes = [Note(round(91+i*60000/210),round(91+i*60000/210)) for i in range(1500)]
    result = refit_offset(notes,normalize_bpm(210.00073))
    assert result['bpm'] == 210
    assert result['offset'] == 91
    assert result['coverage'] == 1


def test_real_fractional_tempo_is_not_hidden_by_rounding():
    rng = np.random.default_rng(19)
    expected = np.arange(347, 180000, 60000 / 219.2)
    attacks = [Note(round(t + noise), round(t + noise), strength=1)
               for t, noise in zip(expected, rng.normal(0, 1.5, len(expected)))]
    result = estimate_timing(attacks, 180)
    assert result['bpm'] == 219
    assert not result['stable']
    assert '漂移' in result['reliability']
    precise = next(c for c in result['precise_candidates'] if c['bpm'] == 219.2)
    assert precise['rounding_drift_ms'] > 100
    assert precise['coverage'] > .98
    period = 60000 / precise['bpm']
    errors = (expected - precise['offset'] + period / 2) % period - period / 2
    assert max(abs(errors)) < 3


def test_numerical_noise_does_not_request_fractional_bpm():
    times = 91 + np.arange(800) * 60000 / 210.00073
    notes = [Note(round(t), round(t)) for t in times]
    result = estimate_timing(notes, 230, times + 27)
    assert result['bpm'] == 210
    assert result['stable']
    assert not result['precise_candidates']


def test_meter_model_guides_beat_unit_without_setting_the_offset():
    attacks = [Note(round(91 + i * 400), round(91 + i * 400), strength=1)
               for i in range(400)]
    # Model estimates deliberately have a 27ms latency. Only spacing is used.
    model_beats = [118 + i * 800 for i in range(200)]
    result = estimate_timing(attacks, 161, model_beats)
    assert result['bpm'] == 75
    assert result['meter_model_used']
    period = 60000 / result['bpm']
    assert abs((result['offset'] - 91 + period / 4) % (period / 2) - period / 4) < 2
    assert any(c['bpm'] == 150 for c in result['candidates'])


def test_sparse_or_irregular_model_beats_cannot_overrule_audio():
    attacks = [Note(round(91 + i * 500), round(91 + i * 500), strength=1)
               for i in range(200)]
    result = estimate_timing(attacks, 101, [100, 900, 4000])
    assert result['bpm'] == 120 and not result['meter_model_used']


def test_ambiguous_meter_support_does_not_resolve_half_double_tempo():
    attacks = [Note(round(91 + i * 500), round(91 + i * 500), strength=1)
               for i in range(80)]
    gaps = np.array([500] * 114 + [1000] * 86)
    model_beats = 118 + np.r_[0, np.cumsum(gaps)]

    result = estimate_timing(attacks, 40, model_beats)

    assert result['bpm'] == 120
    assert result['meter_model_used']
    assert result['tempo_ambiguity']['competitor_bpm'] == 60
    assert result['tempo_ambiguity']['beat_support_margin'] < .2
    assert not result['stable']


def test_unrelated_meter_candidate_cannot_resolve_half_double_tempo():
    attacks = [Note(round(91 + i * 500), round(91 + i * 500), strength=1)
               for i in range(80)]
    gaps = np.array([500] * 80 + [round(60000 / 180)] * 120)
    model_beats = 118 + np.r_[0, np.cumsum(gaps)]

    result = estimate_timing(attacks, 40, model_beats)

    assert result['bpm'] == 120
    assert result['meter_model_used']
    assert result['tempo_ambiguity']['best_beat_support'] < .55
    assert result['tempo_ambiguity']['competitor_bpm'] == 60
    assert not result['stable']


def test_tempo_ambiguity_exposes_all_qualified_octave_candidates():
    attacks = [Note(round(91 + i * 500), round(91 + i * 500), strength=1)
               for i in range(80)]

    result = estimate_timing(attacks, 40)

    assert result['tempo_ambiguity']['competitor_bpms'] == [60, 240]
    assert set(result['tempo_ambiguity']['competitor_bpms']) <= {
        candidate['bpm'] for candidate in result['candidates']
    }


def test_precision_competitors_keep_their_own_fit_and_remain_selectable():
    bpm = 120.37
    times = 91 + np.arange(int(90 * bpm / 60)) * 60000 / bpm
    attacks = [Note(round(t), round(t)) for t in times]

    result = estimate_timing(attacks, 95)

    assert result['bpm'] == 120
    assert result['tempo_ambiguity'] is not None
    assert any(abs(value - 60.18) < .01
               for value in result['tempo_ambiguity']['competitor_bpms'])
    assert any(abs(candidate['bpm'] - 60.18) < .01
               and candidate['coverage'] >= .8 and candidate['median_error_ms'] <= 18
               for candidate in result['precise_candidates'])
    assert not result['stable']


def test_nearby_precision_candidates_and_octave_competitors_remain_distinct(monkeypatch):
    bpm_a, bpm_b = 120.45, 120.57
    times_a = 91 + np.arange(int(180 * 120.46 / 60)) * 60000 / 120.46
    times_b = 91 + np.arange(int(180 * 120.54 / 60)) * 60000 / 120.54
    attacks = [Note(round(t), round(t)) for t in np.sort(np.r_[times_a, times_b])]

    def precision_candidate(_attacks, _raw, rounded, _duration):
        precise = {60: (60.2, .82), 60.5: (60.32, .82),
                   120: (bpm_a, .9), 121: (bpm_b, .9)}
        match = precise.get(rounded['bpm'])
        if match is None:
            return None
        bpm, score = match
        return {**rounded, 'bpm': bpm, 'score': score, 'coverage': 1.,
                'median_error_ms': 0., 'rounding_drift_ms': 100}

    monkeypatch.setattr('manialab.timing._precision_candidate', precision_candidate)
    result = estimate_timing(attacks, 180)

    precise_bpms = {candidate['bpm'] for candidate in result['precise_candidates']}
    assert {bpm_a, bpm_b} <= precise_bpms
    assert {60.2, 60.32} <= set(result['tempo_ambiguity']['competitor_bpms'])


@pytest.mark.parametrize('interval_ms,strengths_pattern,expected_bpm,competitor_bpm,jitter', [
    (500, (1., 1.), 120, 60, 0),
    (500, (1., .12), 120, 60, 3),
    (250, (1., .12), 240, 120, 2),
])
def test_half_double_tempo_candidates_without_beat_evidence_require_confirmation(
        interval_ms,strengths_pattern,expected_bpm,competitor_bpm,jitter):
    times = 91 + np.arange(int(40000 / interval_ms), dtype=float) * interval_ms
    times += np.resize(np.array([0, jitter, -jitter, jitter / 2]), len(times))
    strengths = np.resize(np.asarray(strengths_pattern), len(times))
    attacks = [Note(round(t), round(t), strength=float(w)) for t,w in zip(times,strengths)]

    result = estimate_timing(attacks, 40)

    assert result['bpm'] == expected_bpm
    assert competitor_bpm in [candidate['bpm'] for candidate in result['candidates']]
    assert result['tempo_ambiguity']['competitor_bpm'] == competitor_bpm
    assert not result['tempo_ambiguity']['meter_model_used']
    assert not result['stable']
    assert '拍点证据不足' in result['reliability']
    with pytest.raises(ValueError, match='Timing'):
        align_candidates(attacks, result)
    align_candidates(attacks, result, confirmed=True)


@pytest.mark.parametrize('interval_ms,beat_interval,expected_bpm', [
    (500, 1000, 60),
    (250, 500, 120),
])
def test_meter_evidence_resolves_half_double_tempo_candidates(interval_ms,beat_interval,expected_bpm):
    times = 91 + np.arange(int(40000 / interval_ms)) * interval_ms
    strengths = np.where(np.arange(len(times)) % 2 == 0, 1., .12)
    attacks = [Note(round(t), round(t), strength=float(w)) for t,w in zip(times,strengths)]
    model_beats = 118 + np.arange(int(40000 / beat_interval)) * beat_interval

    result = estimate_timing(attacks, 40, model_beats)

    assert result['bpm'] == expected_bpm
    assert result['meter_model_used']
    assert result['tempo_ambiguity'] is None
    assert result['stable']


def test_double_time_pop_without_beat_model_folds_to_half_time():
    rng = np.random.default_rng(7)
    bpm = 144.0
    beat_ms = 60000.0 / bpm
    attacks = []
    # Real-song-like pop mix: strong beats, frequent 8th-note subdivisions, jitter and off-grid noise.
    for b in range(0, 120):
        t0 = 120.0 + b * beat_ms + float(rng.normal(0, 6.0))
        attacks.append(Note(round(t0), round(t0), strength=1.0 if b % 2 == 0 else 0.72))
        if b % 2 == 0 or rng.random() < 0.75:
            t1 = 120.0 + (b + 0.5) * beat_ms + float(rng.normal(0, 9.0))
            attacks.append(Note(round(t1), round(t1), strength=0.45))
        if b % 3 == 0:
            t_off = 120.0 + (b + 0.31) * beat_ms
            attacks.append(Note(round(t_off), round(t_off), strength=0.55))
    attacks.sort(key=lambda n: n.start)

    result = estimate_timing(attacks, 55.0)

    assert not result['meter_model_used']
    assert 140 <= result['bpm'] <= 148, result['bpm']
    assert result['candidates'][0]['bpm'] == result['bpm']


@pytest.mark.parametrize('bpm,offset,division', [(210,91,4),(105,91,4),(166.667,-91,3),(174.5,91,4),
    (105,91,8),(174.5,-91,16),(137,91,6),(166.667,25,12)])
def test_serialized_chart_endpoints_on_exported_red_line(tmp_path,bpm,offset,division):
    from pathlib import Path
    from manialab.domain import export_osu,parse_osu
    tempo=dict(bpm=bpm,offset=offset,division=division,stable=True)
    tick=60000/bpm/division
    candidates=[Note(round(1000+i*503),round(1271+i*503),lane=i%10) for i in range(300)]
    notes,report=align_candidates(candidates,tempo)
    path=Path(__file__).parents[1]/'vendor/mapperatorinator/template.osu'
    text=export_osu(notes,10,path,bpm=bpm,offset=offset,grid_division=division)
    assert f'BeatDivisor: {division}' in text
    parsed=parse_osu(text)
    red=next(p.split(',') for p in parsed['timing'] if p.strip())
    export_offset,export_tick=float(red[0]),float(red[1])/division
    for n in parsed['notes']:
        for t in [n.start,n.end]:
            nearest=export_offset+round((t-export_offset)/export_tick)*export_tick
            assert abs(t-nearest) <= .501
    # A corrupted tail must fail the *export*, even if no lane overlaps exist.
    corrupt=[replace(notes[0],end=notes[0].end+8)]+notes[1:]
    with pytest.raises(ValueError,match='落线检查失败'):
        export_osu(corrupt,10,path,bpm=bpm,offset=offset,grid_division=division)


def test_nonnegative_first_grid_and_disabled_bypass():
    notes=[Note(0,0),Note(1,40),Note(96,99)]
    tempo=dict(bpm=105,offset=91,division=4,stable=True)
    aligned,_=align_candidates(notes,tempo)
    assert all(n.start==91 and n.end==91 for n in aligned)
    assert grid_report(aligned,tempo)['off_grid']==0
    with pytest.raises(ValueError,match='完整拍线量化'):
        align_candidates(notes,tempo,enabled=False)


def test_attack_fusion_keeps_independent_transients():
    pitch = [Note(1018, 3000, pitch=60, source='pitch'), Note(1022, 4000, pitch=67, source='pitch')]
    transients = [Note(1000, 1000, source='transient'), Note(2000, 2000, source='transient')]
    merged, unmatched, fused = fuse_attacks(pitch, transients)
    assert [n.start for n in merged] == [1000, 1000]
    assert [n.end for n in merged] == [3000, 4000]
    assert unmatched == transients[1:] and fused == 1


def test_missing_drum_intro_uses_mixture_on_the_same_grid():
    primary=[Note(t,t,id=f'd{t}') for t in range(36000,72000,500)]
    intro=[Note(t,t,id=f'm{t}') for t in range(0,36000,631)]
    tempo=dict(bpm=120,offset=0,division=4,stable=True,coverage=1,confidence=1)
    revised,attacks=cover_missing_timing_windows(tempo,primary,intro+primary)
    assert not revised['stable'] and tempo['stable']
    assert revised['bpm']==120 and revised['offset']==0
    assert revised['sections'][0]['evidence_source']=='mix'
    assert revised['sections'][3]['evidence_source']=='drums'
    assert any(s['suspect'] for s in revised['sections'][:3])
    assert attacks==intro+primary


def test_silent_intro_and_compatible_breakdown_do_not_revoke_acceptance():
    primary=[Note(t,t) for t in range(36000,72000,500)]
    tempo=dict(bpm=120,offset=0,division=4,stable=True,coverage=1)
    revised,attacks=cover_missing_timing_windows(tempo,primary,primary)
    assert revised['stable'] and revised['uncovered_source_windows']==0
    mixture=[Note(t,t) for t in range(24000,72000,500)]
    revised,attacks=cover_missing_timing_windows(tempo,primary,mixture)
    assert revised['stable'] and revised['uncovered_source_windows']==1
    assert attacks==mixture
    blocked,_=cover_missing_timing_windows(tempo|{'stable':False},primary,mixture)
    assert not blocked['stable']
