"""Beat-aligned research measurements on unstandardized 500 Hz ECGs in mV."""

import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.signal import butter, find_peaks, sosfiltfilt

from src.dataset import LEAD_NAMES

FS = 500
RELIABILITY_THRESHOLD = 0.70
_FILTERS = {name: butter(3, band, btype='bandpass', fs=FS, output='sos')
            for name, band in {'qrs': (7, 25), 'measure': (0.5, 45), 'noise': (55, 100)}.items()}


def _samples(seconds):
    return round(seconds * FS)


def _rms(values):
    return np.sqrt(np.mean(np.square(values), axis=-1))


def _scalar(value):
    return round(float(value), 6)


def physical_window(window_sec=None):
    """Return a half-open interval. At record edges shift the expansion inwards."""
    if window_sec is None:
        return (0.0, 10.0)
    start, end = map(float, window_sec)
    if not 0 <= start < end <= 10:
        raise ValueError("Expected 0 <= t_start < t_end <= 10 seconds")
    if end - start < 2.5:
        start = min(max((start + end) / 2 - 1.25, 0.0), 7.5)
        end = start + 2.5
    return start, end


def _fiducials(wave):
    qrs = sosfiltfilt(_FILTERS['qrs'], wave)
    # Normalization is used solely for multilead detection, never for voltage measurement.
    scale = np.maximum(np.quantile(np.abs(qrs), 0.95, axis=1), 0.04)
    energy = np.mean(np.minimum(np.square(qrs / scale[:, None]), 36), axis=0)
    envelope = np.sqrt(uniform_filter1d(energy, _samples(.08)).clip(0))
    floor, signal = np.quantile(envelope, [.40, .95])
    peaks, _ = find_peaks(envelope, distance=_samples(.25),
                          prominence=max(.16, .26 * (signal - floor)),
                          height=max(.23, floor + .30 * (signal - floor)))
    return peaks, signal, floor


def _beat(wave, smooth, derivative, peak, previous, following, floor):
    left = max(0, peak - _samples(.145), (previous + peak) // 2)
    right = min(wave.shape[1], peak + _samples(.15), (peak + following) // 2)
    activity = derivative[left:right]
    threshold = max(floor * 2, .09 * activity.max())
    # Bridge short quiet portions between QRS deflections, and stop at sustained quiet.
    active = np.flatnonzero(activity >= threshold) + left
    if not len(active):
        return None
    groups = np.split(active, np.flatnonzero(np.diff(active) > _samples(.032)) + 1)
    qrs = min(groups, key=lambda group: np.min(np.abs(group - peak)))
    onset, offset = int(qrs[0]), int(qrs[-1])
    pr_start, pr_end = onset - _samples(.045), onset - _samples(.015)
    st = offset + _samples(.040)
    t_start = offset + _samples(.065)
    t_end = min(peak + _samples(.49), following - _samples(.20), wave.shape[1])
    template_start, template_end = peak - _samples(.13), peak + _samples(.15)
    if (pr_start < 0 or template_start < 0 or template_end > wave.shape[1]
            or t_end - t_start < _samples(.04) or offset - onset < _samples(.028)):
        return None
    baseline = np.median(wave[:, pr_start:pr_end], axis=1)
    st_amp = np.median(smooth[:, st - 2:st + 3], axis=1) - baseline
    t_region = smooth[:, t_start:t_end] - baseline[:, None]
    t_high, t_low = t_region.max(axis=1), t_region.min(axis=1)
    qrs_mv = smooth[:, onset:offset + 1] - baseline[:, None]
    v1 = qrs_mv[LEAD_NAMES.index('V1')]
    r_peaks, _ = find_peaks(v1, height=max(.02, .1 * abs(v1.min())))
    # For a QS complex use the negative deflection directly.
    after_r = v1[r_peaks[0]:] if len(r_peaks) else v1
    sokolow = max(0, -after_r.min()) + max(0, qrs_mv[10:12].max())
    return {
        "bounds_samples": [int(pr_start), int(t_end)],
        "qrs_duration_ms": (offset - onset) * 1000 // FS,
        "sokolow_lyon_mv": _scalar(sokolow),
        "st_j40_mv": [_scalar(x) for x in st_amp],
        "t_high_mv": [_scalar(x) for x in t_high],
        "t_low_mv": [_scalar(x) for x in t_low],
    }, smooth[:, template_start:template_end]


def measure_waveform(wave, window_sec=None, *, retain_beats=False):
    """Measure one physical ECG. Cache aligned beat summaries for future windows."""
    wave = np.asarray(wave, dtype=np.float64)
    if wave.shape != (12, 10 * FS) or not np.isfinite(wave).all():
        raise ValueError("Expected a finite (12, 5000) waveform in mV")
    peaks, signal, floor = _fiducials(wave)
    interval = np.diff(peaks) / FS
    hr = 60 / np.median(interval) if len(interval) else None
    rr_cv = np.std(interval) / np.mean(interval) if len(interval) >= 2 else None
    # Keep DC for J+40 and T measurements. Each beat uses its own PR reference.
    smooth = uniform_filter1d(wave, 7, axis=1)
    derivative = np.mean(np.abs(np.diff(smooth, prepend=smooth[:, :1], axis=1)), axis=0)
    derivative = uniform_filter1d(derivative, _samples(.018))
    derivative_floor = np.quantile(derivative, .3)
    beats, templates = [], []
    for previous, peak, following in zip(np.r_[-500, peaks[:-1]], peaks, np.r_[peaks[1:], 5250]):
        result = _beat(wave, smooth, derivative, int(peak), int(previous), int(following), derivative_floor)
        if result is not None:
            beat, template = result
            beats.append(beat)
            templates.append(template)
    if templates:
        shapes = np.asarray(templates)
        shapes -= shapes.mean(axis=-1, keepdims=True)
        template = np.median(shapes, axis=0)
        denom = _rms(shapes) * _rms(template)
        correlations = np.mean(shapes * template, axis=-1) / np.maximum(denom, 1e-8)
        # SNR weights prevent nearly flat leads from dominating template matching.
        weights = _rms(template)
        for beat, corr in zip(beats, correlations, strict=True):
            beat["template_r"] = _scalar(np.dot(corr, weights) / max(weights.sum(), 1e-8))
    physiological = sosfiltfilt(_FILTERS['measure'], wave)
    # Remove fixed DC before estimating slow baseline energy.
    drift = wave - physiological
    drift -= np.median(drift, axis=1, keepdims=True)
    noise = sosfiltfilt(_FILTERS['noise'], wave)
    amplitude = _rms(physiological)
    slow_ratio = np.median(_rms(drift) / np.maximum(amplitude, .02))
    hf_ratio = np.median(_rms(noise) / np.maximum(amplitude, .02))
    components = {
        "r_detection": _scalar(min(len(beats) / max(1, len(peaks) - 1), 1)
                              * np.clip((signal - floor) / max(signal, .01), 0, 1)),
        "baseline_snr": _scalar(1 / (1 + slow_ratio ** 2)),
        "hf_snr": _scalar(1 / (1 + (4 * hf_ratio) ** 2)),
    }
    ingredients = {
        "heart_rate_bpm": _scalar(hr) if hr is not None else None,
        "rr_cv": _scalar(rr_cv) if rr_cv is not None else None,
        "quality_components": components,
        "rate_reliable": len(interval) >= 2 and components["r_detection"] >= .35,
        "r_peaks_detected": len(peaks),
        "beats": beats,
    }
    result = measure_window(ingredients, window_sec)
    if retain_beats:
        result["beats"] = beats
    return result


def measure_window(record, window_sec=None):
    """Pool complete, aligned beats inside the window and keep whole-record HR/RR."""
    start, end = physical_window(window_sec)
    beats = [beat for beat in record["beats"]
             if beat["bounds_samples"][0] >= start * FS and beat["bounds_samples"][1] <= end * FS]
    median = {key: np.median([beat[key] for beat in beats], axis=0) for key in
              ("qrs_duration_ms", "sokolow_lyon_mv", "st_j40_mv", "t_high_mv", "t_low_mv")} if beats else {}
    leads = {}
    for idx, lead in enumerate(LEAD_NAMES):
        st, t, st_polarity, t_polarity = None, None, "unmeasurable", "unmeasurable"
        if median:
            st = _scalar(median["st_j40_mv"][idx])
            positive, negative = median["t_high_mv"][idx], median["t_low_mv"][idx]
            t = _scalar(positive if positive >= -negative else negative)
            st_polarity = "elevated" if st >= .10 else "depressed" if st <= -.05 else "isoelectric"
            t_polarity = "inverted" if t <= -.10 else "upright" if t >= .10 else "flat_or_biphasic"
        leads[lead] = dict(st_j40_mv=st, st_polarity=st_polarity, t_wave_mv=t, t_polarity=t_polarity)
    correlation = np.clip(np.mean([beat["template_r"] for beat in beats]), 0, 1) if len(beats) >= 2 else 0
    components = {key: record["quality_components"][key] for key in ("r_detection", "baseline_snr", "hf_snr")}
    components["template_correlation"] = _scalar(correlation)
    quality = .30 * components["r_detection"] + .35 * correlation + .20 * components["baseline_snr"] + .15 * components["hf_snr"]
    if len(beats) < 2:
        quality = min(quality, .69)
    quality = _scalar(quality)
    return {
        "heart_rate_bpm": record["heart_rate_bpm"], "rr_cv": record["rr_cv"],
        "rate_reliable": record["rate_reliable"],
        "qrs_duration_ms": _scalar(median["qrs_duration_ms"]) if median else None,
        "sokolow_lyon_mv": _scalar(median["sokolow_lyon_mv"]) if median else None,
        "q_morph": quality, "reliability": "high" if quality >= RELIABILITY_THRESHOLD else "low",
        "quality_components": components, "r_peaks_detected": record["r_peaks_detected"],
        "complete_beats": len(beats), "window_sec": [start, end], "leads": leads,
    }
