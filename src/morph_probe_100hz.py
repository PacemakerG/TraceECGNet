"""Native 100 Hz counterpart for the locked physical-morphology sensitivity scan."""

import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.signal import butter, find_peaks, sosfiltfilt

from src.morph_probe import FS, _rms, _scalar, measure_window

RATE = 100
_FILTERS = {name: butter(3, band, btype='bandpass', fs=RATE, output='sos')
            for name, band in {'qrs': (7, 25), 'measure': (.5, 45), 'noise': (38, 48)}.items()}


def _samples(seconds):
    return round(seconds * RATE)


def _beat(wave, smooth, derivative, peak, previous, following, floor):
    left = max(0, peak - _samples(.145), (previous + peak) // 2)
    right = min(wave.shape[1], peak + _samples(.15), (peak + following) // 2)
    activity = derivative[left:right]
    active = np.flatnonzero(activity >= max(floor * 2, .09 * activity.max())) + left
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
    # At 100 Hz the 10 ms ST median interval contains only the J+40 sample.
    st_amp = smooth[:, st] - baseline
    t_region = smooth[:, t_start:t_end] - baseline[:, None]
    qrs_mv = smooth[:, onset:offset + 1] - baseline[:, None]
    v1 = qrs_mv[6]
    r_peaks, _ = find_peaks(v1, height=max(.02, .1 * abs(v1.min())))
    after_r = v1[r_peaks[0]:] if len(r_peaks) else v1
    sokolow = max(0, -after_r.min()) + max(0, qrs_mv[10:12].max())
    return {
        'bounds_samples': [int(pr_start * (FS // RATE)), int(t_end * (FS // RATE))],
        'qrs_duration_ms': (offset - onset) * 1000 // RATE,
        'sokolow_lyon_mv': _scalar(sokolow),
        'st_j40_mv': [_scalar(x) for x in st_amp],
        't_high_mv': [_scalar(x) for x in t_region.max(axis=1)],
        't_low_mv': [_scalar(x) for x in t_region.min(axis=1)],
    }, smooth[:, template_start:template_end]


def measure_100hz(wave):
    """Use native sample times and physical mV, with shared beat pooling and polarity bins."""
    wave = np.asarray(wave, dtype=np.float64)
    if wave.shape != (12, RATE * 10) or not np.isfinite(wave).all():
        raise ValueError('Expected finite (12, 1000) native ECG in mV')
    qrs = sosfiltfilt(_FILTERS['qrs'], wave)
    scale = np.maximum(np.quantile(np.abs(qrs), .95, axis=1), .04)
    energy = np.mean(np.minimum(np.square(qrs / scale[:, None]), 36), axis=0)
    envelope = np.sqrt(uniform_filter1d(energy, _samples(.08)).clip(0))
    floor, signal = np.quantile(envelope, [.40, .95])
    peaks, _ = find_peaks(envelope, distance=_samples(.25),
                          prominence=max(.16, .26 * (signal - floor)),
                          height=max(.23, floor + .30 * (signal - floor)))
    interval = np.diff(peaks) / RATE
    smooth = uniform_filter1d(wave, _samples(.014), axis=1)
    derivative = np.mean(np.abs(np.diff(smooth, prepend=smooth[:, :1], axis=1)), axis=0)
    derivative = uniform_filter1d(derivative, _samples(.018))
    derivative_floor = np.quantile(derivative, .3)
    beats, templates = [], []
    for previous, peak, following in zip(np.r_[-RATE, peaks[:-1]], peaks, np.r_[peaks[1:], 1050]):
        result = _beat(wave, smooth, derivative, int(peak), int(previous), int(following), derivative_floor)
        if result is not None:
            beat, template = result
            beats.append(beat)
            templates.append(template)
    if templates:
        shapes = np.asarray(templates)
        shapes -= shapes.mean(axis=-1, keepdims=True)
        template = np.median(shapes, axis=0)
        correlations = np.mean(shapes * template, axis=-1) / np.maximum(_rms(shapes) * _rms(template), 1e-8)
        weights = _rms(template)
        for beat, correlation in zip(beats, correlations, strict=True):
            beat['template_r'] = _scalar(np.dot(correlation, weights) / max(weights.sum(), 1e-8))
    physiological = sosfiltfilt(_FILTERS['measure'], wave)
    drift = wave - physiological
    drift -= np.median(drift, axis=1, keepdims=True)
    noise = sosfiltfilt(_FILTERS['noise'], wave)
    amplitude = _rms(physiological)
    slow_ratio = np.median(_rms(drift) / np.maximum(amplitude, .02))
    hf_ratio = np.median(_rms(noise) / np.maximum(amplitude, .02))
    components = {
        'r_detection': _scalar(min(len(beats) / max(1, len(peaks) - 1), 1)
                               * np.clip((signal - floor) / max(signal, .01), 0, 1)),
        'baseline_snr': _scalar(1 / (1 + slow_ratio ** 2)),
        'hf_snr': _scalar(1 / (1 + (4 * hf_ratio) ** 2)),
    }
    ingredients = {
        'heart_rate_bpm': _scalar(60 / np.median(interval)) if len(interval) else None,
        'rr_cv': _scalar(np.std(interval) / np.mean(interval)) if len(interval) >= 2 else None,
        'quality_components': components,
        'rate_reliable': len(interval) >= 2 and components['r_detection'] >= .35,
        'r_peaks_detected': len(peaks),
        'beats': beats,
    }
    return {**measure_window(ingredients), 'beats': beats}
