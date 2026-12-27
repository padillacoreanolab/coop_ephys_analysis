"""Event-centered raw spectra, recording-weighted summaries, and wide CSVs.

The saved RMS loader and multitaper estimators are shared with baseline.py;
no baseline calculation is called here. Times are seconds except event_dict
intervals, which are milliseconds. Relative plot times are requested window
centers; actual signal windows additionally include onset rounding error.
"""

from datetime import datetime, timezone
from itertools import combinations
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import baseline
from .processing import parse_animal_id, select_recordings_by_condition


TRIAL_KEYS = ["recording", "subject", "condition", "event", "trial_id",
              "event_index", "event_onset_s"]
RECORDING_KEYS = TRIAL_KEYS[:4]
SPECTRAL_KEYS = ["feature", "relative_time_s", "frequency_hz"]
POWER_LABEL = "Power (saved-signal spectral units)"


def _samples(seconds, sampling_rate):
    count = float(seconds) * sampling_rate
    rounded = int(round(count))
    if not np.isclose(count, rounded, rtol=0, atol=1e-6):
        raise ValueError("Window settings must be representable in whole signal samples.")
    return rounded


def _region_pairs(regions, requested):
    pairs = []
    candidates = combinations(regions, 2) if requested is None else requested
    for pair in candidates:
        if isinstance(pair, str) or len(pair) != 2 or pair[0] == pair[1]:
            raise ValueError("Each pair must contain two distinct regions.")
        if any(region not in regions for region in pair):
            raise ValueError(f"Pair {pair!r} contains an unselected region.")
        pair = tuple(sorted(pair))
        if pair in pairs:
            raise ValueError("Duplicate or reversed region pairs are not allowed.")
        pairs.append(pair)
    if not pairs:
        raise ValueError("Coherence requires at least one region pair.")
    return sorted(pairs)


def _group_summary(recordings, keys):
    summary = recordings.groupby(keys, sort=False, dropna=False).agg(
        mean=("mean", "mean"), sd=("mean", "std"), n_recordings=("mean", "count"),
    ).reset_index()
    summary["sem"] = summary.sd / np.sqrt(summary.n_recordings.replace(0, np.nan))
    return summary


def _summarize(points, metric):
    # Retain excluded epochs in the tables, but never let them enter a mean.
    eligible = points.assign(value=points[metric].where(points.epoch_in_bounds))
    spectra = eligible.groupby(RECORDING_KEYS + SPECTRAL_KEYS, sort=False).agg(
        mean=("value", "mean"), n_valid_trials=("value", "count"),
    ).reset_index()
    traces = spectra.groupby(RECORDING_KEYS + ["feature", "relative_time_s"], sort=False).agg(
        mean=("mean", "mean"), n_valid_frequencies=("mean", "count"),
    ).reset_index()
    trial_traces = points.groupby(
        TRIAL_KEYS + ["feature", "relative_time_s", "epoch_in_bounds"], sort=False,
    ).agg(mean=(metric, "mean"), n_valid_frequencies=(metric, "count")).reset_index()
    return dict(
        trial_traces=trial_traces,
        recording_spectrograms=spectra,
        group_spectrograms=_group_summary(spectra, SPECTRAL_KEYS),
        recording_traces=traces,
        group_traces=_group_summary(traces, ["feature", "relative_time_s"]),
    )


def calculate_event_raw_power(lfp_collection, event, **kwargs):
    """Calculate raw event-centered power; see calculate_event_raw for options."""
    return calculate_event_raw(lfp_collection, event, metric="power", **kwargs)


def calculate_event_raw_coherence(lfp_collection, event, **kwargs):
    """Calculate trialwise magnitude-squared coherence, averaging tapers only.

    See calculate_event_raw for shared options and region_pairs selection.
    """
    return calculate_event_raw(lfp_collection, event, metric="coherence", **kwargs)


def calculate_event_raw(
    lfp_collection, event, *, metric="power", condition_recordings=None,
    selected_condition=None, event_len=4., pre_window=3.5, post_window=0.,
    regions=None, region_pairs=None, freq_range=None,
):
    """Recompute raw spectra using saved RMS signals and spectral settings.

    regions defaults to all regions; region_pairs defaults to all unique
    unordered pairs for coherence. freq_range is an inclusive (low, high) Hz
    interval. event_len=None uses each event's actual duration. Timing and
    condition selection arguments follow the baseline calculation interfaces.

    Incomplete epochs retain extractable raw values but are excluded from all
    recording/group summaries. Missing samples invalidate only the affected
    feature/window. No baseline, normalization, interpolation, or trial pooling
    occurs. trial_traces retain raw band means, including excluded epochs.
    """
    from spectral_connectivity import Multitaper

    if metric not in ("power", "coherence"):
        raise ValueError("metric must be power or coherence.")
    if metric == "power" and region_pairs is not None:
        raise ValueError("region_pairs is only supported for coherence.")
    if not isinstance(event, str) or not event:
        raise ValueError("event must be a nonempty event name.")
    for name, value in (("pre_window", pre_window), ("post_window", post_window)):
        if not np.isfinite(value) or value < 0:
            raise ValueError(f"{name} must be finite and nonnegative.")
    if event_len is not None and (not np.isfinite(event_len) or event_len <= 0):
        raise ValueError("event_len must be positive and finite, or None.")
    if freq_range is not None:
        bounds = np.asarray(freq_range, dtype=float)
        if bounds.shape != (2,) or not np.isfinite(bounds).all() or not 0 <= bounds[0] <= bounds[1]:
            raise ValueError("freq_range must contain ordered nonnegative Hz bounds.")
    if (condition_recordings is None) != (selected_condition is None):
        raise ValueError("Supply condition_recordings and selected_condition together.")
    recordings = (list(lfp_collection.recordings) if condition_recordings is None else
                  select_recordings_by_condition(lfp_collection, condition_recordings, selected_condition))
    if not recordings or len({rec.name for rec in recordings}) != len(recordings):
        raise ValueError("Select a nonempty collection with unique recording names.")

    frames, qc_rows, spectral_settings = [], [], []
    counts, skipped = {}, {}
    reference = None
    for rec in recordings:
        if not hasattr(rec, "rms_traces") or rec.rms_traces.ndim != 2:
            raise ValueError(f"{rec.name}: saved two-dimensional rms_traces are required.")
        fs, window, step, bandwidth = map(float, (
            rec.resample_rate, rec.timewindow, rec.timestep, rec.halfbandwidth,
        ))
        if not np.isfinite([fs, window, step, bandwidth]).all() or min(fs, window, step, bandwidth) <= 0:
            raise ValueError(f"{rec.name}: invalid spectral settings.")
        n_window, n_step = _samples(window, fs), _samples(step, fs)
        if n_window < 2 or n_window % 2 or n_step < 1:
            raise ValueError("Require an even spectral window >= 2 samples and step >= 1 sample.")
        selected = list(rec.brain_region_dict) if regions is None else list(regions)
        if not selected or len(set(selected)) != len(selected):
            raise ValueError("Select at least one region, without duplicates.")
        if any(region not in rec.brain_region_dict for region in selected):
            raise ValueError(f"{rec.name}: requested region is missing.")
        indices = [rec.brain_region_dict[region] for region in selected]
        pairs = _region_pairs(selected, region_pairs) if metric == "coherence" else []
        features = [json.dumps(pair) for pair in pairs] if pairs else selected
        signature = (fs, window, step, bandwidth, tuple(selected), tuple(pairs))
        if reference is not None and signature != reference:
            raise ValueError("Selected recordings have incompatible spectral settings or regions.")
        reference = signature
        template = Multitaper(np.zeros((n_window, 1)), sampling_frequency=fs,
                             time_window_duration=window, time_halfbandwidth_product=bandwidth)
        tapers = template.tapers
        if metric == "coherence" and tapers.shape[-1] < 2:
            raise ValueError("Coherence requires at least two retained tapers.")
        spectral_settings.append(dict(
            recording=rec.name, sampling_rate=fs, timewindow=window, timestep=step,
            halfbandwidth=bandwidth, n_tapers=int(tapers.shape[-1]),
            source_h5=getattr(rec, "source_h5", None),
        ))
        full_freqs = template.frequencies
        if hasattr(full_freqs, "get"):
            full_freqs = full_freqs.get()
        full_freqs = np.asarray(full_freqs)[:(len(full_freqs) + 1) // 2]
        freq_indices = np.arange(len(full_freqs)) if freq_range is None else np.flatnonzero(
            (full_freqs >= freq_range[0]) & (full_freqs <= freq_range[1]))
        if not len(freq_indices):
            raise ValueError("No spectral bins inside freq_range.")
        frequencies = full_freqs[freq_indices]
        events = np.asarray((getattr(rec, "event_dict", None) or {}).get(event, []), dtype=float)
        counts[rec.name] = 0
        if not events.size:
            skipped[rec.name] = "missing or empty event"
            continue
        if events.ndim != 2 or events.shape[1] != 2:
            raise ValueError(f"{rec.name}: events must have shape (n_events, 2).")
        condition = str(getattr(rec, "condition", "unknown"))
        if condition_recordings is not None:
            labels = [selected_condition] if isinstance(selected_condition, str) else selected_condition
            condition = " | ".join(label for label in labels if rec.name in condition_recordings[label])

        for event_index, (onset_ms, stop_ms) in enumerate(events):
            onset = onset_ms / 1000.
            identity = dict(recording=rec.name, subject=str(getattr(rec, "subject", parse_animal_id(rec.name))),
                            condition=condition, event=event,
                            trial_id=json.dumps([rec.name, event, event_index]),
                            event_index=event_index, event_onset_s=onset)
            if not np.isfinite([onset_ms, stop_ms]).all() or stop_ms <= onset_ms:
                qc_rows.append({**identity, "status": "invalid_event_interval"})
                continue
            anchor = int(round(onset * fs))
            rounding = anchor / fs - onset
            duration = (stop_ms - onset_ms) / 1000. if event_len is None else event_len
            centers = np.arange(-_samples(pre_window, fs),
                                int(np.ceil((duration + post_window) * fs - 1e-7)), n_step)
            starts = anchor + centers - n_window // 2
            if metric == "power":
                values, computed_freqs, in_bounds = baseline._window_power(rec, starts, n_window, indices, tapers)
                values[(values < 0) | ~np.isfinite(values)] = np.nan
            else:
                pair_indices = [(selected.index(a), selected.index(b)) for a, b in pairs]
                values, computed_freqs, in_bounds = baseline._window_coherence(
                    rec, starts, n_window, indices, tapers, pair_indices)
            if not np.allclose(computed_freqs, full_freqs):
                raise ValueError("Spectral estimator returned unexpected frequencies.")
            values = values[:, freq_indices, :]
            epoch_in_bounds = bool(in_bounds.all())
            finite = np.isfinite(values)
            counts[rec.name] += int(epoch_in_bounds and finite.any())
            status = "ok" if finite.all() else "partial" if finite.any() else "all_nan"
            if not epoch_in_bounds:
                status = "event_window_out_of_bounds"
            qc_rows.append({**identity, "status": status, "epoch_in_bounds": epoch_in_bounds,
                            "event_stop_s": stop_ms / 1000., "onset_rounding_error_s": rounding,
                            "n_finite_values": int(finite.sum()), "n_values": int(values.size)})
            nt, nf, nr = values.shape
            frame = pd.DataFrame({
                **identity, "epoch_in_bounds": epoch_in_bounds, "onset_rounding_error_s": rounding,
                "relative_time_s": np.repeat(centers / fs, nf * nr),
                "window_start_s": np.repeat(starts / fs, nf * nr),
                "window_stop_s": np.repeat((starts + n_window) / fs, nf * nr),
                "frequency_hz": np.tile(np.repeat(frequencies, nr), nt),
                "feature": np.tile(features, nt * nf), metric: values.ravel(),
            })
            frames.append(frame)

    if not frames:
        raise ValueError(f"No valid event intervals for {event!r}; skipped={skipped}; QC={qc_rows}")
    points = pd.concat(frames, ignore_index=True)
    tables = {f"trial_{metric}": points, "event_qc": pd.DataFrame(qc_rows), **_summarize(points, metric)}
    if pairs:
        pair_map = dict(zip(features, pairs))
        for table in tables.values():
            if "feature" in table:
                table["region_1"] = table.feature.map(lambda key: pair_map[key][0])
                table["region_2"] = table.feature.map(lambda key: pair_map[key][1])
    settings = dict(
        event=event, metric=metric, event_len=event_len, pre_window=pre_window, post_window=post_window,
        freq_range=None if freq_range is None else list(freq_range), regions=selected, region_pairs=pairs,
        selected_condition=selected_condition, spectral_settings=spectral_settings,
        time_reference="spectral window center relative to rounded event anchor",
        spectral_source="event-aligned saved rms_traces", expectation_type="tapers",
        incomplete_epoch_policy="exclude whole occurrence from summaries; retain raw values",
        averaging="trials within recording, frequencies for traces, equal recording weights",
        created_utc=datetime.now(timezone.utc).isoformat(),
    )
    return dict(kind=f"event_raw_{metric}", settings=settings, tables=tables, features=features,
                frequencies=frequencies, event_counts=counts, skipped_recordings=skipped)


def _check_result(result):
    if not isinstance(result, dict) or result.get("kind") not in ("event_raw_power", "event_raw_coherence"):
        raise ValueError("Supply a prepared raw power or coherence result.")
    return result["settings"]["metric"]


def _feature_label(feature, metric):
    return " / ".join(json.loads(feature)) if metric == "coherence" else feature


def plot_event_raw_spectrogram(result, *, plot=True, cmap="viridis", vmin=None, vmax=None,
                               title=None, power_scale="linear"):
    """Plot prepared means, optionally displaying power as 10*log10(mean power).

    The dB transform follows the existing averaging and only affects the image.
    Nonpositive/nonfinite power is masked; source tables and exports stay raw.
    dB is relative to one saved-signal power unit, not an event baseline, and
    does not remove the 1/f component. Automatic limits span finite dB values;
    linear power and coherence retain their existing zero-based color limits.
    """
    import matplotlib.pyplot as plt

    metric = _check_result(result)
    if power_scale not in ("linear", "db"):
        raise ValueError("power_scale must be 'linear' or 'db'.")
    if power_scale == "db" and metric != "power":
        raise ValueError("The dB display is supported only for power.")
    axes = []
    summary = result["tables"]["group_spectrograms"]
    colorbar_label = POWER_LABEL if metric == "power" else "Magnitude-squared coherence"
    if power_scale == "db":
        power = summary["mean"].to_numpy(dtype=float)
        valid = np.isfinite(power) & (power > 0)
        displayed = np.full(power.shape, np.nan)
        displayed[valid] = 10 * np.log10(power[valid])
        summary = summary.assign(mean=displayed)
        finite = displayed[valid]
        low, high = (finite.min(), finite.max()) if finite.size else (-1., 1.)
        if low == high:
            low, high = low - .5, high + .5
        vmin = low if vmin is None else vmin
        vmax = high if vmax is None else vmax
        if not np.isfinite([vmin, vmax]).all() or vmin >= vmax:
            raise ValueError("dB color limits must be finite with vmin < vmax.")
        colorbar_label = "Power (dB re 1 saved-signal power unit)"
    else:
        vmin = 0. if vmin is None else vmin
        if vmax is None:
            vmax = 1. if metric == "coherence" else summary["mean"].max()
        if not np.isfinite(vmax) or vmax <= vmin:
            vmax = vmin + 1.
    if plot:
        for feature in result["features"]:
            data = summary.loc[summary.feature.eq(feature)].pivot(
                index="frequency_hz", columns="relative_time_s", values="mean")
            fig, ax = plt.subplots(figsize=(8, 4))
            mesh = ax.pcolormesh(data.columns, data.index, data.values, shading="auto",
                                 cmap=cmap, vmin=vmin, vmax=vmax)
            fig.colorbar(mesh, ax=ax, label=colorbar_label)
            ax.axvline(0, color="black", linestyle="--", linewidth=1)
            ax.set(xlabel="Time from event onset (s)", ylabel="Frequency (Hz)",
                   title=f"{title or result['settings']['event']} | {_feature_label(feature, metric)}")
            axes.append(ax)
    return {**result, "axes": axes}


def plot_event_raw_traces(result, comparison=None, *, labels=None, plot=True, title=None):
    """Plot prepared recording-weighted raw traces with recording-level SEM."""
    import matplotlib.pyplot as plt

    metric = _check_result(result)
    results = [result] if comparison is None else [result, comparison]
    for other in results[1:]:
        if _check_result(other) != metric or other["features"] != result["features"]:
            raise ValueError("Comparison metrics and features must match.")
        for key in ("event_len", "pre_window", "post_window", "freq_range"):
            if other["settings"][key] != result["settings"][key]:
                raise ValueError(f"Comparison setting {key} must match.")
        if not np.array_equal(other["frequencies"], result["frequencies"]):
            raise ValueError("Comparison frequencies must match.")
    labels = [item["settings"]["event"] for item in results] if labels is None else list(labels)
    if len(labels) != len(results):
        raise ValueError("Supply one label per result.")
    axes = []
    if plot:
        for feature in result["features"]:
            _, ax = plt.subplots(figsize=(8, 4))
            for label, item in zip(labels, results):
                data = item["tables"]["group_traces"]
                data = data.loc[data.feature.eq(feature)].sort_values("relative_time_s")
                line, = ax.plot(data.relative_time_s, data["mean"], label=label)
                ax.fill_between(data.relative_time_s, data["mean"] - data["sem"],
                                data["mean"] + data["sem"], alpha=.2, color=line.get_color())
            ax.axvline(0, color="black", linestyle="--", linewidth=1)
            ax.set(xlabel="Time from event onset (s)",
                   ylabel=POWER_LABEL if metric == "power" else "Magnitude-squared coherence",
                   title=f"{title or metric.title()} | {_feature_label(feature, metric)}")
            ax.legend()
            axes.append(ax)
    return dict(kind="event_raw_traces", axes=axes,
                lines=[dict(label=label, result=item) for label, item in zip(labels, results)])


def _export_frame(results, *, day=None, pairing_dict=None):
    """Build the shared wide schema without dropping all-NaN observations."""
    entries = [(results["settings"]["event"], results)] if "kind" in results else list(results.items())
    if not entries:
        raise ValueError("Supply at least one prepared result.")
    metric = _check_result(entries[0][1])
    frequencies = np.sort(entries[0][1]["frequencies"])
    frequency_columns = [f"freq_{i:03d}_{float(f):.15g}_Hz" for i, f in enumerate(frequencies, 1)]
    partners = baseline._validated_pairing_dict(pairing_dict)
    roles = {"subject with recipient": "subject", "subject alone": "subject", "recipient": "recipient"}
    choices = {"filtered selfish nose poke": "selfish", "filtered coop nose poke": "coop"}
    frames = []
    for selection, result in entries:
        if _check_result(result) != metric or not np.array_equal(np.sort(result["frequencies"]), frequencies):
            raise ValueError("Export selections must share a metric and frequency grid.")
        source_day = result["settings"].get("inputs", {}).get("day")
        if day is not None and source_day is not None and day != source_day:
            raise ValueError("day conflicts with the calculation's input day.")
        points = result["tables"][f"trial_{metric}"]
        keys = ["trial_id", "relative_time_s", "feature"]
        wide = points.pivot(index=keys, columns="frequency_hz", values=metric).reindex(columns=frequencies)
        ids = points.drop_duplicates(keys).set_index(keys).reindex(wide.index).reset_index()
        animals = ids.subject.map(baseline._normalize_animal_id)
        paired = animals.map(partners).mask(ids.condition.eq("subject alone"), "").fillna("")
        social = ids.condition.isin(["subject with recipient", "recipient"])
        if pairing_dict is not None and (social & paired.eq("")).any():
            raise ValueError("Missing partner IDs for selected social animals.")
        sources = {item["recording"]: Path(item.get("source_h5") or "").name
                   for item in result["settings"]["spectral_settings"]}
        frame = pd.DataFrame(dict(
            day=day if day is not None else source_day, animal_id=animals,
            role=ids.condition.map(roles).fillna(""), paired_subject_id=paired,
            h5_file=ids.recording.map(sources), rec_file=ids.recording,
            choice=ids.event.map(choices).fillna(ids.event), trial_number=ids.event_index + 1,
            alignment_time_s=ids.event_onset_s, relative_time_s=ids.relative_time_s,
            window_start_s=ids.window_start_s, window_stop_s=ids.window_stop_s,
            onset_rounding_error_s=ids.onset_rounding_error_s,
            metric=metric, feature=ids.feature, epoch_in_bounds=ids.epoch_in_bounds,
            selection=str(selection), condition=ids.condition, event=ids.event, trial_id=ids.trial_id,
        ))
        if metric == "coherence":
            frame["region_1"], frame["region_2"] = ids.region_1, ids.region_2
        values = wide.reset_index(drop=True)
        values.columns = frequency_columns
        frames.append(pd.concat([frame, values], axis=1))
    return pd.concat(frames, ignore_index=True).sort_values(
        ["rec_file", "selection", "trial_number", "relative_time_s", "feature"],
        kind="stable", ignore_index=True,
    )


def export_event_raw_trialwise_csv(results, path, *, day=None, pairing_dict=None,
                                   split_by_recording=True, overwrite=False):
    """Export raw spectra (one metric) with the existing frequency-column layout.

    Accept a prepared result or selection mapping. Returns recording -> Path
    when split_by_recording=True, otherwise a single CSV Path. Zero and missing
    values are preserved. No calculations are repeated and no baseline fields
    or value_type rows are added.
    """
    if not split_by_recording and Path(path).suffix.lower() != ".csv":
        raise ValueError("path must name a .csv file.")
    frame = _export_frame(results, day=day, pairing_dict=pairing_dict)
    return baseline._write_trialwise_csv(frame, path, split_by_recording=split_by_recording, overwrite=overwrite)


def export_event_raw_power_trialwise_csv(results, path, **kwargs):
    """Power-only convenience interface to export_event_raw_trialwise_csv."""
    entries = [results] if "kind" in results else results.values()
    if any(_check_result(result) != "power" for result in entries):
        raise ValueError("Expected raw power results.")
    return export_event_raw_trialwise_csv(results, path, **kwargs)


def export_event_raw_coherence_trialwise_csv(results, path, **kwargs):
    """Coherence-only convenience interface to export_event_raw_trialwise_csv."""
    entries = [results] if "kind" in results else results.values()
    if any(_check_result(result) != "coherence" for result in entries):
        raise ValueError("Expected raw coherence results.")
    return export_event_raw_trialwise_csv(results, path, **kwargs)


def validate_event_raw_csv(paths, *, results=None, day=None, pairing_dict=None):
    """Reload CSVs with pandas; return file checks, trial counts and missingness.

    Optional prepared results enable full source-table/metadata comparison.
    All validation failures raise ValueError; no files are changed. Counts use
    unique recording/event/trial identities, never feature or time row counts.
    """
    paths = list(paths.values()) if isinstance(paths, dict) else list(paths)
    if not paths:
        raise ValueError("No CSV paths supplied.")
    frames = [pd.read_csv(path, keep_default_na=False, na_values=[""]) for path in paths]
    data = pd.concat(frames, ignore_index=True)
    required = {"rec_file", "trial_id", "trial_number", "alignment_time_s", "relative_time_s",
                "feature", "metric", "epoch_in_bounds", "choice", "condition", "event",
                "animal_id", "paired_subject_id", "role", "selection", "day", "h5_file",
                "window_start_s", "window_stop_s", "onset_rounding_error_s"}
    if not required.issubset(data):
        raise ValueError(f"Missing columns: {sorted(required - set(data))}")
    if any(list(frame.columns) != list(frames[0].columns) for frame in frames):
        raise ValueError("CSV schemas differ between recordings.")
    frequencies = [column for column in data if column.startswith("freq_")]
    if not frequencies or data.metric.nunique() != 1 or data.metric.iloc[0] not in ("power", "coherence"):
        raise ValueError("Expected frequency columns and a single raw metric.")
    keys = ["rec_file", "selection", "trial_id", "relative_time_s", "feature"]
    if data.duplicated(keys).any():
        raise ValueError("Duplicate trial/time/feature observations.")
    values = data[frequencies].to_numpy(dtype=float)
    if np.isinf(data.select_dtypes(include=np.number).to_numpy()).any():
        raise ValueError("Export contains infinite values.")
    if np.any(values < -1e-10) or (data.metric.iloc[0] == "coherence" and np.any(values > 1 + 1e-10)):
        raise ValueError("Raw spectral values are outside the expected range.")
    if not data.epoch_in_bounds.isin([True, False]).all():
        raise ValueError("epoch_in_bounds must contain booleans.")
    identity = ["rec_file", "trial_id"]
    metadata = ["trial_number", "alignment_time_s", "animal_id", "paired_subject_id", "role",
                "choice", "condition", "event", "epoch_in_bounds", "day", "onset_rounding_error_s"]
    if data.groupby(identity)[metadata].nunique(dropna=False).gt(1).any().any():
        raise ValueError("Inconsistent trial metadata.")
    centers = (data.window_start_s + data.window_stop_s) / 2
    expected_centers = data.alignment_time_s + data.onset_rounding_error_s + data.relative_time_s
    if not np.allclose(centers, expected_centers, rtol=0, atol=1e-9):
        raise ValueError("Exported signal windows do not match event alignment.")
    partners = baseline._validated_pairing_dict(pairing_dict)
    if pairing_dict is not None:
        expected_partners = data.animal_id.map(baseline._normalize_animal_id).map(partners)
        expected_partners = expected_partners.mask(data.condition.eq("subject alone"), "").fillna("")
        if not data.paired_subject_id.fillna("").eq(expected_partners).all():
            raise ValueError("Partner IDs disagree with pairing_dict.")
    if data.metric.iloc[0] == "coherence":
        if not {"region_1", "region_2"}.issubset(data):
            raise ValueError("Missing coherence pair identifiers.")
        expected_features = [json.dumps([a, b]) for a, b in zip(data.region_1, data.region_2)]
        if not data.region_1.lt(data.region_2).all() or not data.feature.eq(expected_features).all():
            raise ValueError("Coherence pairs must be canonical and match feature.")
    if results is not None:
        expected = _export_frame(results, day=day, pairing_dict=pairing_dict)
        expected = expected.mask(expected.eq(""), np.nan)
        try:
            pd.testing.assert_frame_equal(
                data.sort_values(keys).reset_index(drop=True),
                expected.sort_values(keys).reset_index(drop=True),
                check_dtype=False, check_exact=False, rtol=1e-12, atol=1e-14,
            )
        except AssertionError as error:
            raise ValueError("CSV does not match prepared source tables or metadata.") from error

    observations = data.assign(n_finite=np.isfinite(values).sum(axis=1), n_values=len(frequencies))
    trial_keys = identity + ["choice", "alignment_time_s", "epoch_in_bounds"]
    trials = observations.groupby(trial_keys, dropna=False, sort=False).agg(
        n_finite=("n_finite", "sum"), n_values=("n_values", "sum"),
    ).reset_index()
    trials["missingness"] = np.select(
        [trials.n_finite.eq(0), trials.n_finite.eq(trials.n_values)],
        ["all_nan", "fully_finite"], default="partial_nan")
    trials["boundary_excluded"] = ~trials.epoch_in_bounds
    counts = trials.groupby(["rec_file", "choice"], sort=False).agg(
        n_trials=("trial_id", "size"), boundary_excluded=("boundary_excluded", "sum"),
        fully_finite=("missingness", lambda x: x.eq("fully_finite").sum()),
        partial_nan=("missingness", lambda x: x.eq("partial_nan").sum()),
        all_nan=("missingness", lambda x: x.eq("all_nan").sum()),
    ).reset_index()
    feature_missingness = observations.groupby(trial_keys + ["feature"], dropna=False, sort=False).agg(
        n_finite=("n_finite", "sum"), n_values=("n_values", "sum"),
    ).reset_index()
    return dict(
        file_checks=pd.DataFrame({"csv": [str(path) for path in paths], "rows": [len(frame) for frame in frames],
                                 "passed": True, "source_compared": results is not None}),
        counts=counts, trials=trials,
        affected_trials=trials.loc[trials.missingness.ne("fully_finite") | trials.boundary_excluded],
        feature_missingness=feature_missingness.loc[feature_missingness.n_finite.lt(feature_missingness.n_values)],
    )
