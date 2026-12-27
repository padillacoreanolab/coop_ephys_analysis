"""Raw event spectra: alignment, shared estimators, aggregation and CSV fidelity."""
import contextlib
import copy
from datetime import datetime, timezone
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from coop_ephys_analysis.lfp import event_raw as raw
from coop_ephys_analysis.lfp import baseline
from test_lfp_baseline import fake_power
from test_lfp_coherence_baseline import recording


class EventRawTests(unittest.TestCase):
    def tearDown(self):
        plt.close("all")

    def calculate(self, metric="power", rec=None, **kwargs):
        options = dict(freq_range=(4, 8), pre_window=1., event_len=1.)
        options.update(kwargs)
        return raw.calculate_event_raw(SimpleNamespace(recordings=[rec or recording()]),
                                       "poke", metric=metric, **options)

    def test_exact_alignment_distinct_trials_and_no_baselines(self):
        with patch.object(baseline, "_window_power", side_effect=fake_power) as estimate, \
             patch.object(baseline, "calculate_event_baseline_power", side_effect=AssertionError), \
             patch.object(baseline, "calculate_event_baseline_coherence", side_effect=AssertionError):
            result = self.calculate()
        self.assertEqual(estimate.call_count, 2)
        np.testing.assert_array_equal(estimate.call_args_list[0].args[1], [650, 700, 750, 800])
        points = result["tables"]["trial_power"]
        np.testing.assert_allclose(points.onset_rounding_error_s, -.0003)
        np.testing.assert_allclose((points.window_start_s + points.window_stop_s) / 2,
                                   points.event_onset_s + points.onset_rounding_error_s + points.relative_time_s)
        onset = points.loc[points.relative_time_s.eq(0)]
        np.testing.assert_allclose(onset.loc[onset.event_index.eq(0), "power"], 9.5)
        np.testing.assert_allclose(onset.loc[onset.event_index.eq(1), "power"], 195.)
        self.assertFalse(any("baseline" in name for name in result["tables"]))
        self.assertEqual(result["event_counts"], {"a": 2})

    def test_raw_values_match_existing_estimators_for_both_metrics(self):
        for metric, calculate in [("power", baseline.calculate_event_baseline_power),
                                  ("coherence", baseline.calculate_event_baseline_coherence)]:
            rec = recording()
            old = calculate(SimpleNamespace(recordings=[rec]), "poke", freq_range=(4, 8),
                            pre_window=1, event_len=1)
            new = self.calculate(metric, rec)
            before = old["tables"][f"trial_{metric}"]
            after = new["tables"][f"trial_{metric}"]
            np.testing.assert_allclose(after[metric], before[metric], equal_nan=True)
            np.testing.assert_allclose(after.relative_time_s, before.relative_time_s)
            self.assertEqual(list(after.trial_id), list(before.trial_id))

    def test_artifacts_invalidate_only_affected_region_and_pairs(self):
        rec = recording()
        rec.rms_traces[750, 0] = np.nan
        for metric in ("power", "coherence"):
            result = self.calculate(metric, rec)
            points = result["tables"][f"trial_{metric}"]
            onset = points.loc[points.event_index.eq(0) & points.relative_time_s.eq(0)]
            affected = onset.feature.eq("A") if metric == "power" else onset.region_1.eq("A")
            self.assertTrue(onset.loc[affected, metric].isna().all())
            self.assertTrue(onset.loc[~affected, metric].notna().all())
            self.assertTrue(points.loc[points.event_index.eq(1), metric].notna().all())

    def test_boundaries_invalid_intervals_and_variable_duration(self):
        rec = recording()
        rec.event_dict["poke"] = [[800, 900], [8000, 8500], [9000, 9000], [np.nan, 10000]]
        result = self.calculate(rec=rec, event_len=None)
        points = result["tables"]["trial_power"]
        early = points.loc[points.event_index.eq(0)]
        self.assertFalse(early.epoch_in_bounds.any())
        self.assertTrue(early.power.notna().any())
        self.assertEqual(result["event_counts"], {"a": 1})
        self.assertEqual(result["tables"]["event_qc"].status.eq("invalid_event_interval").sum(), 2)
        self.assertEqual(set(points.event_index), {0, 1})
        valid = points.loc[points.epoch_in_bounds]
        expected = valid.groupby(raw.SPECTRAL_KEYS).power.mean().sort_index()
        actual = result["tables"]["group_spectrograms"].set_index(raw.SPECTRAL_KEYS)["mean"].sort_index()
        pd.testing.assert_series_equal(actual.dropna(), expected, check_names=False)
        # A boundary-excluded epoch can retain raw values while every summary is NaN.
        rec.event_dict["poke"] = [[200, 300]]
        result = self.calculate(rec=rec)
        self.assertTrue(result["tables"]["group_traces"]["mean"].isna().all())

    def test_insufficient_tapers_and_pair_validation(self):
        rec = recording()
        rec.halfbandwidth = 1.
        with self.assertRaisesRegex(ValueError, "two retained tapers"):
            self.calculate("coherence", rec)
        for pairs in [[("A", "A")], [("A", "B"), ("B", "A")], [("A", "Z")]]:
            with self.assertRaises(ValueError):
                self.calculate("coherence", region_pairs=pairs)
        with self.assertRaises(ValueError):
            self.calculate(freq_range=(101, 102))

    def test_opposite_phase_trials_are_not_pooled(self):
        rec = recording()
        t = np.arange(len(rec.rms_traces)) / rec.resample_rate
        rec.rms_traces[:, 0] = np.sin(2 * np.pi * 8 * t)
        rec.rms_traces[:, 1] = rec.rms_traces[:, 0] * np.where(t < 13, 1., -1.)
        result = self.calculate("coherence", rec, region_pairs=[("A", "B")], freq_range=(8, 8))
        self.assertTrue((result["tables"]["trial_coherence"].coherence > .999).all())
        self.assertTrue((result["tables"]["group_traces"]["mean"] > .999).all())

    def test_recording_weights_sem_and_frequency_order(self):
        rows = []
        for rec, trial, values in [("a", 0, [2., 8.]), ("a", 1, [4., np.nan]), ("b", 0, [10., 10.])]:
            for frequency, value in zip([4., 8.], values):
                rows.append(dict(recording=rec, subject=rec, condition="social", event="poke",
                                 trial_id=f"{rec}{trial}", event_index=trial, event_onset_s=8.,
                                 feature="A", relative_time_s=0., frequency_hz=frequency,
                                 power=value, epoch_in_bounds=True))
        tables = raw._summarize(pd.DataFrame(rows), "power")
        # Recording a: mean([mean(2,4), mean(8,NaN)]) = 5.5, not mean(5,4).
        np.testing.assert_allclose(tables["recording_traces"]["mean"], [5.5, 10.])
        np.testing.assert_allclose(tables["group_traces"]["mean"], [7.75])
        np.testing.assert_allclose(tables["group_traces"]["sem"], [2.25])
        np.testing.assert_allclose(tables["trial_traces"]["mean"], [5., 4., 10.])
        single = raw._summarize(pd.DataFrame(rows).query("recording == 'a'"), "power")
        self.assertTrue(single["group_traces"]["sem"].isna().all())

    def test_prepared_plots_csv_roundtrip_and_corruption_detection(self):
        for metric in ("power", "coherence"):
            rec = recording()
            rec.condition = "subject with recipient"
            rec.event_dict["poke"] = [[8000, 8500], [18000, 18500], [200, 300]]
            rec.rms_traces[1700:1900] = np.nan
            result = self.calculate(metric, rec)
            original = copy.deepcopy(result)
            with tempfile.TemporaryDirectory() as tmp, \
                 patch.object(baseline, "_window_power", side_effect=AssertionError), \
                 patch.object(baseline, "_window_coherence", side_effect=AssertionError):
                spec = raw.plot_event_raw_spectrogram(result)
                trace = raw.plot_event_raw_traces(result, result, labels=["first", "second"])
                self.assertIn("Power" if metric == "power" else "coherence", trace["axes"][0].get_ylabel())
                if metric == "coherence":
                    self.assertEqual(spec["axes"][0].collections[0].get_clim(), (0., 1.))
                paths = raw.export_event_raw_trialwise_csv(result, tmp, day=8, pairing_dict={"1-2": "1-3"})
                report = raw.validate_event_raw_csv(paths, results=result, day=8, pairing_dict={"1-2": "1-3"})
                self.assertEqual(report["counts"].n_trials.sum(), 3)
                self.assertEqual(report["counts"].all_nan.sum(), 1)
                self.assertEqual(report["counts"].boundary_excluded.sum(), 1)
                with self.assertRaises(FileExistsError):
                    raw.export_event_raw_trialwise_csv(result, tmp)
                path = next(iter(paths.values()))
                frame = pd.read_csv(path, float_precision="round_trip")
                self.assertFalse(any("baseline" in name for name in frame))
                self.assertNotIn("value_type", frame)
                self.assertTrue(frame.paired_subject_id.eq("1-3").all())
                frequency = next(column for column in frame if column.startswith("freq_"))
                for corruption in ("duplicate", "value", "metadata", "infinity", "missing_row"):
                    broken = frame.copy()
                    if corruption == "duplicate":
                        broken = pd.concat([broken, broken.iloc[:1]])
                    elif corruption == "value":
                        broken.loc[0, frequency] = .12345
                    elif corruption == "metadata":
                        broken.loc[0, "alignment_time_s"] += 1
                    elif corruption == "infinity":
                        broken.loc[0, frequency] = np.inf
                    else:
                        broken = broken.iloc[1:]
                    broken.to_csv(path, index=False)
                    with self.assertRaises(ValueError, msg=corruption):
                        raw.validate_event_raw_csv(paths, results=result, day=8, pairing_dict={"1-2": "1-3"})
            for name, table in result["tables"].items():
                pd.testing.assert_frame_equal(table, original["tables"][name])

    def test_notebook_synthetic_workflow(self):
        import nbformat
        from IPython.core.inputtransformer2 import TransformerManager
        from coop_ephys_analysis.lfp import build_condition_dict, update_collection_events_from_behavior

        root = Path(__file__).resolve().parents[1]
        notebook = nbformat.read(root / "notebooks/lfp/event_raw_analysis.ipynb", as_version=4)
        nbformat.validate(notebook)
        for cell in notebook.cells:
            if cell.cell_type == "code":
                self.assertIsNone(cell.execution_count)
                self.assertEqual(cell.outputs, [])
                compile(TransformerManager().transform_cell(cell.source), "<raw notebook>", "exec")
        recs = [recording("test_1-2_merged.rec"), recording("test_1-3_merged.rec")]
        recs[1].subject = "1-3"
        for rec in recs:
            del rec.condition
        collection = SimpleNamespace(recordings=recs)
        behaviors = {
            rec.name: {event: np.asarray(rec.event_dict["poke"]) / 1000
                       for event in ("filtered selfish nose poke", "filtered coop nose poke")}
            for rec in recs
        }
        with tempfile.TemporaryDirectory() as tmp:
            namespace = dict(
                REPO_ROOT=Path(tmp), DAY=8, collection=collection, collection_path=Path(tmp)/"collection.json",
                behavior_path=Path(tmp)/"events.pkl", datetime=datetime, timezone=timezone,
                np=np, pd=pd, plt=plt, Path=Path, display=lambda value: None,
                load_pickle=lambda path: behaviors, build_condition_dict=build_condition_dict,
                update_collection_events_from_behavior=update_collection_events_from_behavior,
            )
            for name in ("calculate_event_raw_power", "calculate_event_raw_coherence",
                         "plot_event_raw_spectrogram", "plot_event_raw_traces",
                         "export_event_raw_power_trialwise_csv", "export_event_raw_coherence_trialwise_csv",
                         "validate_event_raw_csv"):
                namespace[name] = getattr(raw, name)
            with contextlib.redirect_stdout(io.StringIO()), patch.object(plt, "show"):
                for cell in notebook.cells[6:]:
                    if cell.cell_type == "code":
                        exec(cell.source, namespace)
            for metric, report in namespace["validation"].items():
                self.assertEqual(report["counts"].n_trials.sum(), 8)
                self.assertTrue(report["file_checks"].source_compared.all())
                self.assertEqual(len(namespace["exported_files"][metric]), 2)

    def test_db_spectrogram_values_masking_and_raw_data_preservation(self):
        result = self.calculate()
        result["features"] = ["A"]
        result["tables"]["group_spectrograms"] = pd.DataFrame({
            "feature": "A", "frequency_hz": np.repeat([4., 8.], 4),
            "relative_time_s": np.tile([-1., -.5, 0., .5], 2),
            "mean": [.1, 1., 10., 0., -1., np.nan, np.inf, -np.inf],
        })
        original = copy.deepcopy(result)
        with tempfile.TemporaryDirectory() as tmp:
            before = raw.export_event_raw_trialwise_csv(result, Path(tmp) / "before")
            with patch.object(baseline, "_window_power", side_effect=AssertionError):
                plotted = raw.plot_event_raw_spectrogram(result, power_scale="db")
            after = raw.export_event_raw_trialwise_csv(result, Path(tmp) / "after")
            self.assertEqual(before["a"].read_bytes(), after["a"].read_bytes())
        ax = plotted["axes"][0]
        mesh = ax.collections[0]
        displayed = mesh.get_array().ravel()
        np.testing.assert_allclose(displayed[:3], [-10., 0., 10.])
        np.testing.assert_array_equal(np.ma.getmaskarray(displayed), [False] * 3 + [True] * 5)
        self.assertEqual(mesh.get_clim(), (-10., 10.))
        self.assertEqual(ax.figure.axes[-1].get_ylabel(), "Power (dB re 1 saved-signal power unit)")
        for name, table in original["tables"].items():
            pd.testing.assert_frame_equal(result["tables"][name], table)
        self.assertIs(plotted["tables"], result["tables"])

    def test_db_limits_and_existing_linear_behavior(self):
        result = self.calculate()
        summary = result["tables"]["group_spectrograms"]
        summary["mean"] = np.linspace(.001, .1, len(summary))
        db = raw.plot_event_raw_spectrogram(result, power_scale="db")
        for ax in db["axes"]:
            self.assertEqual(ax.collections[0].get_clim(), (-30., -10.))
        manual = raw.plot_event_raw_spectrogram(result, power_scale="db", vmin=-25, vmax=-5)
        self.assertEqual(manual["axes"][0].collections[0].get_clim(), (-25, -5))
        linear = raw.plot_event_raw_spectrogram(result)
        for feature, ax in zip(result["features"], linear["axes"]):
            expected = summary.loc[summary.feature.eq(feature)].pivot(
                index="frequency_hz", columns="relative_time_s", values="mean")
            np.testing.assert_allclose(ax.collections[0].get_array().ravel(), expected.to_numpy().ravel())
            self.assertEqual(ax.collections[0].get_clim(), (0., .1))
        for values in (1., np.nan):
            summary["mean"] = values
            plotted = raw.plot_event_raw_spectrogram(result, power_scale="db")
            low, high = plotted["axes"][0].collections[0].get_clim()
            self.assertLess(low, high)
        with self.assertRaises(ValueError):
            raw.plot_event_raw_spectrogram(result, power_scale="db", vmin=10, vmax=0)
        with self.assertRaises(ValueError):
            raw.plot_event_raw_spectrogram(result, power_scale="log")
        coherence = self.calculate("coherence")
        with self.assertRaises(ValueError):
            raw.plot_event_raw_spectrogram(coherence, power_scale="db")
        for ax in raw.plot_event_raw_spectrogram(coherence)["axes"]:
            self.assertEqual(ax.collections[0].get_clim(), (0., 1.))

    def test_db_notebook_section_shares_limits_without_recalculation(self):
        root = Path(__file__).resolve().parents[1]
        notebook = json.loads((root / "notebooks/lfp/event_raw_analysis.ipynb").read_text(encoding="utf-8"))
        cell = next(cell for cell in notebook["cells"] if cell["cell_type"] == "code"
                    and "POWER_DB_VMIN =" in "".join(cell["source"]))
        self.assertEqual(cell["outputs"], [])
        self.assertIsNone(cell["execution_count"])
        base = self.calculate()
        results = {key: copy.deepcopy(base) for key in ("selfish_social", "coop_social",
                                                       "selfish_recipients", "coop_recipients")}
        for value, result in zip([.001, .01, .1, 1.], results.values()):
            result["tables"]["group_spectrograms"]["mean"] = value
        namespace = dict(raw_results={"power": results}, pd=pd, np=np, plt=plt,
                         SPECTROGRAM_CMAP="viridis")
        with patch.object(raw, "plot_event_raw_spectrogram", wraps=raw.plot_event_raw_spectrogram) as plot, \
             patch.object(baseline, "_window_power", side_effect=AssertionError), patch.object(plt, "show"):
            namespace["plot_event_raw_spectrogram"] = plot
            exec("".join(cell["source"]), namespace)
        self.assertEqual(plot.call_count, 4)
        for call in plot.call_args_list:
            self.assertEqual(call.kwargs["vmin"], -30.)
            self.assertEqual(call.kwargs["vmax"], 0.)
            self.assertEqual(call.kwargs["power_scale"], "db")


if __name__ == "__main__":
    unittest.main()
