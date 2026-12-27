"""Trialwise coherence, aggregation, plots, CSV and notebook regressions."""
import contextlib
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
from coop_ephys_analysis.lfp import (
    calculate_event_baseline_coherence as calculate,
    export_event_baseline_coherence_trialwise_csv as export,
    plot_baselined_event_average_coherence_spectrogram as spectrogram,
    plot_baselined_event_average_coherence_traces as traces,
)
from coop_ephys_analysis.lfp.baseline import _window_coherence, _coherence_summary_tables


def recording(name="a"):
    return SimpleNamespace(name=name, subject="1-2", condition="social",
        resample_rate=100, timewindow=1., timestep=.5, halfbandwidth=2,
        brain_region_dict={"A": 0, "B": 1, "C": 2},
        rms_traces=np.random.default_rng(123).normal(size=(3000, 3)),
        event_dict={"poke": [[8000.3, 8500.3], [18000.3, 18500.3]]})


def fake_coherence(rec, starts, n_samples, indices, tapers, pairs):
    sec = starts / rec.resample_rate
    # Different baseline scales per event; exact linear z-scores are identical.
    anchor = np.where(sec < 12, 8., 18.)
    scale = np.where(sec < 12, .01, .02)
    values = .1 + scale * (sec - anchor + 5)
    out = np.broadcast_to(values[:, None, None], (len(starts), 50, len(pairs))).copy()
    bounds = (starts >= 0) & (starts + n_samples <= len(rec.rms_traces))
    out[~bounds] = np.nan
    return out, np.arange(50.), bounds


class CoherenceBaselineTests(unittest.TestCase):
    def tearDown(self):
        plt.close("all")

    def calc(self, rec=None, **kwargs):
        kwargs.setdefault("freq_range", (4, 8))
        kwargs.setdefault("pre_window", 1.)
        kwargs.setdefault("event_len", 1.)
        return calculate(SimpleNamespace(recordings=[rec or recording()]), "poke", **kwargs)

    @patch("coop_ephys_analysis.lfp.baseline._window_coherence", side_effect=fake_coherence)
    def test_exact_trialwise_normalization_and_timing(self, _):
        result = self.calc()
        stats = result["tables"]["baseline_statistics"]
        np.testing.assert_allclose(stats.loc[stats.event_index == 0, "baseline_mean"], .125)
        np.testing.assert_allclose(stats.loc[stats.event_index == 0, "baseline_sd"], .005)
        np.testing.assert_allclose(stats.loc[stats.event_index == 1, "baseline_sd"], .01)
        points = result["tables"]["trial_coherence"]
        np.testing.assert_allclose(points.loc[points.relative_time_s == 0, "zscore"], 4.)
        self.assertEqual(len(result["regions"]), 3)
        self.assertTrue((stats.n_baseline_estimates == 3).all())
        self.assertEqual(result["settings"]["expectation_type"], "tapers")
        baseline = result["tables"]["baseline_samples"]
        np.testing.assert_allclose(sorted(baseline.relative_time_s.unique()), [-2.5, -2, -1.5])
        self.assertEqual(result["event_counts"], {"a": 2})
        with self.assertRaises(ValueError):
            self.calc(baseline_window=(-2, -1))

    def test_invalid_sd_missing_baseline_and_bounds(self):
        for failure in ("constant", "missing"):
            def fake(*args):
                out, freq, bounds = fake_coherence(*args)
                if failure == "constant": out[:] = .2
                else: out[0, :, 0] = np.nan
                return out, freq, bounds
            with patch("coop_ephys_analysis.lfp.baseline._window_coherence", side_effect=fake):
                result = self.calc()
            points = result["tables"]["trial_coherence"]
            if failure == "constant": self.assertTrue(points.zscore.isna().all())
            else:
                self.assertTrue(points.loc[points.region == result["regions"][0], "zscore"].isna().all())
                self.assertTrue(points.loc[points.region == result["regions"][1], "zscore"].notna().all())
        rec = recording(); rec.event_dict = {"poke": [[2000, 2500]]}
        result = self.calc(rec)
        self.assertTrue(result["tables"]["trial_coherence"].zscore.isna().all())
        self.assertEqual(result["event_counts"]["a"], 0)

    def test_real_estimator_pair_artifacts_and_phase_reversal(self):
        from spectral_connectivity import Multitaper
        rec = recording()
        tapers = Multitaper(np.zeros((100, 1)), sampling_frequency=100,
                           time_window_duration=1, time_halfbandwidth_product=2).tapers
        rng = np.random.default_rng(42)
        signal = rng.normal(size=100)
        rec.rms_traces[500:600, 0] = signal
        rec.rms_traces[500:600, 1] = signal
        rec.rms_traces[700:800, 0] = signal
        rec.rms_traces[700:800, 1] = -signal
        values, _, _ = _window_coherence(rec, np.array([500, 700]), 100, [0, 1, 2], tapers, [(0, 1), (0, 2), (1, 2)])
        np.testing.assert_allclose(values[:, :, 0], 1., atol=1e-12)
        self.assertGreater(np.nanmean(values[:, :, 1]), 0.)
        self.assertLess(np.nanmean(values[:, :, 1]), .8)
        rec.rms_traces[510, 0] = np.nan
        values, _, _ = _window_coherence(rec, np.array([500]), 100, [0, 1, 2], tapers, [(0, 1), (0, 2), (1, 2)])
        self.assertTrue(np.isnan(values[:, :, :2]).all())
        self.assertTrue(np.isfinite(values[:, :, 2]).all())
        rec.rms_traces[500:600, 0] = 0.
        values, _, _ = _window_coherence(rec, np.array([500]), 100, [0, 1, 2], tapers, [(0, 1)])
        self.assertTrue(np.isnan(values).all())
        with self.assertRaises(ValueError):
            _window_coherence(rec, np.array([500]), 100, [0, 1], tapers[:, :1], [(0, 1)])

    def test_pair_validation(self):
        for pairs in ([('A', 'A')], [('A', 'D')], [('A', 'B'), ('B', 'A')], []):
            with self.assertRaises(ValueError): self.calc(region_pairs=pairs)
        result = self.calc(region_pairs=[('C', 'A')])
        self.assertEqual(result["settings"]["region_pairs"], [['A', 'C']])

    def test_recording_weighting_frequency_order_and_sem(self):
        rows = []
        for rec, trial, freq, value in [('a', 0, 4., 0.), ('a', 1, 4., 2.),
                                      ('a', 0, 8., 4.), ('a', 1, 8., np.nan),
                                      ('b', 0, 4., 5.), ('b', 0, 8., 7.)]:
            rows.append(dict(recording=rec, subject=rec, condition='social', event='poke',
                trial_id=f'{rec}{trial}', event_index=trial, event_onset_s=8.,
                region='pair', frequency_hz=freq, relative_time_s=0., coherence=.5, zscore=value))
        tables = _coherence_summary_tables(pd.DataFrame(rows))
        # Recording a: mean of frequency means (1 + 4)/2, NOT mean trial-band scores.
        np.testing.assert_allclose(tables['recording_traces'].mean_z, [2.5, 6.])
        np.testing.assert_allclose(tables['group_traces'].mean_z, [4.25])
        np.testing.assert_allclose(tables['group_traces'].sem_z, [1.75])

    @patch("coop_ephys_analysis.lfp.baseline._window_coherence", side_effect=fake_coherence)
    def test_plots_csv_and_notebook_validation(self, mock):
        result = self.calc()
        calls = mock.call_count
        sp = spectrogram(result, cmap='PuOr', color_limit=4)
        tr = traces(result, comparison_result=result, labels=['one', 'two'])
        self.assertEqual(mock.call_count, calls)
        self.assertIn('Coherence', sp['axes'][0].figure.axes[-1].get_ylabel())
        self.assertIn('coherence', tr['axes'][0].get_ylabel())
        self.assertTrue(tr['lines'][0]['traces'].sem_z.isna().all())
        with self.assertRaises(ValueError): spectrogram({**result, 'kind':'event_baseline_power'})
        with tempfile.TemporaryDirectory() as directory:
            files = export({'test': result}, directory, split_by_recording=True, pairing_dict={'1-2':'1-3'})
            frame = pd.read_csv(files['a'])
            self.assertEqual(set(frame.value_type), {'raw_coherence','baseline_mean','baseline_sd','zscore'})
            self.assertEqual(set(frame.metric), {'coherence'})
            self.assertEqual(len(frame), len(result['tables']['trial_coherence']) / 5 * 4)
            notebook = json.loads((Path(__file__).resolve().parents[1] / 'notebooks/lfp/event_coherence_baseline_analysis.ipynb').read_text(encoding='utf-8'))
            ns = {'pd':pd, 'np':np, 'Path':Path, 'display':lambda x:None, 'validation_csv_paths':list(files.values())}
            cell = next(c for c in notebook['cells'] if 'def inspect_trialwise_csv' in ''.join(c['source']))
            with contextlib.redirect_stdout(io.StringIO()): exec(''.join(cell['source']), ns)
            self.assertEqual(ns['validation_summary'].nose_pokes.sum(), 2)
            self.assertEqual(len(ns['validation_pair_trials']), 6)
            # Corrupted finite z-scores must fail reconstruction.
            frequency = next(c for c in frame if c.startswith('freq_'))
            frame.loc[frame.value_type.eq('zscore'), frequency] += 1
            frame.to_csv(files['a'], index=False)
            with self.assertRaisesRegex(ValueError, 'reconstruction'): ns['inspect_trialwise_csv'](files['a'])


    def test_small_positive_sd_not_floored_and_all_nan_export(self):
        def tiny(*args):
            values, freq, bounds = fake_coherence(*args)
            return .2 + values * 1e-10, freq, bounds
        with patch("coop_ephys_analysis.lfp.baseline._window_coherence", side_effect=tiny):
            result = self.calc()
        sd = result['tables']['baseline_statistics'].baseline_sd
        self.assertTrue(((sd > 0) & (sd < 1e-10)).all())
        self.assertTrue(result['tables']['trial_coherence'].zscore.notna().all())
        rec = recording(); rec.rms_traces[:, 0] = np.nan
        result = self.calc(rec)
        with tempfile.TemporaryDirectory() as tmp:
            files = export({'test':result}, tmp, split_by_recording=True)
            frame = pd.read_csv(files['a'])
            cols = [c for c in frame if c.startswith('freq_')]
            bad = frame.region_1.eq('A') & frame.value_type.eq('zscore')
            self.assertTrue(frame.loc[bad, cols].isna().all().all())
            self.assertEqual(len(frame.loc[bad]), 16)

    @patch("coop_ephys_analysis.lfp.baseline._window_coherence", side_effect=fake_coherence)
    def test_notebook_synthetic_workflow(self, _):
        from datetime import datetime, timezone
        import re
        import nbformat
        from IPython.core.inputtransformer2 import TransformerManager
        from coop_ephys_analysis.lfp import (
            calculate_event_baseline_coherence,
            export_event_baseline_coherence_trialwise_csv,
            plot_baselined_event_average_coherence_spectrogram,
            plot_baselined_event_average_coherence_traces,
        )
        path = Path(__file__).resolve().parents[1] / 'notebooks/lfp/event_coherence_baseline_analysis.ipynb'
        notebook = nbformat.read(path, as_version=4); nbformat.validate(notebook)
        for cell in notebook.cells:
            if cell.cell_type == 'code':
                self.assertEqual(cell.outputs, []); self.assertIsNone(cell.execution_count)
                compile(TransformerManager().transform_cell(cell.source), '<notebook>', 'exec')
        SELFISH_EVENT = 'filtered selfish nose poke'; COOP_EVENT = 'filtered coop nose poke'
        recs = [recording('a'), recording('b')]; recs[1].subject = '1-3'
        for rec in recs:
            rec.event_dict = {SELFISH_EVENT: rec.event_dict['poke'], COOP_EVENT: rec.event_dict['poke']}
        collection = SimpleNamespace(recordings=recs)
        condition_dict = {'subject with recipient':['a'], 'recipient':['b']}
        with tempfile.TemporaryDirectory() as tmp:
            REPO_ROOT = Path(tmp); DAY = 8
            collection_path = REPO_ROOT / 'collection.json'; behavior_path = REPO_ROOT / 'events.pkl'
            ns = dict(locals());ns.update(pd=pd,np=np,Path=Path,plt=plt,display=lambda x:None)
            with contextlib.redirect_stdout(io.StringIO()):
                for index in [9,11,13,15,17,19,21,22,24]:exec(notebook.cells[index].source,ns)
            self.assertEqual(len(ns['exported_files']),2)
            self.assertEqual(ns['validation_summary'].nose_pokes.sum(),8)
            self.assertTrue(ns['validation_file_checks'].zscore_reconstruction_passed.all())


if __name__ == '__main__': unittest.main()
