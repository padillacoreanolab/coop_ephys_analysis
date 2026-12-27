"""Four-value power export and notebook validation, without changing calculations."""
import contextlib
import copy
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from test_lfp_baseline import recording, fake_power
from coop_ephys_analysis.lfp import calculate_event_baseline_power, export_event_baseline_trialwise_csv
from types import SimpleNamespace


class PowerExportTests(unittest.TestCase):
    def result(self):
        rec = recording()
        rec.event_dict = {"filtered coop nose poke": rec.event_dict['poke']}
        with patch('coop_ephys_analysis.lfp.baseline._window_power', side_effect=fake_power):
            return calculate_event_baseline_power(SimpleNamespace(recordings=[rec]),
                'filtered coop nose poke', freq_range=(4, 8))

    def notebook(self):
        import nbformat
        path = Path(__file__).resolve().parents[1] / 'notebooks/lfp/event_baseline_analysis.ipynb'
        nb = nbformat.read(path, as_version=4)
        nbformat.validate(nb)
        return nb

    def validate(self, path):
        code = next(c.source for c in self.notebook().cells if 'def inspect_trialwise_csv' in c.source)
        ns = dict(pd=pd, np=np, Path=Path, display=lambda x:None, validation_csv_paths=[path])
        with contextlib.redirect_stdout(io.StringIO()): exec(code, ns)
        return ns

    def test_exact_values_all_types_and_no_mutation(self):
        result = self.result()
        # NaNs in baseline statistics are exported literally, not filled.
        result['tables']['baseline_statistics'].loc[0, 'baseline_sd'] = np.nan
        before = copy.deepcopy(result)
        with tempfile.TemporaryDirectory() as tmp:
            with patch('coop_ephys_analysis.lfp.baseline._window_power', side_effect=AssertionError('Recalculation')):
                path = export_event_baseline_trialwise_csv(result, Path(tmp)/'all.csv')
            frame = pd.read_csv(path, float_precision='round_trip')
            columns = [c for c in frame if c.startswith('freq_')]
            points = result['tables']['trial_power']
            keys = ['trial_id','relative_time_s','region']
            merged = points.merge(result['tables']['baseline_statistics'][['trial_id','region','frequency_hz','baseline_mean','baseline_sd']], on=['trial_id','region','frequency_hz'])
            types = {'raw_power':'power','baseline_mean':'baseline_mean','baseline_sd':'baseline_sd','zscore':'zscore'}
            self.assertEqual(set(frame.value_type), set(types))
            for kind, column in types.items():
                expected = merged.pivot(index=keys, columns='frequency_hz', values=column).sort_index()
                actual = frame.loc[frame.value_type.eq(kind)].rename(columns={'feature':'region'}).set_index(keys)[columns].sort_index()
                np.testing.assert_array_equal(actual.to_numpy(), expected.to_numpy())
            self.assertEqual(len(frame), 4 * len(points) // len(columns))
        for name, table in before['tables'].items():
            pd.testing.assert_frame_equal(result['tables'][name], table, check_exact=True)
        self.assertEqual(result['settings'], before['settings'])

    def test_validation_counts_nan_trials_and_export_preview(self):
        result = self.result()
        points = result['tables']['trial_power']
        points.loc[points.event_index.eq(0) & points.region.eq('BLA'), 'zscore'] = np.nan
        points.loc[points.event_index.eq(1), 'zscore'] = np.nan
        with tempfile.TemporaryDirectory() as tmp:
            ns = dict(pd=pd,np=np,Path=Path,display=lambda x:None,baseline_results={'coop':result},
                OUTPUT_DIR=Path(tmp),EXPORT_CSV=True,OVERWRITE_EXPORTS=False,DAY=8,
                PAIRING_DICT={'a':'b'},SAVE_FIGURES=False,
                export_event_baseline_trialwise_csv=export_event_baseline_trialwise_csv)
            nb = self.notebook()
            with contextlib.redirect_stdout(io.StringIO()):
                for i in [19,21,22]: exec(nb.cells[i].source,ns)
            self.assertEqual(set(ns['preview'].value_type), {'raw_power','baseline_mean','baseline_sd','zscore'})
            summary = ns['validation_summary'].query("choice == 'coop'").iloc[0]
            self.assertEqual(summary.nose_pokes, 2)
            self.assertEqual(summary.partial_nan_trials, 1)
            self.assertEqual(summary.all_nan_trials, 1)
            np.testing.assert_array_equal(ns['nan_nose_pokes'].alignment_time_s, [8.0003,18.0003])
            self.assertTrue(ns['validation_file_checks'].zscore_reconstruction_passed.all())

    def test_validation_rejects_corrupt_exports(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = export_event_baseline_trialwise_csv(self.result(), Path(tmp)/'all.csv')
            original = pd.read_csv(path, float_precision='round_trip')
            frequency = next(c for c in original if c.startswith('freq_'))
            self.validate(path)
            bad_z = original.copy();bad_z.loc[bad_z.value_type.eq('zscore'),frequency] += 1
            missing_type = original.loc[~original.value_type.eq('baseline_sd')]
            missing_row = original.iloc[1:]
            duplicate = pd.concat([original,original.iloc[:1]])
            legacy = original.drop(columns='value_type')
            inconsistent = original.copy();inconsistent.loc[0,'alignment_time_s'] += 1
            infinite = original.copy();infinite.loc[0,frequency] = np.inf
            zero_sd = original.copy();zero_sd.loc[zero_sd.value_type.eq('baseline_sd'),frequency] = 0
            for frame in [bad_z,missing_type,missing_row,duplicate,legacy,inconsistent,infinite,zero_sd]:
                frame.to_csv(path,index=False)
                with self.assertRaises(ValueError):self.validate(path)

    def test_missing_or_duplicate_statistics_rejected(self):
        for duplicate in [False,True]:
            result = self.result()
            stats = result['tables']['baseline_statistics']
            result['tables']['baseline_statistics'] = pd.concat([stats,stats.iloc[:1]]) if duplicate else stats.iloc[1:]
            with tempfile.TemporaryDirectory() as tmp:
                with self.assertRaises(ValueError):
                    export_event_baseline_trialwise_csv(result,Path(tmp)/'bad.csv')
                self.assertFalse((Path(tmp)/'bad.csv').exists())


if __name__ == '__main__':unittest.main()
