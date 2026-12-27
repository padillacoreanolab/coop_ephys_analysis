"""Independent dB normalization and full synthetic notebook checks."""
import contextlib
import copy
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from test_lfp_baseline import recording, fake_power
from coop_ephys_analysis.lfp import (
    calculate_event_baseline_power_db as calculate,
    plot_baselined_event_average_spectrogram_db as spectrogram,
    plot_baselined_event_average_traces_db as traces,
    export_event_baseline_power_db_trialwise_csv as export,
)
from coop_ephys_analysis.lfp.baseline import _power_db, _db_summary_tables


class PowerDBTests(unittest.TestCase):
    def tearDown(self):plt.close('all')

    def calc(self,rec=None,**kwargs):
        kwargs.setdefault('freq_range',(4,8))
        return calculate(SimpleNamespace(recordings=[rec or recording()]),'poke',**kwargs)

    def test_known_ratios_and_invalid_values(self):
        np.testing.assert_allclose(_power_db([1,2,.5],1),[0,3.01029995664,-3.01029995664])
        self.assertTrue(np.isnan(_power_db([0,-1,np.nan,np.inf],1)).all())
        self.assertTrue(np.isnan(_power_db(1,[0,-1,np.nan,np.inf])).all())
        self.assertAlmostEqual(float(_power_db(1e300,1e-300)),6000.)

    @patch('coop_ephys_analysis.lfp.baseline._window_power',side_effect=fake_power)
    def test_single_window_and_independent_trial_baselines(self,_):
        result=self.calc()
        stats=result['tables']['baseline_statistics']
        self.assertNotIn('baseline_sd',stats)
        self.assertNotIn('baseline_ddof',result['settings'])
        self.assertTrue(stats.n_baseline_estimates.eq(1).all())
        np.testing.assert_allclose(stats.loc[stats.event_index.eq(0),'baseline_mean'],8.)
        np.testing.assert_allclose(stats.loc[stats.event_index.eq(1),'baseline_mean'],180.)
        points=result['tables']['trial_power']
        onset=points.loc[points.relative_time_s.eq(0)]
        np.testing.assert_allclose(onset.loc[onset.event_index.eq(0),'db'],10*np.log10(9.5/8))
        np.testing.assert_allclose(onset.loc[onset.event_index.eq(1),'db'],10*np.log10(195/180))
        self.assertEqual(result['event_counts'],{'a':2})
        baseline=result['tables']['baseline_samples']
        np.testing.assert_allclose(baseline.relative_time_s,-1.5)
        with self.assertRaises(ValueError):self.calc(baseline_window=(-1.5,-1))
        with self.assertRaises(ValueError):self.calc(min_baseline_estimates=0)

    @patch('coop_ephys_analysis.lfp.baseline._window_power',side_effect=fake_power)
    def test_longer_baseline_uses_linear_mean(self,_):
        result=self.calc(baseline_window=(-3,-1),min_baseline_estimates=3)
        stats=result['tables']['baseline_statistics']
        np.testing.assert_allclose(stats.loc[stats.event_index.eq(0),'baseline_mean'],7.5)
        np.testing.assert_allclose(result['tables']['trial_power'].query('event_index==0 and relative_time_s==0').db,10*np.log10(9.5/7.5))

    def test_missing_zero_baseline_and_boundaries(self):
        for failure in ['missing','zero']:
            def bad(*args):
                arr,freq,bounds=fake_power(*args)
                # Baseline starts exactly two seconds before each event anchor.
                starts=args[1]/args[0].resample_rate
                arr[np.isclose(starts,6)|np.isclose(starts,16),:,0]=np.nan if failure=='missing' else 0.
                return arr,freq,bounds
            with patch('coop_ephys_analysis.lfp.baseline._window_power',side_effect=bad):result=self.calc()
            points=result['tables']['trial_power']
            self.assertTrue(points.loc[points.region.eq('mPFC'),'db'].isna().all())
            self.assertTrue(points.loc[points.region.eq('BLA'),'db'].notna().all())
        rec=recording(events={'poke':[[1000,1100]]})
        result=self.calc(rec)
        self.assertEqual(result['event_counts']['a'],0)
        self.assertTrue(result['tables']['trial_power'].db.isna().all())
        rec=recording();rec.rms_traces[610,0]=np.nan
        result=self.calc(rec)
        points=result['tables']['trial_power']
        self.assertTrue(points.query("event_index==0 and region=='mPFC'").db.isna().all())
        self.assertTrue(points.query("event_index==0 and region=='BLA'").db.notna().any())

    def test_band_ratio_recording_weights_sem_and_missingness(self):
        points=[];baseline=[]
        for rec,trial,event_values in [('a',0,[2.,9.]),('a',1,[2.,9.]),('b',0,[4.,18.])]:
            for freq,base,power in zip([4.,8.],[1.,9.],event_values):
                ident=dict(recording=rec,subject=rec,condition='social',event='poke',trial_id=f'{rec}{trial}',event_index=trial,event_onset_s=8.,region='A')
                points.append(dict(ident,frequency_hz=freq,relative_time_s=0.,power=power,db=float(_power_db(power,base))))
                baseline.append(dict(trial_id=ident['trial_id'],region='A',frequency_hz=freq,baseline_mean=base))
        points=pd.DataFrame(points);baseline=pd.DataFrame(baseline)
        tables=_db_summary_tables(points,baseline)
        a=10*np.log10(11/10);b=10*np.log10(22/10)
        np.testing.assert_allclose(tables['trial_traces'].mean_db,[a,a,b])
        np.testing.assert_allclose(tables['group_traces'].mean_db,[(a+b)/2])
        np.testing.assert_allclose(tables['group_traces'].sem_db,[(b-a)/2])
        self.assertNotAlmostEqual(a,float(points.query("trial_id=='a0'").db.mean()))
        points.loc[0,'db']=np.nan
        tables=_db_summary_tables(points,baseline)
        self.assertTrue(np.isnan(tables['trial_traces'].mean_db.iloc[0]))

    @patch('coop_ephys_analysis.lfp.baseline._window_power',side_effect=fake_power)
    def test_reuse_and_csv_exact_values(self,mock):
        result=self.calc();before=copy.deepcopy(result);calls=mock.call_count
        sp=spectrogram(result,color_limit=6);tr=traces(result,comparison_result=result,labels=['a','b'])
        self.assertEqual(mock.call_count,calls)
        self.assertIn('dB',sp['axes'][0].figure.axes[-1].get_ylabel())
        self.assertIn('dB',tr['axes'][0].get_ylabel())
        with tempfile.TemporaryDirectory() as tmp:
            files=export({'test':result},tmp,split_by_recording=True)
            frame=pd.read_csv(files['a'],float_precision='round_trip')
            self.assertEqual(set(frame.value_type),{'raw_power','baseline_mean','db'})
            self.assertNotIn('baseline_sd',frame)
            columns=[c for c in frame if c.startswith('freq_')]
            points=result['tables']['trial_power'].merge(result['tables']['baseline_statistics'][['trial_id','region','frequency_hz','baseline_mean']],on=['trial_id','region','frequency_hz'])
            keys=['trial_id','relative_time_s','region']
            for kind,col in [('raw_power','power'),('baseline_mean','baseline_mean'),('db','db')]:
                expected=points.pivot(index=keys,columns='frequency_hz',values=col).sort_index()
                actual=frame.loc[frame.value_type.eq(kind)].rename(columns={'feature':'region'}).set_index(keys).sort_index()
                np.testing.assert_array_equal(actual[columns].to_numpy(),expected.to_numpy())
                bands=result['tables']['trial_traces'].set_index(keys).sort_index().mean_db
                np.testing.assert_array_equal(actual.band_db,bands)
            with self.assertRaises(FileExistsError):export(result,tmp,split_by_recording=True)
        for name,table in before['tables'].items():pd.testing.assert_frame_equal(result['tables'][name],table)
        with self.assertRaises(ValueError):spectrogram({**result,'kind':'event_baseline_power'})

    @patch('coop_ephys_analysis.lfp.baseline._window_power',side_effect=fake_power)
    def test_notebook_pipeline_and_corrupt_csv_detection(self,_):
        import nbformat,re
        from datetime import datetime,timezone
        from IPython.core.inputtransformer2 import TransformerManager
        from coop_ephys_analysis.lfp import (calculate_event_baseline_power_db,
            plot_baselined_event_average_spectrogram_db,plot_baselined_event_average_traces_db,
            export_event_baseline_power_db_trialwise_csv)
        nb=nbformat.read(Path(__file__).resolve().parents[1]/'notebooks/lfp/event_baseline_power_db_analysis.ipynb',as_version=4)
        nbformat.validate(nb)
        for c in nb.cells:
            if c.cell_type=='code':
                self.assertEqual(c.outputs,[]);self.assertIsNone(c.execution_count)
                compile(TransformerManager().transform_cell(c.source),'<db notebook>','exec')
        SELFISH_EVENT='filtered selfish nose poke';COOP_EVENT='filtered coop nose poke'
        recs=[recording('a'),recording('b')];recs[0].subject='1-2';recs[1].subject='1-3'
        for rec in recs:rec.event_dict={SELFISH_EVENT:rec.event_dict['poke'],COOP_EVENT:rec.event_dict['poke']}
        collection=SimpleNamespace(recordings=recs)
        condition_dict={'subject with recipient':['a'],'recipient':['b']}
        with tempfile.TemporaryDirectory() as tmp:
            REPO_ROOT=Path(tmp);DAY=1;collection_path=REPO_ROOT/'collection.json';behavior_path=REPO_ROOT/'events.pkl'
            ns=dict(locals());ns.update(pd=pd,np=np,plt=plt,Path=Path,display=lambda x:None)
            with contextlib.redirect_stdout(io.StringIO()),patch.object(plt,'show'):
                for i in [9,11,13,15,17,19,21,22,24]:exec(nb.cells[i].source,ns)
            self.assertEqual(ns['validation_summary'].nose_pokes.sum(),8)
            self.assertTrue(ns['validation_file_checks'].band_db_reconstruction_passed.all())
            path=next(iter(ns['exported_files'].values()));frame=pd.read_csv(path,float_precision='round_trip')
            cols=[c for c in frame if c.startswith('freq_')]
            # A failed normalization can retain raw data; complete bands must be NaN too.
            frame.loc[frame.trial_number.eq(1)&frame.value_type.eq('db'),cols]=np.nan
            frame.loc[frame.trial_number.eq(1),'band_db']=np.nan
            frame.to_csv(path,index=False)
            trials,checks=ns['inspect_trialwise_csv'](path)
            self.assertEqual(trials.all_nan.sum(),2)
            original=frame.copy()
            for corruption in ['db','band','duplicate','missing']:
                frame=original.copy()
                if corruption=='db':frame.loc[frame.trial_number.eq(2)&frame.value_type.eq('db'),cols[0]]+=1
                if corruption=='band':frame.loc[frame.trial_number.eq(2),'band_db']+=1
                if corruption=='duplicate':frame=pd.concat([frame,frame.iloc[:1]])
                if corruption=='missing':frame=frame.iloc[1:]
                frame.to_csv(path,index=False)
                with self.assertRaises(ValueError):ns['inspect_trialwise_csv'](path)


if __name__=='__main__':unittest.main()
