"""Numerical regression checks for causal fitting and independent evaluation."""
import unittest
from dataclasses import replace
import numpy as np
from synthetic_crosstalk import Config, generate_pairs, make_target_test_sample
from make_paper_figures import (lag_statistics, select_filter, predict,
    checked_splits, evaluation_mask, reconstruction_metrics, template_amplitude)


class PerformanceChecks(unittest.TestCase):
    def test_causal_design_and_exact_recovery(self):
        rng = np.random.default_rng(42)
        u = rng.normal(size=(30, 80))
        h = np.array([.1, 0, -.2, .5, .15, -.05, .01])
        v = predict(u, h)
        mask = np.arange(80) >= 6
        a, b, _, _ = lag_statistics(u, v, 7, mask, batch_size=4)
        x = np.array([u[e, n-np.arange(7)] for e in range(30) for n in range(6,80)])
        np.testing.assert_allclose(a, x.T@x, atol=1e-10)
        np.testing.assert_allclose(b, x.T@v[:,mask].ravel(), atol=1e-10)
        fit = select_filter(u,v,np.arange(18),np.arange(18,24),mask,[3,7],[0,1e-3])
        self.assertEqual(fit['length'],7)
        np.testing.assert_allclose(fit['coefficients'],h,atol=2e-14)
        np.testing.assert_allclose(predict(u[24:],fit['coefficients'])[:,mask],v[24:,mask],atol=1e-13)

    def test_test_events_cannot_change_filter_selection(self):
        rng=np.random.default_rng(12)
        u=rng.normal(size=(30,80)); v=predict(u,[.2,-.1,.3])+rng.normal(0,.1,u.shape)
        tr,va=np.arange(18),np.arange(18,24); mask=np.arange(80)>=6
        fit1=select_filter(u,v,tr,va,mask,[3,7],[0,.01])
        u[24:]=1e6; v[24:]=-1e9
        fit2=select_filter(u,v,tr,va,mask,[3,7],[0,.01])
        np.testing.assert_array_equal(fit1['coefficients'],fit2['coefficients'])
        self.assertEqual(fit1['candidates'],fit2['candidates'])

    def test_truth_and_same_noise_reference(self):
        d=generate_pairs(replace(Config(),n_events=20))
        _,_,te=checked_splits(d); mask=evaluation_mask(d,201)
        pred=predict(d['source'][te],d['kernel_true'])
        metrics,residual,_=reconstruction_metrics(d,te,pred,mask,200)
        self.assertLess(metrics['ideal_identity_max_error'],1e-12)
        np.testing.assert_allclose(residual[:,mask],-predict(d['source_noise'][te],d['kernel_true'])[:,mask],atol=1e-12)
        zero,_,_=reconstruction_metrics(d,te,np.zeros_like(pred),mask,200)
        self.assertAlmostEqual(zero['nrmse'],1)
        perfect,_,_=reconstruction_metrics(d,te,d['crosstalk_true'][te],mask,200)
        self.assertEqual(perfect['nrmse'],0)

    def test_injected_target_amplitude_and_identity(self):
        d=generate_pairs(replace(Config(),n_events=20))
        _,_,te=checked_splits(d); mask=evaluation_mask(d,201)
        s=make_target_test_sample(d,te,peak_offset_us=.1,seed=11)
        np.testing.assert_array_equal(s['source'],d['source'][te])
        pred=predict(s['source'],d['kernel_true'])
        np.testing.assert_allclose(s['target']-pred-s['target_ideal'],d['crosstalk_true'][te]-pred,atol=1e-12)
        amplitude=template_amplitude(s['target_physical']+17.3,s['target_template'],s['time_us'],s['target_peak_us'],mask)
        np.testing.assert_allclose(amplitude,s['target_amplitude'],rtol=1e-13)
        other=make_target_test_sample(d,te,peak_offset_us=.4,seed=11)
        np.testing.assert_array_equal(other['target_amplitude'],s['target_amplitude'])

    def test_overlap_rejected_and_null_nrmse_undefined(self):
        d=generate_pairs(replace(Config(),n_events=20,strength=0))
        _,_,te=checked_splits(d); mask=evaluation_mask(d,201)
        m,_,_=reconstruction_metrics(d,te,np.zeros_like(d['source'][te]),mask,200)
        self.assertIsNone(m['nrmse'])
        self.assertEqual(m['residual_rms'],0)
        d['test_index'][0]=d['train_index'][0]
        with self.assertRaises(ValueError):checked_splits(d)


if __name__=='__main__':unittest.main(verbosity=2)
