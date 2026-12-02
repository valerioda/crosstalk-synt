"""Fit, validate and evaluate cross-talk corrections; produce paper figures.

    python synthetic_crosstalk.py --case all --out examples
    python make_paper_figures.py --input examples --out figures

Only measured training/validation pairs enter model selection. Injected truth
is used after selection, for test metrics and controlled target-pulse tests.
Requires NumPy, SciPy and Matplotlib. All times are in microseconds.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import platform

import numpy as np
import scipy
from scipy.linalg import eigh
from scipy.signal import lfilter
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from matplotlib.backends.backend_pdf import PdfPages
from numpy.lib.stride_tricks import sliding_window_view

from synthetic_crosstalk import PRESETS, TITLES, make_target_test_sample, plot_pair

PRIMARY = ('bipolar', 'negative', 'weak_bipolar')
SHORT = {'bipolar': 'Bipolar', 'negative': 'Negative delayed',
         'weak_bipolar': 'Weak reversed bipolar'}
BLUE, RED, GREEN = '#277da8', '#c53e43', '#318660'


def checked_splits(data):
    """Reject overlap, missing/duplicated/out-of-range indices and empty sets."""
    n = len(data['source'])
    result = []
    for key in ('train_index', 'val_index', 'test_index'):
        raw = np.asarray(data[key])
        if raw.ndim != 1 or raw.size == 0 or raw.dtype.kind not in 'iu':
            raise ValueError(f'{key} must be a nonempty integer vector')
        result.append(raw.astype(int))
    merged = np.concatenate(result)
    if len(merged) != n or not np.array_equal(np.sort(merged), np.arange(n)):
        raise ValueError('Splits must be disjoint and partition every event exactly once')
    return tuple(result)


def evaluation_mask(data, max_length, window_us=None):
    time = np.asarray(data['time_us'])
    mask = np.asarray(data.get('valid_mask', np.ones(time.size, dtype=bool)), dtype=bool).copy()
    if mask.shape != time.shape:
        raise ValueError('valid_mask and time_us must have the same shape')
    mask[:max_length - 1] = False
    if window_us is not None:
        if window_us[0] >= window_us[1]:
            raise ValueError('Evaluation window must have increasing endpoints')
        mask &= (time >= window_us[0]) & (time <= window_us[1])
    if np.count_nonzero(mask) < 2:
        raise ValueError('No usable evaluation window remains')
    return mask


def lag_statistics(source, target, length, mask, batch_size=24):
    """Accumulate X.T X and X.T y with X[n,k] = u[n-k], k=0..L-1.

    Every coefficient uses exactly the same target rows. This differs from
    sums that truncate different correlation lags at different record edges.
    The largest candidate length defines common rows for all candidates.
    """
    source, target = np.asarray(source, float), np.asarray(target, float)
    if source.ndim != 2 or source.shape != target.shape:
        raise ValueError('Source and target must be equal-shape event/sample matrices')
    if not 1 <= length <= source.shape[1] or np.any(mask[:length - 1]):
        raise ValueError('Invalid lag length or incomplete source history')
    if not np.all(np.isfinite(source)) or not np.all(np.isfinite(target)):
        raise ValueError('Waveforms must be finite')
    gram, rhs, yy = np.zeros((length, length)), np.zeros(length), 0.0
    for start in range(0, len(source), batch_size):
        u, v = source[start:start + batch_size], target[start:start + batch_size]
        windows = sliding_window_view(u, length, axis=1)[:, :, ::-1]
        x = np.ascontiguousarray(windows[:, mask[length - 1:], :]).reshape(-1, length)
        y = np.ascontiguousarray(v[:, mask]).ravel()
        gram += x.T @ x
        rhs += x.T @ y
        yy += float(y @ y)
    return gram, rhs, yy, len(source) * int(mask.sum())


def _solutions(gram, rhs, ridges):
    eigenvalues, vectors = eigh(gram, check_finite=False)
    eigenvalues = np.maximum(eigenvalues, 0.0)
    scale = float(np.trace(gram) / len(rhs))
    projection = vectors.T @ rhs
    for ridge in ridges:
        denominator = eigenvalues + ridge * scale
        threshold = max(float(eigenvalues[-1]), 1.0) * 1e-12
        weights = np.divide(projection, denominator, out=np.zeros_like(projection),
                            where=denominator > threshold)
        yield ridge, vectors @ weights


def select_filter(source, target, train, validation, mask, lengths, ridges):
    """Select length/ridge by measured validation MSE; no truth arguments.

    Objective: ||Xh-y||^2 + lambda * trace(X.T X)/L * ||h||^2.
    Coefficients remain fitted on training only (no train+validation refit).
    A zero correction is also a candidate, useful for the uncoupled control.
    """
    lengths = sorted(set(map(int, lengths)))
    ridges = sorted(set(map(float, ridges)))
    if not lengths or lengths[0] < 1 or lengths[-1] >= source.shape[1]:
        raise ValueError('Candidate lengths must lie between 1 and n_samples-1')
    if not ridges or not np.all(np.isfinite(ridges)) or ridges[0] < 0:
        raise ValueError('Ridge values must be finite and nonnegative')
    a, b, _, _ = lag_statistics(source[train], target[train], lengths[-1], mask)
    av, bv, yy, count = lag_statistics(source[validation], target[validation], lengths[-1], mask)
    best = dict(length=0, ridge=None, validation_mse=yy / count,
                coefficients=np.zeros(1))
    candidates = [dict(length=0, ridge=None, validation_mse=yy / count)]
    for length in lengths:
        for ridge, h in _solutions(a[:length, :length], b[:length], ridges):
            mse = float((yy - 2 * h @ bv[:length] + h @ av[:length, :length] @ h) / count)
            row = dict(length=length, ridge=ridge, validation_mse=mse)
            candidates.append(row)
            if mse < best['validation_mse'] - 1e-12 * max(1.0, best['validation_mse']):
                best = dict(**row, coefficients=h.copy())
    best['candidates'] = candidates
    return best


def xt_filter(source_signals, target_signals, length=50, ridge=1e-6):
    """Compatibility entry point: fit only the waveform pairs supplied here.

    For an independent evaluation use select_filter with disjoint indices.
    ridge is dimensionless and scaled by trace(X.T X)/length.
    """
    mask = np.arange(source_signals.shape[1]) >= length - 1
    a, b, _, _ = lag_statistics(source_signals, target_signals, length, mask)
    return next(_solutions(a, b, [ridge]))[1]


def predict(source, coefficients):
    """Causal full convolution cropped to the input length, without wraparound."""
    return lfilter(np.asarray(coefficients), [1.0], np.asarray(source), axis=-1)


def ratio_ci(numerator_energy, denominator_energy, resamples):
    num, den = np.asarray(numerator_energy), np.asarray(denominator_energy)
    if float(den.sum()) <= 0:
        return None, [None, None]
    value = float(np.sqrt(num.sum() / den.sum()))
    boot_den = den[resamples].sum(axis=1)
    usable = boot_den > 0
    boot = np.sqrt(num[resamples[usable]].sum(axis=1) / boot_den[usable])
    return value, np.quantile(boot, [0.025, 0.975]).tolist()


def reconstruction_metrics(data, test, prediction, mask, bootstrap=2000, seed=1):
    """Truth-based test metrics; bootstrap resamples whole paired events."""
    truth = data['crosstalk_true'][test]
    residual = truth - prediction
    raw = data['target'][test]
    corrected = raw - prediction
    target_noise = data['target_noise'][test]
    ideal = data['target_ideal'][test]
    indices = np.random.default_rng(seed).integers(0, len(test), (bootstrap, len(test)))
    energy = lambda x: np.sum(np.square(x[:, mask]), axis=1)
    residual_e, true_e = energy(residual), energy(truth)
    nrmse, interval = ratio_ci(residual_e, true_e, indices)
    rms = lambda x: float(np.sqrt(np.mean(np.square(x[:, mask]))))
    identity_error = float(np.max(np.abs(corrected - ideal - residual)))
    result = dict(n_test=len(test), n_window_samples=int(mask.sum()),
                  nrmse=nrmse, nrmse_ci95=interval,
                  suppression_db=None if nrmse is None or nrmse == 0 else float(-20*np.log10(nrmse)),
                  residual_rms=rms(residual), injected_rms=rms(truth),
                  raw_target_rms=rms(raw), corrected_target_rms=rms(corrected),
                  ideal_target_rms=rms(ideal), target_noise_rms=rms(target_noise),
                  ideal_identity_max_error=identity_error)
    return result, residual, indices


def template_amplitude(waveforms, template, time, peak, valid_mask,
                       before_us=0.1, after_us=0.5):
    """Fit amplitude + constant baseline, with the injected template/time fixed.

    This is a controlled amplitude test, not a pulse-finding or timing test.
    It does not use a maximum sample, whose noise bias would obscure the test.
    """
    usable_time = time[valid_mask]
    if np.any(peak - before_us < usable_time[0]) or np.any(peak + after_us > usable_time[-1]):
        raise ValueError('Amplitude-fit window leaves the valid record; reduce the delay scan')
    mask = ((time[None, :] >= peak[:, None] - before_us) &
            (time[None, :] <= peak[:, None] + after_us) & valid_mask[None, :])
    counts = mask.sum(axis=1)
    if np.any(counts < 3):
        raise ValueError('Not enough amplitude-fit samples')
    mean_template = (template * mask).sum(axis=1) / counts
    centered = (template - mean_template[:, None]) * mask
    norm = np.sum(centered**2, axis=1)
    if np.any(norm <= 0):
        raise ValueError('Degenerate pulse template')
    return np.sum(centered * waveforms, axis=1) / norm


def preservation_scan(data, test, prediction, valid_mask, offsets, resamples, seed):
    rows, arrays, example = [], {}, None
    for offset in offsets:
        sample = make_target_test_sample(data, test, peak_offset_us=offset, seed=seed)
        values = {}
        for key, waveform in (('raw', sample['target']),
                              ('corrected', sample['target'] - prediction),
                              ('ideal', sample['target_ideal'])):
            values[key] = template_amplitude(waveform, sample['target_template'],
                sample['time_us'], sample['target_peak_us'], valid_mask)
        true = sample['target_amplitude']
        row = dict(offset_us=float(offset), n_test=len(test))
        for key in ('raw', 'corrected'):
            delta = (values[key] - values['ideal']) / true
            boot = delta[resamples].mean(axis=1)
            row.update({f'{key}_mean': float(delta.mean()),
                        f'{key}_std': float(delta.std(ddof=1)),
                        f'{key}_q16': float(np.quantile(delta, .16)),
                        f'{key}_q84': float(np.quantile(delta, .84)),
                        f'{key}_mean_ci95_low': float(np.quantile(boot, .025)),
                        f'{key}_mean_ci95_high': float(np.quantile(boot, .975))})
            arrays.setdefault(f'delta_{key}', []).append(delta)
        for key in ('raw', 'corrected', 'ideal'):
            fractional_error = (values[key] - true) / true
            row[f'{key}_resolution'] = float(fractional_error.std(ddof=1))
            row[f'{key}_absolute_bias'] = float(fractional_error.mean())
            arrays.setdefault(f'amplitude_{key}', []).append(values[key])
        rows.append(row)
        if example is None or abs(offset) < abs(example['offset_us']):
            example = dict(**sample, corrected=sample['target'] - prediction, offset_us=float(offset))
    arrays = {key: np.asarray(value) for key, value in arrays.items()}
    arrays.update(offsets_us=np.asarray(offsets), event_index=test,
                  target_amplitude=example['target_amplitude'])
    return rows, arrays, example


def save_figure(fig, out, stem):
    for suffix in ('pdf', 'png'):
        fig.savefig(out / f'{stem}.{suffix}', dpi=200, bbox_inches='tight')
    plt.close(fig)


def tidy(ax):
    ax.tick_params(direction='in', top=True, right=True)
    ax.spines[['top', 'right']].set_visible(True)


def application_plot(data, results, out):
    names = [name for name in PRIMARY if name in results]
    if not names:
        return
    fig, axes = plt.subplots(len(names), 2, figsize=(8.5, 2.2*len(names)),
                            sharex=True, squeeze=False, layout='constrained')
    for row, name in enumerate(names):
        d, r = data[name], results[name]
        for col in range(2):
            position = min(col, len(r['test']) - 1)
            index = r['test'][position]
            ax = axes[row, col]
            src, = ax.plot(d['time_us'], .3*d['source'][index], '--', color='.6', lw=1, label=r'Source $\times 0.3$')
            raw, = ax.plot(d['time_us'], d['target'][index], color=BLUE, lw=.9, label='Target')
            cor, = ax.plot(d['time_us'], d['target'][index] - r['prediction'][position], color=RED, lw=.9, label='Target corrected')
            ax.set_title(f'({chr(97+2*row+col)}) {SHORT[name]} — test event {index}', loc='left')
            ax.set_ylabel('Amplitude (a.u.)')
            ax.set_xlim(d['time_us'][0], d['time_us'][-1])
            tidy(ax)
    for ax in axes[-1]: ax.set_xlabel(r'Time ($\mu$s)')
    fig.legend(handles=[src, raw, cor], loc='outside upper center', ncol=3, frameon=False)
    save_figure(fig, out, 'filter_applications')


def performance_plot(results, out):
    names = [name for name in PRIMARY if name in results]
    if not names: return
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.45), layout='constrained')
    for x, name in enumerate(names):
        m = results[name]['metrics']
        val, ci = m['nrmse'], m['nrmse_ci95']
        if val is not None and val > 0:
            axes[0].errorbar(x, val, yerr=[[max(0,val-ci[0])], [max(0,ci[1]-val)]], fmt='o', color=RED, capsize=4)
            axes[0].annotate(f'{100*val:.2f}%', (x, val), xytext=(0, 12), textcoords='offset points', ha='center')
        for shift, key, label, color, marker in ((-.17,'raw_target_rms','Uncorrected',BLUE,'o'),
                (0,'corrected_target_rms','Corrected',RED,'s'),
                (.17,'target_noise_rms','Target noise',GREEN,'D')):
            axes[1].plot(x+shift, m[key], marker, color=color, label=label if x==0 else None)
    axes[0].axhline(1, color='.45', ls='--', lw=1, label='No correction')
    axes[0].set_yscale('log'); axes[0].set_ylabel(r'Normalized reconstruction error $\mathrm{NRMSE}_c$')
    axes[0].set_ylim(top=1.6); axes[0].set_title('(a) Cross-talk reconstruction', loc='left')
    axes[0].legend(loc='upper right', frameon=False)
    axes[1].set_ylim(bottom=0); axes[1].set_ylabel('Target waveform RMS (a.u.)')
    axes[1].set_title('(b) Residual target waveform', loc='left')
    axes[1].legend(frameon=False)
    for ax in axes:
        ax.set_xticks(range(len(names)), [SHORT[n].replace(' reversed ', '\nreversed ') for n in names])
        ax.set_xlim(-.5,len(names)-.5); tidy(ax)
    save_figure(fig, out, 'performance_summary')


def residual_plot(data, results, out):
    names = [name for name in PRIMARY if name in results]
    if not names: return
    fig, axes = plt.subplots(len(names), 2, figsize=(8.4, 2.1*len(names)), squeeze=False, layout='constrained')
    for row, name in enumerate(names):
        r, d = results[name], data[name]
        mask, time = r['mask'], d['time_us'][r['mask']]
        truth = d['crosstalk_true'][r['test']][:,mask]
        pred, resid = r['prediction'][:,mask], r['residual'][:,mask]
        axes[row,0].plot(time, truth.mean(0), color='.15', ls='--', label='Mean injected')
        axes[row,0].plot(time, pred.mean(0), color=RED, lw=1, label='Mean predicted')
        q16,q84 = np.quantile(resid,[.16,.84],axis=0)
        axes[row,1].fill_between(time,q16,q84,color=RED,alpha=.18,label='16–84% of events')
        axes[row,1].plot(time,resid.mean(0),color=RED,lw=1,label='Mean residual')
        axes[row,1].axhline(0,color='.4',ls='--',lw=.7)
        for col in (0,1):
            axes[row,col].set_title(f'({chr(97+2*row+col)}) {SHORT[name]}',loc='left')
            axes[row,col].set_xlim(time[0],time[-1]); tidy(axes[row,col])
        axes[row,0].set_ylabel('Cross-talk (a.u.)')
        axes[row,1].set_ylabel(r'$c-\widehat c$ (a.u.)')
        axes[row,0].yaxis.set_label_coords(-0.12, 0.5)
        axes[row,1].yaxis.set_label_coords(-0.14, 0.5)
    for ax in axes[0]: ax.legend(frameon=False)
    for ax in axes[-1]: ax.set_xlabel(r'Time ($\mu$s)')
    save_figure(fig,out,'reconstruction_residuals')


def preservation_plot(results, out):
    names = [name for name in PRIMARY if name in results]
    if not names: return
    fig, axes = plt.subplots(len(names),2,figsize=(8.5,2.2*len(names)),sharex=True,squeeze=False,layout='constrained')
    for row,name in enumerate(names):
        scan=results[name]['scan']; x=np.array([p['offset_us'] for p in scan])
        get=lambda key:100*np.array([p[key] for p in scan])
        for key,color,label in (('raw',BLUE,'Before correction'),('corrected',RED,'After correction')):
            axes[row,0].plot(x,get(key+'_mean'),'o-',ms=3,color=color,label=label)
        axes[row,1].fill_between(x,get('corrected_q16'),get('corrected_q84'),color=RED,alpha=.18,label='16–84% of events')
        mean=get('corrected_mean')
        axes[row,1].errorbar(x,mean,yerr=[np.maximum(0,mean-get('corrected_mean_ci95_low')),
            np.maximum(0,get('corrected_mean_ci95_high')-mean)],fmt='o-',ms=3,color=RED,capsize=2,label='Mean; 95% CI')
        for col in (0,1):
            ax=axes[row,col]; ax.axhline(0,color='.5',lw=.7,ls='--'); tidy(ax)
            ax.set_title(f'({chr(97+2*row+col)}) {SHORT[name]}'+(' — after correction' if col else ''),loc='left')
            ax.set_ylabel(r'Amplitude difference $\delta_A$ (%)')
    for ax in axes[0]: ax.legend(frameon=False)
    for ax in axes[-1]: ax.set_xlabel(r'Target peak $-$ source peak ($\mu$s)')
    save_figure(fig,out,'signal_preservation')


def preservation_examples(results,out):
    names=[name for name in PRIMARY if name in results]
    if not names:return
    fig,axes=plt.subplots(len(names),1,figsize=(7.1,2*len(names)),squeeze=False,layout='constrained')
    for row,name in enumerate(names):
        e = results[name]['example']
        ax = axes[row,0]
        j = 0
        unco, = ax.plot(e['time_us'],e['target'][j],color=BLUE, label='Uncorrected')
        corr, = ax.plot(e['time_us'],e['corrected'][j],color=RED, label='Corrected')
        idea, = ax.plot(e['time_us'],e['target_ideal'][j],color='.25',ls='--', label='Ideal')
        inje, = ax.plot(e['time_us'],e['target_physical'][j],color=GREEN, label='Injected target pulse')
        peak = e['target_peak_us'][j]
        ax.set_xlim(peak - 0.4, peak + 0.65)
        tidy(ax)
        ax.set_ylabel("Target (a.u.)")
        ax.yaxis.set_label_coords(-0.06, 0.5)
        ax.set_title(f'({chr(97+row)}) {SHORT[name]} — test event {e["event_index"][j]}',loc='left')
    #axes[0,0].legend(frameon=False,ncol=2)
    axes[-1,0].set_xlabel(r'Time ($\mu$s)')
    fig.legend(handles=[unco, corr, idea, inje], loc="outside upper center", ncol=4, frameon=False)
    save_figure(fig,out,'target_pulse_examples')


def input_figures(data,out,n_show):
    """Keep the original input illustrations; these are not performance plots."""
    for stem, names, keys in (('representative_pairs',PRIMARY,('source','target')),
                            ('additional_responses',('positive','tail','ringing','echo'),('target',))):
        names = [name for name in names if name in data]
        if not names: continue
        if len(keys) == 2:
            fig, axes = plt.subplots(len(names), 2, figsize=(6.8, 1.8 * len(names)), squeeze=False, layout='constrained')
        else:
            fig, axes = plt.subplots((len(names) + 1) // 2, 2, figsize=(6.8, 1.9 * ((len(names) + 1) // 2)), squeeze=False, layout='constrained')
        #fig.get_layout_engine().set(w_pad=0.22, h_pad=0.18)
        fig.get_layout_engine().set(w_pad=0.02, h_pad=0.02, wspace=0.02, hspace=0.02)
        len(names)
        for row, name in enumerate(names):
            d = data[name]
            count = min(n_show,len(d['source']))
            for col, key in enumerate(keys):
                ax = axes[row, col] if len(keys) == 2 else axes.flat[row]
                for j in range(count):ax.plot(d['time_us'],d[key][j],lw=.7,alpha=.8,color=plt.get_cmap('tab20')(j%20))
                if key == 'target':
                    ax.plot(d['time_us'],d['crosstalk_true'][:count].mean(0),'k--',lw=1,label='Mean injected')
                #ax.set_title(TITLES[name] if col==0 else 'Target',loc='left'); tidy(ax)
                #ax.set_ylabel(key.capitalize()+' (a.u.)'); ax.set_xlabel(r'Time ($\mu$s)')
                
                ax.set_title(TITLES[name] if col == 0 else 'Target', loc='left')
                tidy(ax)
                if stem == "representative_pairs":
                    if col == 0:
                        ax.set_ylabel("Amplitude (a.u.)")
                        ax.yaxis.set_label_coords(-0.2, 0.5)
                    else:
                        ax.tick_params(axis='y', labelbottom=False)
                    if row == (len(names)-1):
                        ax.set_xlabel(r'Time ($\mu$s)')
                    else:
                        ax.tick_params(axis='x', labelbottom=False)
                else:
                    if row  in [0,2]:
                        ax.set_ylabel("Amplitude (a.u.)")
                        ax.yaxis.set_label_coords(-0.16, 0.5)
                    else:
                        ax.tick_params(axis='y', labelbottom=False)
                    if row in [2,3]:
                        ax.set_xlabel(r'Time ($\mu$s)')
                    else:
                        ax.tick_params(axis='x', labelbottom=False)
                ax.tick_params(axis='both', which='both', direction='out', top=False, right=False)
        if len(keys)==1:
            for ax in list(axes.flat)[len(names):]:
                ax.set_visible(False)
        save_figure(fig,out,stem)
    with PdfPages(out/'synthetic_crosstalk_examples.pdf') as pdf:
        for name,d in data.items():
            fig=plot_pair(d,TITLES[name],n_show)
            pdf.savefig(fig,bbox_inches='tight'); plt.close(fig)


def plain(value):
    if isinstance(value,dict):return {k:plain(v) for k,v in value.items()}
    if isinstance(value,(list,tuple,np.ndarray)):return [plain(v) for v in value]
    if isinstance(value,(np.integer,)):return int(value)
    if isinstance(value,(float,np.floating)):return float(value) if np.isfinite(value) else None
    return value


def write_csv(path,rows):
    if not rows:return
    with path.open('w',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)



def main():
    parser=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--input',type=Path,default=Path('examples'))
    parser.add_argument('--out',type=Path,default=Path('figures'))
    parser.add_argument('--cases',nargs='+',default=[*PRIMARY,'null'])
    parser.add_argument('--lengths',type=int,nargs='+',default=[50,101,201])
    parser.add_argument('--ridges',type=float,nargs='+',default=[0,1e-6,1e-4,1e-2])
    parser.add_argument('--window-us',type=float,nargs=2)
    parser.add_argument('--bootstrap',type=int,default=2000)
    parser.add_argument('--seed',type=int,default=20261201)
    parser.add_argument('--offsets-us',type=float,nargs='+',default=np.linspace(-.4,.6,11).tolist())
    parser.add_argument('--n-show',type=int,default=7)
    args=parser.parse_args()
    if args.bootstrap<100:parser.error('Use at least 100 bootstrap resamples')
    if args.n_show<1:parser.error('n-show must be positive')
    if not args.offsets_us or not np.all(np.isfinite(args.offsets_us)):parser.error('Offsets must be finite')
    names=list(PRESETS) if args.cases==['all'] else args.cases
    if any(n not in PRESETS for n in names):parser.error('Unknown configuration')
    args.out.mkdir(parents=True,exist_ok=True)
    size = 12
    plt.rcParams.update({
        'font.size':size,
        'axes.titlesize':size,
        'axes.labelsize':size,
        'legend.fontsize':size})#,'pdf.fonttype':42,'ps.fonttype':42})
    data = {}
    for name in PRESETS:
        path=args.input/f'{name}.npz'
        if path.exists():
            with np.load(path,allow_pickle=False) as archive:data[name]={k:archive[k] for k in archive.files}
        elif name in names:raise FileNotFoundError(f'Generate {path} before running this script')
    results={}; metrics_rows=[]; scan_rows=[]
    manifest=dict(versions=dict(python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,matplotlib=matplotlib.__version__),
                  arguments={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},
                  bootstrap_note='95% percentile intervals over independent test events, conditional on the trained filter; delay points reuse the same events and target amplitudes.',cases={})
    for number,name in enumerate(names):
        d=data[name]; train,val,test=checked_splits(d)
        if np.any(d['target_physical'][np.r_[train,val]] != 0):
            raise ValueError(f'{name}: training/validation must contain no genuine target pulses')
        mask=evaluation_mask(d,max(args.lengths),args.window_us)
        fit=select_filter(d['source'],d['target'],train,val,mask,args.lengths,args.ridges)
        prediction=predict(d['source'][test],fit['coefficients'])
        metrics,residual,resamples=reconstruction_metrics(d,test,prediction,mask,args.bootstrap,args.seed+number)
        noise_prediction=predict(d['source_noise'][test],fit['coefficients'])
        noise_after=d['target_noise'][test]-noise_prediction
        n_after=np.square(noise_after[:,mask]).sum(1)
        n_before=np.square(d['target_noise'][test][:,mask]).sum(1)
        gain,gain_ci=ratio_ci(n_after,n_before,resamples)
        metrics.update(noise_rms_ratio=gain,noise_rms_ratio_ci95=gain_ci,
                       propagated_source_noise_rms=float(np.sqrt(np.mean(noise_prediction[:,mask]**2))),
                       n_train=len(train),n_validation=len(val),selected_length=fit['length'],selected_ridge=fit['ridge'])
        # A true-response comparison is an evaluation diagnostic, never a fit.
        true_prediction=predict(d['source'][test],d['kernel_true'])
        true_metrics,_,_=reconstruction_metrics(d,test,true_prediction,mask,args.bootstrap,args.seed+number)
        metrics['injected_kernel_on_noisy_source_nrmse']=true_metrics['nrmse']
        scan,scan_arrays,example=preservation_scan(d,test,prediction,mask,args.offsets_us,resamples,args.seed+1000+number)
        result=dict(metrics=metrics,fit=fit,test=test,mask=mask,prediction=prediction,residual=residual,scan=scan,example=example)
        results[name]=result
        cfg=json.loads(str(d['config_json']))
        manifest['cases'][name]=dict(config=cfg,metrics=metrics,filter_selection={k:v for k,v in fit.items() if k!='coefficients'},
            evaluation_window_us=[float(d['time_us'][mask][0]),float(d['time_us'][mask][-1])],
            input_sha256=hashlib.sha256((args.input/f'{name}.npz').read_bytes()).hexdigest(),
            test_event_indices=test.tolist(),signal_preservation=scan)
        metrics_rows.append(dict(case=name,**{k:v for k,v in metrics.items() if not isinstance(v,list)},
                                 nrmse_ci95_low=metrics['nrmse_ci95'][0],nrmse_ci95_high=metrics['nrmse_ci95'][1],
                                 noise_rms_ratio_ci95_low=gain_ci[0],noise_rms_ratio_ci95_high=gain_ci[1]))
        scan_rows.extend(dict(case=name,**row) for row in scan)
        np.savez_compressed(args.out/f'{name}_evaluation.npz',coefficients=fit['coefficients'],test_index=test,
            train_index=train,val_index=val,valid_mask=mask,time_us=d['time_us'],prediction=prediction,
            crosstalk_true=d['crosstalk_true'][test],residual=residual,
            corrected=d['target'][test]-prediction,target_ideal=d['target_ideal'][test],
            config_json=d['config_json'],**scan_arrays)
        write_csv(args.out/f'{name}_validation.csv',fit['candidates'])
        print(f'{name}: train/val/test={len(train)}/{len(val)}/{len(test)}, L={fit["length"]}, lambda={fit["ridge"]}, NRMSE={metrics["nrmse"]}, noise RMS ratio={gain:.5f}',flush=True)
    manifest['code_sha256']={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (Path(__file__),Path(__file__).with_name('synthetic_crosstalk.py'))}
    (args.out/'metrics.json').write_text(json.dumps(plain(manifest),indent=2,allow_nan=False)+'\n')
    write_csv(args.out/'metrics.csv',metrics_rows)
    write_csv(args.out/'signal_preservation.csv',scan_rows)
    application_plot(data,results,args.out); performance_plot(results,args.out)
    residual_plot(data,results,args.out); preservation_plot(results,args.out)
    preservation_examples(results,args.out); input_figures(data,args.out,args.n_show)
    print(f'Metrics, validation scores, test arrays and figures saved in {args.out}',flush=True)


if __name__=='__main__':main()
