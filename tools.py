import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np
import itertools
import json
import nibabel as nib
import pandas as pd
import networkx as nx
import scipy.stats as stats
from pathlib import Path
from scipy.signal import hilbert
from scipy.signal.windows import gaussian
from nilearn import signal, plotting, image, datasets
from nilearn.maskers import NiftiMasker
from nilearn.image import resample_to_img
from statsmodels.stats.multitest import fdrcorrection
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, davies_bouldin_score
from sklearn.decomposition import FastICA, PCA
from sklearn.covariance import GraphicalLasso

# clean timecourse
def clean_timecourse(ica_timecourses, low_pass=0.15, high_pass=0.01, tr=1.5):
    return signal.clean(ica_timecourses,
                        detrend=True,
                        standardize='zscore',
                        low_pass=low_pass,
                        high_pass=high_pass,
                        t_r=tr
                        )

# get dfnc corr matrix sequence
def compute_dfnc(window_size, ica_tc, gaussian_std=3.0, method='pearson', alpha=0.1):
    time_points, num_components = ica_tc.shape
    num_steps = time_points - window_size + 1
    
    # smooth
    from scipy.signal.windows import gaussian
    gauss_weight = gaussian(window_size, std=gaussian_std)
    gauss_weight = gauss_weight / np.sum(gauss_weight)
    
    # glasso used in GIFT?
    if method == 'glasso':
        gl = GraphicalLasso(alpha=alpha, mode='cd', tol=1e-4, max_iter=100, assume_centered=True)
    
    dfnc_tensor = np.zeros((num_steps, num_components, num_components))
    
    for t in range(num_steps):
        window_data = ica_tc[t : t + window_size, :]
        
        # make sure mean within the window is 0
        window_data_centered = window_data - np.mean(window_data, axis=0)
        # avoid impact of extreme data points on continuity?
        window_data_tapered = window_data_centered * np.sqrt(gauss_weight[:, np.newaxis])
        
        if method == 'glasso':
            try:
                gl.fit(window_data_tapered)
                prec = gl.precision_
                diag_prec = np.diag(prec)
                inv_std = 1.0 / np.sqrt(np.outer(diag_prec, diag_prec) + 1e-10)
                p_corr = -prec * inv_std
                np.fill_diagonal(p_corr, 1.0)
                corr_matrix = p_corr
            except:
                corr_matrix = np.corrcoef(window_data_tapered, rowvar=False)
        elif method == 'pearson':
            with np.errstate(invalid='ignore'):
                corr_matrix = np.corrcoef(window_data_tapered, rowvar=False)
        else:
            raise ValueError(f"Unknown method: {method}")
            
        # transform to fisher z
        corr_matrix = np.clip(corr_matrix, -0.9999, 0.9999) 
        z_matrix = np.arctanh(corr_matrix)
        
        dfnc_tensor[t, :, :] = z_matrix
        
    dfnc_tensor = np.nan_to_num(dfnc_tensor)
    
    return dfnc_tensor

def compute_dfnc_covariance(window_size, ica_tc, gaussian_std=3.0):
    """
    Calculate Dynamic Covariance
    Note: ica_tc must be detrended, bandpass filtered, and z-scored
    """
    time_points, num_components = ica_tc.shape
    num_steps = time_points - window_size + 1
    
    # normalize gaussian weights
    gauss_weight = gaussian(window_size, std=gaussian_std)
    gauss_weight = gauss_weight / np.sum(gauss_weight)
    
    dcov_tensor = np.zeros((num_steps, num_components, num_components))
    
    for t in range(num_steps):
        window_data = ica_tc[t : t + window_size, :]
        
        # smooth
        window_data_tapered = window_data * gauss_weight[:, np.newaxis]
        
        cov_matrix = np.dot(window_data.T, window_data_tapered)
        
        # no z transform here
        dcov_tensor[t, :, :] = cov_matrix
        
    return np.nan_to_num(dcov_tensor)

def compute_sliding_isc(timecourses, window_size=30, gaussian_std=3.0, return_z=False):
    """
    Compute Sliding-window Inter-Subject Correlation (dISC)
    
    Args:
    ----------
    timecourses : list of numpy.ndarray   numpy.ndarray
        Shape: (n_subjects, n_timepoints) time series array.
    window_size : int
        Window size in TRs.
    gaussian_std : float,   
        Gaussian std dev for smoothing window edges. Default 3.0.
    return_z : bool
        If True, return Fisher Z; else return Pearson r.
        
    Returns:
    -------
    isc_timecourse : numpy.ndarray
        Shape: (n_timepoints - window_size + 1,) dynamic ISC series.
    """
    tc_array = np.array(timecourses)
    if tc_array.ndim != 2:
        raise ValueError("timecourses must be a 2D array of shape (n_subjects, n_timepoints).")
        
    n_subjects, n_timepoints = tc_array.shape
    num_windows = n_timepoints - window_size + 1
    
    # Prepare Gaussian weights
    from scipy.signal.windows import gaussian
    gauss_weight = gaussian(window_size, std=gaussian_std)
    gauss_weight = gauss_weight / np.sum(gauss_weight)
    
    isc_timecourse = np.zeros(num_windows)
    
    for t in range(num_windows):
        window_data = tc_array[:, t:t+window_size] # (n_subjects, window_size)
        
        # Remove mean and apply weights
        window_demeaned = window_data - np.mean(window_data, axis=1, keepdims=True)
        window_tapered = window_demeaned * np.sqrt(gauss_weight)[np.newaxis, :]
        
        # Compute correlation matrix between subjects
        with np.errstate(invalid='ignore'):
            corr_matrix = np.corrcoef(window_tapered)
            
        # Extract upper triangle elements for pairwise correlations
        iu = np.triu_indices(n_subjects, k=1)
        pairwise_corrs = corr_matrix[iu]
        
        # Filter out NaNs
        valid_corrs = pairwise_corrs[~np.isnan(pairwise_corrs)]
        
        # Fisher Z transform to avoid bias when r is close to 1
        if len(valid_corrs) > 0:
            valid_corrs = np.clip(valid_corrs, -0.9999, 0.9999)
            z_vals = np.arctanh(valid_corrs)
            mean_z = np.mean(z_vals)
            # Convert back to Pearson's r for overall synchrony
            isc_timecourse[t] = mean_z if return_z else np.tanh(mean_z)
        else:
            isc_timecourse[t] = 0.0
            
    return isc_timecourse

def compute_envelope(ica_tc):
    """
    Calculate the analytic amplitude envelope using Hilbert transform.
    """
    return np.abs(hilbert(ica_tc, axis=0))

def window_mean(timecourse, window_size):
    """
    Apply a sliding window average to smooth a timecourse.
    """
    window = np.ones(window_size) / window_size
    if timecourse.ndim == 1:
        return np.convolve(timecourse, window, mode='valid')
    else:
        return np.apply_along_axis(lambda m: np.convolve(m, window, mode='valid'), axis=0, arr=timecourse)

def window_variance(timecourse, window_size):
    """
    Calculate rolling window variance of a timecourse.
    """
    df = pd.DataFrame(timecourse)
    var_tc = df.rolling(window=window_size).var(ddof=0).dropna().values
    if timecourse.ndim == 1:
        return var_tc.ravel()
    return var_tc

def compute_network_coherence(dfnc_tensor, group, mode='raw', is_fisher_z=True):
    if mode == 'raw':
        pass
    elif mode == 'abs':
        dfnc_tensor = np.abs(dfnc_tensor)
    elif mode == 'pos':
        dfnc_tensor = np.where(dfnc_tensor < 0, 0, dfnc_tensor)
    elif mode == 'neg':
        dfnc_tensor = np.where(dfnc_tensor > 0, 0, np.abs(dfnc_tensor))
    k = len(group)
    if k < 2: return np.zeros(dfnc_tensor.shape[0])
    
    i_indices, j_indices = np.triu_indices(k, k=1)
    actual_i = np.array(group)[i_indices]
    actual_j = np.array(group)[j_indices]
    
    # Extract valid series
    edges_z = dfnc_tensor[:, actual_i, actual_j]
    
    # Average directly in mean space
    mean_z = np.mean(edges_z, axis=1)
    
    # Convert back to r-values if Fisher Z transformed
    if is_fisher_z:
        coherence_r = np.tanh(mean_z)
        return np.nan_to_num(coherence_r)
    else:
        return np.nan_to_num(mean_z)
    
def aggregate_group_timecourses(timecourses, group, mode="mean"):
    """
    Calculate mean timecourse (co-activation or mean envelope) across the group
    """
    if not group:
        return np.zeros(timecourses.shape[0])
        
    group_timecourses = timecourses[:, group]
    if mode == "mean":
        unified_timecourse = np.mean(group_timecourses, axis=1)
    elif mode == "max":
        unified_timecourse = np.max(group_timecourses, axis=1)
    elif mode == "sum":
        unified_timecourse = np.sum(group_timecourses, axis=1)
    elif mode == "pca":
        if group_timecourses.shape[1] > 1:
            # Standardize components before PCA for equal contribution
            standardized_tc = stats.zscore(group_timecourses, axis=0)
            pca = PCA(n_components=1)
            unified_timecourse = pca.fit_transform(standardized_tc).ravel()
            # Adjust PCA signs by correlation with mean for consistency
            mean_tc = np.mean(group_timecourses, axis=1)
            if np.corrcoef(unified_timecourse, mean_tc)[0, 1] < 0:
                unified_timecourse = -unified_timecourse
        else:
            unified_timecourse = group_timecourses[:, 0]
    return np.nan_to_num(unified_timecourse)

def get_subsets(components):
    """
    Iterate all subsets of components.
    """
    subsets = []
    for r in range(1, len(components) + 1):
        subsets.extend(itertools.combinations(components, r))
    return subsets

def evaluate_association(driver, target, method='correlation', max_lag=3):
    """
    Evaluate directional driving force / temporal association between two 1D series.
    """
    driver = np.nan_to_num(driver)
    target = np.nan_to_num(target)
    if len(driver) < max_lag + 2: return 0
    
    if method == 'correlation':
        if np.std(driver) == 0 or np.std(target) == 0:
            return 0.0
        return np.corrcoef(driver, target)[0, 1]
        
    elif method == 'lagged_correlation':
        ccf = np.correlate(driver - np.mean(driver), target - np.mean(target), mode='full')
        
        std_val = (np.std(driver) * np.std(target) * len(driver))
        if std_val == 0: return 0
        ccf /= std_val
        
        lags = np.arange(-len(driver) + 1, len(driver))
        valid_idx = (lags >= 0) & (lags <= max_lag)
        best_ccf = ccf[valid_idx]
        if len(best_ccf) == 0: return 0
        lag_idx = np.argmax(np.abs(best_ccf))
        return best_ccf[lag_idx]
            
    return 0

def evaluate_spatial_similarity(map1, map2, method='correlation', threshold=None):
    """
    Evaluate spatial similarity between two brain maps (1D or 3D).
    
    Args:
        map1, map2: ND arrays (e.g., 3D brain volumes or 1D flattened arrays). 
                    Must have the same number of total elements.
        method: 'correlation' (Pearson r on voxel weights) or 'dice' (Overlap coefficient).
        threshold: If method='dice', maps are binarized at strictly greater than this absolute threshold. 
                   If None, assumes maps are already implicitly binary or masks.
                   
    Returns:
        similarity_score (float)
    """
    m1 = np.asarray(map1).flatten()
    m2 = np.asarray(map2).flatten()
    
    if m1.shape != m2.shape:
        raise ValueError(f"Spatial maps must have the same number of elements. Got {m1.size} and {m2.size}")
        
    # Ignore NaNs safely
    valid_mask = ~(np.isnan(m1) | np.isnan(m2))
    m1 = m1[valid_mask]
    m2 = m2[valid_mask]
    
    if method == 'correlation':
        if np.std(m1) < 1e-8 or np.std(m2) < 1e-8:
            return 0.0
        return np.corrcoef(m1, m2)[0, 1]
        
    elif method == 'dice':
        if threshold is not None:
            b1 = np.abs(m1) > threshold
            b2 = np.abs(m2) > threshold
        else:
            b1 = m1 > 0
            b2 = m2 > 0
            
        intersection = np.sum(b1 & b2)
        total = np.sum(b1) + np.sum(b2)
        
        return 2.0 * intersection / total if total > 0 else 0.0
        
    else:
        raise ValueError(f"Unknown spatial similarity method: {method}")

def compute_temporal_precedence(series1, series2, max_lag=10):
    """
    Compare two 1D time series using cross-correlation to determine temporal precedence.
    
    Args:
        series1: 1D time array
        series2: 1D time array
        max_lag: maximum shift steps to evaluate
        
    Returns:
        optimal_lag: the shift of series1 relative to series2 that maximizes correlation.
                     If optimal_lag < 0, series2 precedes (leads) series1.
                     If optimal_lag > 0, series1 precedes (leads) series2.
        max_corr: the correlation value at the optimal lag.
        lags: array of evaluated lag indices.
        ccf: normalized cross-correlation function values.
    """
    s1 = np.nan_to_num(series1)
    s2 = np.nan_to_num(series2)
    n = len(s1)
    
    # Zero mean and standardize so CCF equals Pearson correlation
    std1, std2 = np.std(s1), np.std(s2)
    if std1 == 0 or std2 == 0:
        return 0, 0, np.array([0]), np.array([0])
        
    s1_norm = (s1 - np.mean(s1))
    s2_norm = (s2 - np.mean(s2))
    
    # Compute cross-correlation with mode='full'
    ccf = np.correlate(s1_norm, s2_norm, mode='full') / (std1 * std2 * n)
    lags = np.arange(-n + 1, n)
    
    # Truncate within max_lag interval
    valid_idx = (lags >= -max_lag) & (lags <= max_lag)
    valid_lags = lags[valid_idx]
    valid_ccf = ccf[valid_idx]
    
    # Find lag corresponding to max absolute correlation
    lag_idx = np.argmax(np.abs(valid_ccf))
    optimal_lag = valid_lags[lag_idx]
    max_corr = valid_ccf[lag_idx]
    
    return optimal_lag, max_corr, valid_lags, valid_ccf

def plot_timecourses(timecourses, normalize=False, labels=None, vertical_lines=None):
    """
    Simple plotting function for timecourses.
    """
    plt.figure(figsize=(12, 6))
    for idx, tc in enumerate(timecourses):
        plot_tc = tc
        if normalize:
            plot_tc = (tc - np.mean(tc)) / (np.std(tc) + 1e-8)
        plt.plot(plot_tc, label=f'Component {idx}' if labels is None else labels[idx])
        
    if vertical_lines is not None:
        if isinstance(vertical_lines, (int, float)):
            vertical_lines = [vertical_lines]
        for vline in vertical_lines:
            plt.axvline(x=vline, color='red', linestyle='--', alpha=0.5)
            
    plt.xlabel('Time (TRs)')
    ylabel = 'Normalized Amplitude' if normalize else 'Amplitude'
    plt.ylabel(ylabel)
    plt.title('Timecourses')
    plt.legend()
    plt.show()

def plot_group_timecourses(subject_pairs, normalize=True, labels=None, vertical_lines=None):
    """
    Plots the mean and standard error of the driver and target timecourses across all subjects.
    
    Args:
        subject_pairs: list of (driver, target) tuples, one per subject.
        normalize: whether to normalize each subject's timecourse before averaging.
        labels: list of two strings for the legend.
        vertical_lines: list of x-coordinates to draw vertical lines.
    """
    n_subjects = len(subject_pairs)
    if n_subjects == 0:
        print("No subject pairs to plot.")
        return
        
    n_timepoints = min(len(drv) for drv, tgt in subject_pairs)
    drivers = np.zeros((n_subjects, n_timepoints))
    targets = np.zeros((n_subjects, n_timepoints))
    
    for i, (drv, tgt) in enumerate(subject_pairs):
        drv_trunc = drv[:n_timepoints]
        tgt_trunc = tgt[:n_timepoints]
        if normalize:
            drivers[i] = (drv_trunc - np.mean(drv_trunc)) / (np.std(drv_trunc) + 1e-8)
            targets[i] = (tgt_trunc - np.mean(tgt_trunc)) / (np.std(tgt_trunc) + 1e-8)
        else:
            drivers[i] = drv_trunc
            targets[i] = tgt_trunc
            
    mean_driver = np.mean(drivers, axis=0)
    se_driver = np.std(drivers, axis=0) / np.sqrt(n_subjects)
    
    mean_target = np.mean(targets, axis=0)
    se_target = np.std(targets, axis=0) / np.sqrt(n_subjects)
    
    plt.figure(figsize=(14, 6))
    time_axis = np.arange(n_timepoints)
    
    # Plot Driver
    label_drv = "Driver" if labels is None else labels[0]
    plt.plot(time_axis, mean_driver, label=label_drv, color='blue', linewidth=2)
    plt.fill_between(time_axis, mean_driver - se_driver, mean_driver + se_driver, color='blue', alpha=0.2)
    
    # Plot Target
    label_tgt = "Target" if labels is None else labels[1]
    plt.plot(time_axis, mean_target, label=label_tgt, color='orange', linewidth=2)
    plt.fill_between(time_axis, mean_target - se_target, mean_target + se_target, color='orange', alpha=0.2)
    
    if vertical_lines is not None:
        if isinstance(vertical_lines, (int, float)):
            vertical_lines = [vertical_lines]
        for vline in vertical_lines:
            plt.axvline(x=vline, color='red', linestyle='--', alpha=0.5)
            
    plt.xlabel('Time (TRs)')
    ylabel = 'Normalized Amplitude' if normalize else 'Amplitude'
    plt.ylabel(f'{ylabel} (Mean ± SE, N={n_subjects})')
    plt.title(f'Group-level Timecourse Dynamics')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()

def compute_centrality_sequence(dfnc_tensor, corr_type='all', centrality_type='degree'):
    """
    Calculate dynamic network centrality sequence from a dFNC tensor.
    
    Args:
        dfnc_tensor: Time x Components x Components matrix.
        corr_type: 'all', 'positive', or 'negative'.
        centrality_type: 'degree', 'betweenness', 'closeness', 'harmonic', or 'eigenvector'.
        
    Returns:
        centrality_seq: dict {window_index: {node_index: centrality_value}}
    """
    centrality_seq = {}
    for i in range(dfnc_tensor.shape[0]):
        dfnc_matrix = dfnc_tensor[i].copy()
        np.fill_diagonal(dfnc_matrix, 0)
        
        # Filter correlations based on selection
        if corr_type == 'positive':
            dfnc_matrix[dfnc_matrix < 0] = 0
            weight_matrix = dfnc_matrix
        elif corr_type == 'negative':
            dfnc_matrix[dfnc_matrix > 0] = 0
            weight_matrix = np.abs(dfnc_matrix) # Take absolute value for negative correlation strength
        else: # 'all'
            weight_matrix = np.abs(dfnc_matrix)
        
        if centrality_type == 'degree':
            G = nx.from_numpy_array(weight_matrix)
            centrality = dict(G.degree(weight='weight'))
            
        elif centrality_type == 'betweenness':
            distance_matrix = 1 / (weight_matrix + 1e-8)
            G = nx.from_numpy_array(distance_matrix)
            centrality = dict(nx.betweenness_centrality(G, weight='weight'))
            
        elif centrality_type == 'closeness':
            distance_matrix = 1 / (weight_matrix + 1e-8)
            G = nx.from_numpy_array(distance_matrix)
            centrality = dict(nx.closeness_centrality(G, distance='weight'))
            
        elif centrality_type == 'harmonic':
            distance_matrix = 1 / (weight_matrix + 1e-8)
            G = nx.from_numpy_array(distance_matrix)
            centrality = dict(nx.harmonic_centrality(G, distance='weight'))
            
        elif centrality_type == 'eigenvector':
            G = nx.from_numpy_array(weight_matrix)
            try:
                centrality = dict(nx.eigenvector_centrality(G, weight='weight', max_iter=1000))
            except Exception:
                centrality = dict(nx.eigenvector_centrality_numpy(G, weight='weight'))
        else:
            raise ValueError(f"Unknown centrality_type: {centrality_type}")
            
        centrality_seq[i] = centrality
        
    return centrality_seq

def generate_surrogate_timeseries(timecourse):
    """Generate surrogate signal with matching power spectrum but randomized phases"""
    n = len(timecourse)
    
    # 1. FFT to frequency domain
    F = np.fft.rfft(timecourse)
    
    # 2. Generate random phases (-1 to 1)
    random_phases = np.random.uniform(-np.pi, np.pi, len(F))
    
    # DC component phase must be 0 to maintain mean
    random_phases[0] = 0.0 
    
    # 3. Combine amplitude and random phases
    F_surrogate = np.abs(F) * np.exp(1j * random_phases)
    
    # 4. IFFT back to time domain
    surrogate_signal = np.fft.irfft(F_surrogate, n=n)
    
    # Preserve variance (calibration)
    surrogate_signal = surrogate_signal * (np.std(timecourse) / np.std(surrogate_signal))
    surrogate_signal = surrogate_signal - np.mean(surrogate_signal) + np.mean(timecourse)
    
    return surrogate_signal

def validate_association(timecourse1, timecourse2, real_corr=None, method='correlation', max_lag=3, n_simulations=1000, plot=True):
# Compute true lagged correlation
    if real_corr is None:
        real_corr = evaluate_association(timecourse1, timecourse2, method=method, max_lag=max_lag)
    print(f"[Real Correlation]: {real_corr:.4f}")

    # --- 3. Start Permutation Test ---
    null_distribution = np.zeros(n_simulations)

    print("Running permutation test...")
    for i in range(n_simulations):
        # Generate phase-randomized surrogate signals
        surrogate_coherence = generate_surrogate_timeseries(timecourse2)
        # Compute null correlation
        null_corr = evaluate_association(timecourse1, surrogate_coherence, method=method, max_lag=max_lag)
        null_distribution[i] = null_corr

    # --- 4. Compute P-value ---
    # Two-tailed test using absolute values
    p_value = np.sum(np.abs(null_distribution) >= np.abs(real_corr)) / n_simulations

    p_val_display = "< 0.001" if p_value == 0 else f"{p_value:.4f}"
    print(f"[P-value]: {p_val_display} (based on {n_simulations} surrogate simulations)")

    # --- 5. Plot null hypothesis distribution histogram
    if plot:
        plt.figure(figsize=(8, 5))
        plt.hist(null_distribution, bins=50, alpha=0.7, color='gray', label='Null Distribution (Phase-Randomized)')
        plt.axvline(x=real_corr, color='red', linestyle='--', linewidth=2, label=f'Real Correlation = {real_corr:.3f}')
        
        plt.axvline(x=-real_corr, color='red', linestyle='--', linewidth=2, alpha=0.3)

        plt.title(f'Permutation Test\nP-value = {p_value:.4f}')
        plt.xlabel('Lagged Correlation (r)')
        plt.ylabel('Frequency')
        plt.legend()
        plt.show()

    return real_corr, p_value, null_distribution


def validate_group_association(subject_pairs, method='correlation', max_lag=3, n_simulations=1000, plot=True):
    """
    Group-level permutation test: phase-randomize each subject's target independently,
    then compare the real group-mean correlation against the null distribution of group means.

    Args:
        subject_pairs: list of (driver_1d, target_1d) tuples, one per subject.
        method / max_lag: forwarded to evaluate_association.
        n_simulations: number of surrogate rounds.
        plot: draw null-distribution histogram.

    Returns:
        real_group_corr, p_value, null_distribution
    """
    n_subjects = len(subject_pairs)

    real_corrs = np.array([
        evaluate_association(drv, tgt, method=method, max_lag=max_lag)
        for drv, tgt in subject_pairs
    ])
    real_group_corr = np.mean(real_corrs)
    print(f"[Group Real Correlation]: {real_group_corr:.4f}  "
          f"(mean of {n_subjects} subjects, range [{np.min(real_corrs):.4f}, {np.max(real_corrs):.4f}])")

    null_distribution = np.zeros(n_simulations)
    print(f"Running group-level permutation test ({n_simulations} iterations × {n_subjects} subjects)...")

    for i in range(n_simulations):
        null_corrs = np.empty(n_subjects)
        for j, (drv, tgt) in enumerate(subject_pairs):
            surrogate = generate_surrogate_timeseries(tgt)
            null_corrs[j] = evaluate_association(drv, surrogate, method=method, max_lag=max_lag)
        null_distribution[i] = np.mean(null_corrs)

    p_value = np.sum(np.abs(null_distribution) >= np.abs(real_group_corr)) / n_simulations
    p_val_display = "< 0.001" if p_value == 0 else f"{p_value:.4f}"
    print(f"[P-value]: {p_val_display} (based on {n_simulations} group-level surrogate simulations)")

    if plot:
        plt.figure(figsize=(8, 5))
        plt.hist(null_distribution, bins=50, alpha=0.7, color='gray',
                 label='Null Distribution (Phase-Randomized)')
        plt.axvline(x=real_group_corr, color='red', linestyle='--', linewidth=2,
                    label=f'Real Group Mean r = {real_group_corr:.3f}')
        plt.axvline(x=-real_group_corr, color='red', linestyle='--', linewidth=2, alpha=0.3)
        plt.title(f'Group-Level Permutation Test  (N={n_subjects})\nP-value = {p_val_display}')
        plt.xlabel('Mean Lagged Correlation (r)')
        plt.ylabel('Frequency')
        plt.legend()
        plt.show()

    return real_group_corr, p_value, null_distribution

def aggregate_group_spatial_maps(spatial_maps, mode='mean'):
    """
    Calculate an aggregate spatial map across a group of maps (e.g. subjects or components).
    
    Args:
        spatial_maps: list of ndarrays or a 2D array of shape (n_maps, n_voxels)
        mode: "mean", "sum", "max", "t-stat", or "z-score"
        
    Returns:
        aggregated_map: ndarray of shape (n_voxels,)
    """
    if not len(spatial_maps):
        return np.array([])
        
    maps_array = np.array([np.asarray(m).flatten() for m in spatial_maps])
    
    if mode == 'mean':
        return np.nanmean(maps_array, axis=0)
    elif mode == 'sum':
        return np.nansum(maps_array, axis=0)
    elif mode == 'max':
        return np.nanmax(maps_array, axis=0)
    elif mode == 'z-score':
        mean_map = np.nanmean(maps_array, axis=0)
        std_map = np.nanstd(maps_array, axis=0)
        return np.divide(mean_map, std_map, out=np.zeros_like(mean_map), where=std_map!=0)
    elif mode == 't-stat':
        mean_map = np.nanmean(maps_array, axis=0)
        std_map = np.nanstd(maps_array, axis=0)
        n = maps_array.shape[0]
        se_map = std_map / np.sqrt(n)
        return np.divide(mean_map, se_map, out=np.zeros_like(mean_map), where=se_map!=0)
    else:
        raise ValueError(f"Unknown mode: {mode}")

def generate_surrogate_spatial_map(spatial_map):
    """
    Generate a surrogate spatial map by shuffling voxel indices, preserving the value distribution
    but destroying spatial autocorrelation (structure).
    """
    m = np.asarray(spatial_map).flatten()
    valid_mask = ~np.isnan(m)
    surrogate = np.full_like(m, np.nan)
    valid_vals = m[valid_mask]
    np.random.shuffle(valid_vals)
    surrogate[valid_mask] = valid_vals
    
    # Reshape back to original if it was not 1D
    spatial_map_arr = np.asarray(spatial_map)
    if spatial_map_arr.ndim > 1:
        surrogate = surrogate.reshape(spatial_map_arr.shape)
    return surrogate

def validate_spatial_association(map1, map2, method='correlation', threshold=None, n_simulations=1000, plot=True):
    """
    Permutation test for spatial map similarity by shuffling voxels.
    """
    real_sim = evaluate_spatial_similarity(map1, map2, method=method, threshold=threshold)
    print(f"[Real Spatial {method.capitalize()}]: {real_sim:.4f}")

    null_distribution = np.zeros(n_simulations)
    print("Running spatial permutation test...")
    for i in range(n_simulations):
        surrogate_map2 = generate_surrogate_spatial_map(map2)
        null_distribution[i] = evaluate_spatial_similarity(map1, surrogate_map2, method=method, threshold=threshold)

    p_value = np.sum(np.abs(null_distribution) >= np.abs(real_sim)) / n_simulations
    p_val_display = "< 0.001" if p_value == 0 else f"{p_value:.4f}"
    print(f"[P-value]: {p_val_display} (based on {n_simulations} surrogate simulations)")

    if plot:
        plt.figure(figsize=(8, 5))
        plt.hist(null_distribution, bins=50, alpha=0.7, color='gray', label='Null Distribution')
        plt.axvline(real_sim, color='red', linestyle='--', linewidth=2, label=f'Real {method.capitalize()} ({real_sim:.4f})')
        plt.title(f"Null Distribution of Spatial {method.capitalize()} (Voxel Shuffling)\np-value = {p_val_display}")
        plt.xlabel(f"Spatial {method.capitalize()}")
        plt.ylabel("Frequency")
        plt.legend()
        plt.show()

    return real_sim, p_value, null_distribution

def validate_group_spatial_association(subject_pairs, method='correlation', threshold=None, n_simulations=1000, plot=True):
    """
    Group-level permutation test for spatial maps.
    
    Args:
        subject_pairs: list of (map1, map2) tuples, one per subject.
    """
    n_subjects = len(subject_pairs)

    real_sims = np.array([
        evaluate_spatial_similarity(m1, m2, method=method, threshold=threshold)
        for m1, m2 in subject_pairs
    ])
    
    if method == 'correlation':
        real_group_mean = np.mean(np.arctanh(np.clip(real_sims, -0.9999, 0.9999)))
        real_group_mean = np.tanh(real_group_mean)
    else:
        real_group_mean = np.mean(real_sims)
        
    print(f"[Real Group Mean Spatial {method.capitalize()}]: {real_group_mean:.4f}")

    null_distribution = np.zeros(n_simulations)
    print("Running group spatial permutation test...")
    for i in range(n_simulations):
        surrogate_sims = np.zeros(n_subjects)
        for sub_idx, (m1, m2) in enumerate(subject_pairs):
            surrogate_m2 = generate_surrogate_spatial_map(m2)
            surrogate_sims[sub_idx] = evaluate_spatial_similarity(m1, surrogate_m2, method=method, threshold=threshold)
            
        if method == 'correlation':
            null_distribution[i] = np.tanh(np.mean(np.arctanh(np.clip(surrogate_sims, -0.9999, 0.9999))))
        else:
            null_distribution[i] = np.mean(surrogate_sims)

    p_value = np.sum(np.abs(null_distribution) >= np.abs(real_group_mean)) / n_simulations
    p_val_display = "< 0.001" if p_value == 0 else f"{p_value:.4f}"
    print(f"[Group P-value]: {p_val_display} (based on {n_simulations} surrogate simulations)")

    if plot:
        plt.figure(figsize=(8, 5))
        plt.hist(null_distribution, bins=50, alpha=0.7, color='gray', label='Null Distribution')
        plt.axvline(real_group_mean, color='red', linestyle='--', linewidth=2, label=f'Real Mean {method.capitalize()} ({real_group_mean:.4f})')
        plt.title(f"Group-level Null Distribution of Spatial {method.capitalize()}\np-value = {p_val_display}")
        plt.xlabel(f"Mean Spatial {method.capitalize()}")
        plt.ylabel("Frequency")
        plt.legend()
        plt.show()

    return real_group_mean, p_value, null_distribution


def calculate_lagged_correlation(ts1, ts2, max_lag):
    if np.std(ts1) < 1e-8 or np.std(ts2) < 1e-8:
        return 0.0, 0, np.nan, np.nan

    n = len(ts1)
    best_r = 0.0
    best_lag = 0
    best_t1, best_t2 = ts1, ts2

    for lag in range(-max_lag, max_lag + 1):
        if lag < 0:
            t1, t2 = ts1[-lag:], ts2[:lag]
        elif lag > 0:
            t1, t2 = ts1[:-lag], ts2[lag:]
        else:
            t1, t2 = ts1, ts2
            
        if len(t1) < 3: continue
            
        # Variance could be zero after slicing
        if np.std(t1) < 1e-8 or np.std(t2) < 1e-8:
            continue

        r = np.corrcoef(t1, t2)[0, 1]
        if abs(r) > abs(best_r):
            best_r = r
            best_lag = lag
            best_t1, best_t2 = t1, t2

    sample_n = len(best_t1)
    if sample_n < 3: return best_r, best_lag, 1.0, sample_n

    # Ensure variance before corrcoef to avoid 0 autocorrelation
    if np.std(best_t1[:-1]) < 1e-8 or np.std(best_t1[1:]) < 1e-8:
        rho_1 = 0
    else:
        rho_1 = np.corrcoef(best_t1[:-1], best_t1[1:])[0, 1]
        
    if np.std(best_t2[:-1]) < 1e-8 or np.std(best_t2[1:]) < 1e-8:
        rho_2 = 0
    else:
        rho_2 = np.corrcoef(best_t2[:-1], best_t2[1:])[0, 1]
    
    n_eff = sample_n * ((1 - rho_1 * rho_2) / (1 + rho_1 * rho_2 + 1e-8)) # Add epsilon to prevent division by zero
    n_eff = max(min(n_eff, sample_n), 3)

    # Clip best_r to avoid invalid square root
    best_r = np.clip(best_r, -0.9999, 0.9999)
    t_stat = best_r * np.sqrt((n_eff - 2) / (1 - best_r**2))
    p_val = 2 * (1 - stats.t.cdf(abs(t_stat), df=n_eff - 2))

    return best_r, best_lag, p_val, n_eff



def batch_fdr_association_test(
    driver_data,
    target_data,
    sica_groups,
    target_extract_func,
    driver_extract_func=None,
    correlation_func=None,
    window_label='N/A',
    max_lag=3,
    alpha=0.05
):
    """
    Flexible batch dynamic network association FDR test.
    
    Args:
    - driver_data: Driver signal 1D (Time,) or 2D (Time, Comps).     shape   (Time,)   1D     (Time, Components)   2D    
    - target_data: Target base (Time, Comp) matrix or dFNC Tensor.     shape   (Time, Comp)          dFNC Tensor 
    - sica_groups: List of sICA subsets to test.
    - target_extract_func: Feature extraction function returning 1D series.    (target_data, sica_group)           1D      
    - driver_extract_func: Optional driver extraction function.    (driver_data, idx)    1D      
        - If 2D, defaults to driver_data[:, idx].
        - If 1D, use same driver for all iterations.
    - correlation_func: Optional correlation function.    (driver_tc, target_tc, max_lag)      
        - Must return (r, lag, p, n_eff).
        - Defaults to calculate_lagged_correlation if None.
    - window_label: Label for result table.
    - max_lag: Max lag steps.
    - alpha: FDR significance level.
    """
    # Set default functions
    if correlation_func is None:
        correlation_func = calculate_lagged_correlation
    
    # Check driver dimensions
    driver_arr = np.asarray(driver_data)
    if driver_arr.ndim == 1:
        is_1d_driver = True
        num_drivers = 1
    elif driver_arr.ndim == 2:
        is_1d_driver = False
        num_drivers = driver_arr.shape[1]
    else:
        raise ValueError(f"Unsupported driver_data dimensions. Expected 1D or 2D.")
    
    # Default driver_extract_func
    if driver_extract_func is None:
        if is_1d_driver:
            def driver_extract_func(data, idx):
                return np.asarray(data).ravel()
        else:
            def driver_extract_func(data, idx):
                return np.asarray(data)[:, idx]
    
    results = []

    # Core loop
    for driver_idx in range(num_drivers):
        driver_tc = driver_extract_func(driver_data, driver_idx)
        
        for sica_group in sica_groups:
            # Dynamically invoke func to get target series
            target_tc = target_extract_func(target_data, sica_group)
            
            # Compute correlation
            r_val, lag, p_val, n_eff = correlation_func(driver_tc, target_tc, max_lag)
            
            results.append({
                'Window': window_label,
                'Driver_Idx': driver_idx if not is_1d_driver else -1,
                'sICA_Group': tuple(sica_group),
                'Lag': lag,
                'R_value': r_val,
                'Effective_N': round(n_eff, 1) if not np.isnan(n_eff) else np.nan,
                'P_uncorr': p_val
            })

    # 2. Convert to DataFrame 
    df_results = pd.DataFrame(results)
    if df_results.empty: return df_results

    # 3. Execute FDR correction
    print(f"Applying FDR correction for {len(df_results)} pairs...")
    df_results['Q_value (FDR)'] = np.nan
    df_results['Significant'] = False
    
    valid_mask = df_results['P_uncorr'].notna()
    
    if valid_mask.sum() > 0:
        valid_pvals = df_results.loc[valid_mask, 'P_uncorr']
        rejected, q_values = fdrcorrection(valid_pvals, alpha=alpha, method='indep')
        df_results.loc[valid_mask, 'Q_value (FDR)'] = q_values
        df_results.loc[valid_mask, 'Significant'] = rejected
    else:
        print("Warning: All P-values are NaN, skipping FDR.")

    # 4. Sort results by significance and effect size
    df_results['Abs_R'] = df_results['R_value'].abs()
    df_results = df_results.sort_values(by=['Significant', 'Abs_R'], ascending=[False, False]).drop(columns=['Abs_R'])
    df_results = df_results.reset_index(drop=True)

    # 5. Print statistical summary
    sig_count = df_results['Significant'].sum()
    print("-" * 50)
    print(f"Total pairs tested: {len(df_results)}")
    print(f"Significant pairs (FDR q < {alpha}): {sig_count}")
    print("-" * 50)

    if sig_count > 0:
        print("\nTop 10 Significant Associations:")
        display_cols = ['Window', 'Driver_Idx', 'sICA_Group', 'Lag', 'R_value', 'Effective_N', 'P_uncorr', 'Q_value (FDR)']
        print(df_results[df_results['Significant']].head(10)[display_cols].to_string(index=False, float_format=lambda x: f"{x:.4f}" if isinstance(x, float) else x))

    return df_results


def find_k_with_silhouette(data, max_k=10):
    """
    Find best KMeans k using Silhouette Score.
    Suitable for high-dim autocorrelated dFNC sliding windows to avoid overfitting.
    """
    best_k = 2
    best_score = -1
    scores = []
    
    # Silhouette coefficient requires k >= 2
    for k in range(2, max_k + 1):
        kmeans = KMeans(n_clusters=k, random_state=42, n_init='auto').fit(data)
        score = silhouette_score(data, kmeans.labels_)
        scores.append((k, score))
        print(f"k={k}, Silhouette Score={score:.4f}")
        
        if score > best_score:
            best_score = score
            best_k = k
            
    return best_k, scores

def cluster_dfnc_kmeans(features, n_components, n_states=None, max_k=10):
    """
    KMeans cluster dFNC features and reshape centroids to symmetric matrices.
    If n_states is None, optimally select using Silhouette Score.
    
    Args:
        features: Extracted dFNC edge features shape (n_windows, n_features)
        n_components: Number of ICA brain components
        n_states: Specified number of states/centroids. If None, auto-searched.
        max_k: Max k to explore for Silhouette Score
        
    Returns:
        state_labels: State labels per time window
        reconstructed_centroids: Matrix shaped centroids
        n_states: Number of final states
        kmeans_model: Trained KMeans model
    """
    if n_states is None:
        print("Finding optimal k using Silhouette Score...")
        n_states, silhouette_scores = find_k_with_silhouette(features, max_k=max_k)
        print(f"Optimal number of states selected: {n_states}")
        
    kmeans_model = KMeans(n_clusters=n_states, random_state=42, n_init='auto')
    kmeans_model.fit(features)
    state_labels = kmeans_model.labels_
    state_centroids = kmeans_model.cluster_centers_
    
    # Reshape 1D centroid to 2D symmetric matrix
    iu = np.triu_indices(n_components, k=1)
    reconstructed_centroids = np.zeros((n_states, n_components, n_components))
    for i in range(n_states):
        reconstructed_centroids[i][iu] = state_centroids[i]
        # Assign symmetric values and set diagonal to 1
        reconstructed_centroids[i] = reconstructed_centroids[i] + reconstructed_centroids[i].T
        np.fill_diagonal(reconstructed_centroids[i], 1)

    return state_labels, reconstructed_centroids, n_states, kmeans_model

def run_sICA(data, n_components, random_state=42):
    """
    Run Spatial ICA (sICA) using FastICA.
    Extract spatially independent brain networks (resting-state spatial ICA).
    
    Args:
        data: 2D array of shape (n_timepoints, n_voxels).   flattened temporal dimension fMRI data.
        n_components: int, Number of independent components.
        random_state: Random state for reproducibility.
        
    Returns:
        timecourses: array of shape (n_timepoints, n_components)  Time courses (mixing matrix).
        spatial_maps: array of shape (n_components, n_voxels)  Independent spatial maps.
    """
    # Spatial ICA: Samples=Voxels, Features=Time. We seek spatially independent sources.
    data_t = data.T  # Transpose to shape: (n_voxels, n_timepoints)
    
    ica = FastICA(n_components=n_components, random_state=random_state)
    spatial_maps_t = ica.fit_transform(data_t)  # shape: (n_voxels, n_components)  These are the independent spatial maps
    timecourses_t = ica.components_            # shape: (n_components, n_timepoints) Corresponding temporal features
    
    timecourses = timecourses_t.T              # shape: (n_timepoints, n_components)
    spatial_maps = spatial_maps_t.T            # shape: (n_components, n_voxels)
    
    return timecourses, spatial_maps

def run_tICA(data, n_components, random_state=42):
    """
    Run Temporal ICA (tICA) using FastICA.
    Extract temporally independent components.
    
    Args:
        data: 2D array of shape (n_timepoints, n_voxels). 
        n_components: int, Number of independent components.
        random_state: Random state.
        
    Returns:
        timecourses: array of shape (n_timepoints, n_components)  Independent temporal sources.
        spatial_maps: array of shape (n_components, n_voxels)  Corresponding spatial maps.
    """
    ica = FastICA(n_components=n_components, random_state=random_state)
    
    # Temporal ICA: Samples=Time, Features=Voxels. We seek temporally independent sources.
    # FastICA.fit_transform() Extract independent temporal sources
    timecourses = ica.fit_transform(data)      # shape: (n_timepoints, n_components) Independent timecourses
    spatial_maps = ica.components_             # shape: (n_components, n_voxels) Spatial activation weights
    
    return timecourses, spatial_maps

def run_group_ICA(subject_data_list, n_components, mode='spatial', pca1_components=None, random_state=42):
    """
    Unified Group ICA (spatial or temporal modes).
    Shows mathematical equivalence of spatial and temporal ICA by shared rotating logic,
    merely swapping observation dimensions and target features.
    
    Includes classic 4-step reduction/back-reconstruction:
    1. Individual PCA (compress noise in non-target dimensions)
    2. Group feature concat & Group PCA
    3. Group FastICA independent separation
    4. Dual Regression for individual-specific spatial maps & timecourses
    
    Args:
        subject_data_list: List of 2D arrays, Each item shape (n_timepoints, n_voxels).
        n_components: Number of target components to extract.
        mode: Mode: 'spatial' (default, RS-fMRI) or 'temporal' (naturalistic fMRI).
        pca1_components: Level of 1st-stage compression.
    """
    num_subjects = len(subject_data_list)
    n_timepoints, n_voxels = subject_data_list[0].shape
    
    # Note: Processed step.
    if mode == 'spatial':
        D_preserve, D_reduce = n_voxels, n_timepoints
        work_data_list = subject_data_list  # Shape: (T, V)
    elif mode == 'temporal':
        D_preserve, D_reduce = n_timepoints, n_voxels
        work_data_list = [d.T for d in subject_data_list] # Shape: (V, T)
    else:
        raise ValueError("mode must be 'spatial' or 'temporal'")
        
    if pca1_components is None:
        pca1_components = max(n_components * 2, min(50, D_reduce - 1))
        
    print(f"\n=======================================================")
    print(f"��� Starting Group ICA joint modeling (Subjs: {num_subjects})")
    print(f"��� Components: {n_components} | Target dimension: {D_preserve}")
    print(f"=======================================================")
    
    # ---------------------------------------------------------
    # [Step 1] [Step 1] Individual-level compression
    # ---------------------------------------------------------
    print("\n[Step 1] Run Subject-level PCA (filter noise in dimensions)...")
    reduced_subjects = []
    
    for i, data in enumerate(work_data_list):
        pca = PCA(n_components=pca1_components, svd_solver='randomized', random_state=random_state)
        pca.fit(data)
        sub_pca_basis = pca.components_  # shape: (pca1_components, D_preserve)
        reduced_subjects.append(sub_pca_basis)
        
        if i == 0:
            print(f"Note: Processed step.")
            print(f"Note: Processed step.")

    # ---------------------------------------------------------
    # [Step 2] [Step 2] Group-level feature concat & PCA
    # ---------------------------------------------------------
    print("\n[Step 2] Run Group-level PCA (extract shared group basis)...")
    group_concat = np.vstack(reduced_subjects) 
    print(f"        Concatenated group matrix shape: {group_concat.shape}")
    
    group_pca = PCA(n_components=n_components, svd_solver='randomized', random_state=random_state)
    group_pca.fit(group_concat)
    group_basis = group_pca.components_  # shape: (n_components, D_preserve)
    print(f"        Group basis matrix after PCA shape: {group_basis.shape}")

    # ---------------------------------------------------------
    # [Step 3] [Step 3] Group-level decoupling
    # ---------------------------------------------------------
    print(f"\n[Step 3] Run Group FastICA (maximize non-gaussian independence)...")
    # ICA seeks column independence across rows; traversing target dim.
    group_basis_t = group_basis.T  # shape: (D_preserve, n_components)
    
    ica = FastICA(n_components=n_components, max_iter=500, random_state=random_state)
    group_indep_t = ica.fit_transform(group_basis_t) # shape: (D_preserve, n_components)
    group_ica_basis = group_indep_t.T                # shape: (n_components, D_preserve)
    
    print(f"        Group ICA Group ICA final shared basis matrix shape: {group_ica_basis.shape}")

    # ---------------------------------------------------------
    # [Step 4] [Step 4] Dual Regression
    # ---------------------------------------------------------
    print("\n[Step 4] Run Dual Regression (derive subject-specific maps and timecourses)...")
    subject_results = []
    group_basis_pinv = np.linalg.pinv(group_ica_basis) # shape: (D_preserve, n_components)
    
    for i, data in enumerate(work_data_list):
        # 1st regression: derive spatial/temporal weights based on shared basis
        # Data (D_reduce, D_preserve) = W (D_reduce, K) @ GroupBasis (K, D_preserve)
        W = data @ group_basis_pinv # shape: (D_reduce, n_components)
        
        # 2nd regression: derive subject-specific sources based on weights
        # Data (D_reduce, D_preserve) = W (D_reduce, K) @ SubBasis (K, D_preserve)
        W_pinv = np.linalg.pinv(W)
        SubBasis = W_pinv @ data # shape: (n_components, D_preserve)
        
        # Format results to ensure consistent interfaces independent of transposes,
        # always maintaining: timecourses=(T, K), spatial_maps=(K, Voxel)
        if mode == 'spatial':
            sub_tc, sub_sm = W, SubBasis
        else: # mode == 'temporal'
            sub_tc, sub_sm = SubBasis.T, W.T
            
        subject_results.append({'timecourses': sub_tc, 'spatial_maps': sub_sm})
        if i == 0:
            print(f"Note: Processed step.")
            print(f"Note: Processed step.")
            
    print(f"✅ Group {mode.capitalize()} ICA Group ICA pipeline formally completed!\n=======================================================\n")
    
    # Return final decoupled matrices
    return group_ica_basis if mode == 'spatial' else group_ica_basis.T, subject_results



def plot_ica_3d(ica_map_nifti, threshold=2.5, title="ICA Component", display_mode='lyrz'):
    """
    Plot 3D ICA components with Nilearn glass brain.
    
    Args:
        ica_map_nifti: Nilearn-compatible Nifti image.
                       If numpy array, convert to Nifti using new_img_like().
        threshold: Threshold for background noise. Default > 2.5 z-score.
        title: Image title.
        display_mode: Display mode. Default 'lyrz' (multiview).
                      Common options: 'z', 'x', 'ortho', 
                      'lyrz' (multiview 3D).
    """
    display = plotting.plot_glass_brain(
        ica_map_nifti,
        threshold=threshold,
        display_mode=display_mode,
        plot_abs=False,        # Don't use abs to distinguish pos/neg correlations (red/blue)
        colorbar=True,         # Show colorbar
        title=title,           
        cmap='cold_hot'        # Common cold_hot map for co/anti-activations
    )
    plt.show()
    return display

def view_ica_interactive_3d(ica_map_nifti, threshold=2.5, bg_img='MNI152'):
    """
    Render Nilearn WebGL 3D interactive model in Jupyter!
    Check ICA clusters from all angles interactively.
    """
    view = plotting.view_img(
        stat_map_img=ica_map_nifti, 
        threshold=threshold, 
        bg_img=bg_img, 
        cmap='cold_hot',
        symmetric_cmap=True,
        title="Interactive 3D ICA Viewer"
    )
    return view  # Return view to display 3D model

def extract_spatial_maps_with_mask(group_comp_img, template_img):
    """
    Extract 4D ICA images with MNI152 mask to 2D arrays & align.
    """
    
    gm_mask = datasets.load_mni152_brain_mask()
    mask_resampled = resample_to_img(gm_mask, group_comp_img, interpolation='nearest')
    template_resampled = resample_to_img(template_img, group_comp_img, interpolation='continuous')

    masker = NiftiMasker(mask_img=mask_resampled).fit()
    gift_data = masker.transform(group_comp_img)
    template_data = masker.transform(template_resampled) 
    
    return gift_data, template_data

def get_neuromark_1_0_labels(label_txt_path):
    """
    Parse Neuromark 1.0 labels to pandas DataFrame.
    """
    import pandas as pd
    domain_mapping = {}
    with open(label_txt_path, 'r') as f:
        for line in f:
            parts = [p.strip() for p in line.strip().split(',')]
            if len(parts) > 1:
                domain = parts[0]
                for idx_str in parts[1:]:
                    if idx_str:
                        domain_mapping[int(idx_str)] = domain

    labels_data = []
    for i in range(53):
        idx = i + 1
        domain = domain_mapping.get(idx, 'Unknown')
        labels_data.append({
            'Volume_0based': i,
            'Index': idx,
            'NetworkName': f"{domain}_{idx}" if domain != 'Unknown' else f"Unknown_{idx}",
            'Domain': domain
        })
    return pd.DataFrame(labels_data)

def match_ica_to_template(ica_spatial_maps, template_maps):
    """
    Match ICA spatial maps to templates using spatial Pearson r.
    
    Args:
        ica_spatial_maps: shape (n_components, n_voxels) ICA spatial maps.
        template_maps: shape (n_templates, n_voxels) Template spatial maps.
    Returns:
        matched_indices: shape (n_components,) Best template index list for each ICA component.
        match_scores: shape (n_components,)Corresponding max Pearson r values.
    """
    import numpy as np
    n_components = ica_spatial_maps.shape[0]
    n_templates = template_maps.shape[0]
    
    matched_indices = np.zeros(n_components, dtype=int)
    match_scores = np.zeros(n_components)
    
    for i in range(n_components):
        corrs = []
        for j in range(n_templates):
            # 1D Pearson r is off-diagonal item of corrcoef matrix
            c = np.corrcoef(ica_spatial_maps[i], template_maps[j])[0, 1]
            corrs.append(c)
        
        best_idx = np.argmax(np.abs(corrs))
        matched_indices[i] = best_idx
        match_scores[i] = corrs[best_idx]
        
    return matched_indices, match_scores

def plot_ica_component(ica_component_map, title="ICA Component", display_mode='z'):
    """
    Plot solitary Nilearn 3D brain map slice.
    
    Args:
        ica_component_map: Nilearn Nifti 3D image object (   group_comp_img.slicer[..., idx])
        title: Title
        display_mode: Display mode, default 'z'
    """
    import matplotlib.pyplot as plt
    plotting.plot_stat_map(ica_component_map, title=title, display_mode=display_mode)
    plt.show()

def plot_template(template_map, title="Template Network", display_mode='z'):
    """
    Plot solitary Nilearn 3D brain map slice.
    
    Args:
        template_map: Nilearn Nifti 3D image object (   template_img.slicer[..., idx])
        title: Title
        display_mode: Display mode, default 'z'
    """
    import matplotlib.pyplot as plt
    plotting.plot_stat_map(template_map, title=title, display_mode=display_mode)
    plt.show()

# ==========================================
# Subject Data I/O Helpers
# ==========================================

def get_subject_tc_files(data_dir, session_name):
    """
    Locate and return paired sICA/tICA subject timecourse NIfTI files for a session.

    Args:
        data_dir: Path or str to the root data directory.
        session_name: e.g. 'Part1' or 'Part2'.

    Returns:
        (sica_files, tica_files) as sorted lists of Path objects.

    Raises:
        FileNotFoundError: if the expected output folders do not exist.
    """
    data_dir = Path(data_dir)
    sica_folder = data_dir / f"{session_name}_sICA_output"
    tica_folder = data_dir / f"{session_name}_tICA_output"

    if not sica_folder.exists() or not tica_folder.exists():
        raise FileNotFoundError(
            f"Expected folders not found: {sica_folder} / {tica_folder}")

    sica_files = sorted(list(sica_folder.glob("*_sub*_timecourses_ica_s1_.nii")))
    tica_files = sorted(list(tica_folder.glob("*_sub*_timecourses_ica_s1_.nii")))
    return sica_files, tica_files


def load_subject_timecourse(filepath, clean=True, **clean_kwargs):
    """
    Load a subject's ICA timecourse from a NIfTI file, optionally apply
    detrending + bandpass + z-score cleaning via ``clean_timecourse``.

    Args:
        filepath: Path or str to a .nii timecourse file.
        clean: If True (default), apply ``clean_timecourse`` after loading.
        **clean_kwargs: Forwarded to ``clean_timecourse`` (low_pass, high_pass, tr).

    Returns:
        ndarray of shape (n_timepoints, n_components).
    """
    tc = nib.load(str(filepath)).get_fdata().squeeze()
    if clean:
        tc = clean_timecourse(tc, **clean_kwargs)
    return tc


def flatten_label_map(label_map):
    """
    Flatten a domain label map ``{domain: [component_indices]}`` into an
    ordered index list and a parallel human-readable label list.

    Args:
        label_map: dict, e.g. ``{'AU': [7, 11], 'VI': [5, 4, 2]}``.

    Returns:
        (keep_indices, labels) where *labels* are ``'Domain-CIndex'`` strings,
        e.g. ``([7, 11, 5, 4, 2], ['AU-C7', 'AU-C11', 'VI-C5', ...])``
    """
    keep_indices = []
    labels = []
    for domain, indices in label_map.items():
        for comp in indices:
            keep_indices.append(comp)
            labels.append(f"{domain}-C{comp}")
    return keep_indices, labels


# ==========================================
# dFNC Feature Extraction / Reconstruction
# ==========================================

def extract_dfnc_features(dfnc_tensor):
    """
    Extract upper-triangle elements from a 3-D dFNC tensor as flat feature
    vectors suitable for clustering (e.g. KMeans).

    Args:
        dfnc_tensor: ndarray of shape (n_windows, n_components, n_components).

    Returns:
        2-D ndarray of shape (n_windows, n_features) where
        ``n_features = n_components * (n_components - 1) / 2``.
    """
    n_comp = dfnc_tensor.shape[1]
    iu = np.triu_indices(n_comp, k=1)
    return dfnc_tensor[:, iu[0], iu[1]]


def reconstruct_centroids(centroids, n_components):
    """
    Reconstruct symmetric correlation matrices from flattened upper-triangle
    centroid vectors (the inverse of ``extract_dfnc_features``).

    Args:
        centroids: 2-D ndarray of shape (n_states, n_features) — typically
                   ``KMeans.cluster_centers_``.
        n_components: int, the number of ICA components (matrix side length).

    Returns:
        ndarray of shape (n_states, n_components, n_components) with diagonal = 1.
    """
    n_states = centroids.shape[0]
    iu = np.triu_indices(n_components, k=1)
    out = np.zeros((n_states, n_components, n_components))
    for i in range(n_states):
        out[i, iu[0], iu[1]] = centroids[i]
        out[i, iu[1], iu[0]] = centroids[i]
        np.fill_diagonal(out[i], 1.0)
    return out


# ==========================================
# State Matrix Helpers
# ==========================================

def build_state_matrix(state_labels, subject_lengths):
    """
    Split a concatenated 1-D vector of group state labels back into a
    per-subject matrix with NaN-padding for unequal lengths.

    Args:
        state_labels: 1-D array of length ``sum(subject_lengths)``.
        subject_lengths: list/array of per-subject window counts.

    Returns:
        ndarray of shape (n_subjects, max_length), padded with ``np.nan``.
    """
    n_subjects = len(subject_lengths)
    max_len = max(subject_lengths)
    matrix = np.full((n_subjects, max_len), np.nan)
    start = 0
    for i, length in enumerate(subject_lengths):
        matrix[i, :length] = state_labels[start:start + length]
        start += length
    return matrix


def build_state_probability_matrix(state_matrix, n_states):
    """
    Compute per-timepoint state occurrence probability across subjects.

    Args:
        state_matrix: (n_subjects, max_time) array from ``build_state_matrix``.
        n_states: total number of discrete states.

    Returns:
        ndarray of shape (n_states, max_time) with values in [0, 1].
    """
    max_len = state_matrix.shape[1]
    prob = np.zeros((n_states, max_len))
    for t in range(max_len):
        col = state_matrix[:, t]
        valid = col[~np.isnan(col)]
        if len(valid) > 0:
            for k in range(n_states):
                prob[k, t] = np.sum(valid == k) / len(valid)
    return prob

def load_label_maps(json_path, session_name):
    """
    Load curated sICA/tICA domain label maps from a JSON configuration file.

    Args:
        json_path: Path or str to a JSON file keyed by session name, e.g.::

            { "Part1": { "sica_map": {...}, "tica_map": {...} }, ... }

        session_name: Key to look up (e.g. 'Part1', 'Part2').

    Returns:
        (sica_map, tica_map) where each is a dict {domain: [component_indices]}.

    Raises:
        FileNotFoundError: if *json_path* does not exist.
        KeyError: if *session_name* is not present in the file.
    """
    with open(str(json_path), 'r', encoding='utf-8') as f:
        all_maps = json.load(f)
    if session_name not in all_maps:
        raise KeyError(
            f"Session '{session_name}' not found in {json_path}. "
            f"Available sessions: {list(all_maps.keys())}")
    session = all_maps[session_name]
    return session['sica_map'], session['tica_map']


def get_domain_bounds_and_ticks(label_map):
    """
    Calculate grid boundaries and label ticks given a domain label map dictionary.
    Returns: dom_names, dom_bounds, dom_ticks
    """
    dom_names = list(label_map.keys())
    dom_bounds = [0]
    for k in dom_names:
        dom_bounds.append(dom_bounds[-1] + len(label_map[k]))
    dom_ticks = [(dom_bounds[i] + dom_bounds[i+1]) / 2 for i in range(len(dom_names))]
    return dom_names, dom_bounds, dom_ticks


def plot_domain_heatmaps(reconstructed_centroids, label_map, title_prefix="State", cmap='RdBu_r', vmin=-0.8, vmax=0.8):
    """
    Plot K-Means state centroids as a series of heatmaps with domain boundaries.
    """
    n_states = reconstructed_centroids.shape[0]
    dom_names, dom_bounds, dom_ticks = get_domain_bounds_and_ticks(label_map)
    
    fig, axes = plt.subplots(1, n_states, figsize=(5 * n_states, 4))
    if n_states == 1:
        axes = [axes]
        
    for i in range(n_states):
        ax = axes[i]
        sns.heatmap(reconstructed_centroids[i],
                    ax=ax, cmap=cmap, vmin=vmin, vmax=vmax,
                    cbar=(i == n_states - 1))
        
        for b in dom_bounds[1:-1]:
            ax.axhline(b, color='white', lw=1.5)
            ax.axvline(b, color='white', lw=1.5)
            
        ax.set_xticks(dom_ticks)
        ax.set_xticklabels(dom_names, rotation=45, ha='right', fontsize=12)
        ax.set_yticks(dom_ticks)
        ax.set_yticklabels(dom_names, rotation=0, fontsize=12)

        ax.set_title(f"{title_prefix} {i+1}", fontsize=14)

    plt.tight_layout()
    plt.show()

def evaluate_kmeans_scores(features, k_range=range(2, 10), sample_size=5000, random_state=42):
    """
    Evaluate K-Means clustering for a range of k values using Davies-Bouldin Index
    and Silhouette Score.
    
    Args:
        features: 2-D ndarray of shape (n_samples, n_features)
        k_range: iterable of k values to test
        sample_size: int, sample size for silhouette_score to speed up computation
        random_state: int, random seed
        
    Returns:
        (db_scores, sil_scores): Lists of scores corresponding to k_range
    """
    db_scores = []
    sil_scores = []
    for k in k_range:
        km = KMeans(n_clusters=k, random_state=random_state, n_init=10)
        labels = km.fit_predict(features)
        db_scores.append(davies_bouldin_score(features, labels))
        sil_scores.append(silhouette_score(features, labels, sample_size=sample_size, random_state=random_state))
    return db_scores, sil_scores


def plot_state_transitions(state_matrix, n_states, human_bounds=None, title="State Transitions Over Time"):
    """
    Plot a heatmap of state transitions across all subjects over time.
    
    Args:
        state_matrix: 2-D ndarray of shape (n_subjects, max_time)
        n_states: int, total number of states (for colormap scaling)
        human_bounds: list of ints, x-axis vertical lines to draw (optional)
        title: str, title of the plot
    """
    plt.figure(figsize=(15, 6))
    cmap = plt.get_cmap("tab20", n_states)
    sns.heatmap(state_matrix, cmap=cmap, 
                cbar_kws={'ticks': np.arange(n_states) + 0.5, 'label': 'State'})

    if human_bounds is not None:
        for hb in human_bounds:
            plt.axvline(x=hb, color='red', linestyle='--', alpha=0.8, linewidth=1.5)

    # Center the colorbar labels
    plt.gcf().axes[-1].set_yticklabels(np.arange(n_states))

    plt.title(title)
    plt.xlabel("Time Window")
    plt.ylabel("Subject Index")
    plt.tight_layout()
    plt.show()


def plot_state_probabilities(prob_matrix, n_states, human_bounds=None, title="State Probability Over Time"):
    """
    Plot a heatmap of state occurrence probabilities over time.
    
    Args:
        prob_matrix: 2-D ndarray of shape (n_states, max_time)
        n_states: int, total number of states
        human_bounds: list of ints, x-axis vertical lines to draw (optional)
        title: str, title of the plot
    """
    plt.figure(figsize=(15, 4))
    sns.heatmap(prob_matrix, cmap="YlGnBu", cbar_kws={'label': 'Probability'})

    if human_bounds is not None:
        for hb in human_bounds:
            plt.axvline(x=hb, color='red', linestyle='--', alpha=0.8, linewidth=1.5)

    plt.yticks(np.arange(n_states) + 0.5, np.arange(n_states), rotation=0)
    plt.title(title)
    plt.xlabel("Time Window")
    plt.ylabel("State")
    plt.tight_layout()
    plt.show()


def extract_dynamics_for_pair(
    driver_tc, target_tc,
    driver_idx, target_group_indices,
    window_size,
    dynamics_metric='internal_coherence',
    **metric_kwargs
):
    """
    Extracts the 1D timecourses for the driver (tICA) and target (sICA group) for a specific pair.
    
    Args:
        driver_tc: 2D array of driver timecourses
        target_tc: 2D array of target timecourses
        driver_idx: int, index of the driver component in driver_tc
        target_group_indices: list of ints, indices of the target components in target_tc
        window_size: int, size of sliding window
        dynamics_metric: str, 'internal_coherence', 'covariance', 'degree_centrality', or 'coactivation'
        **metric_kwargs: additional arguments for the metric computations, such as:
            - coherence_mode: 'abs', 'positive', 'negative', 'raw'
            - centrality_corr_type: 'positive', 'absolute', 'all'
            - centrality_type: 'degree', 'eigenvector'
            - coactivation_mode: 'mean', 'sum', 'pca'
        
    Returns:
        driver: 1D array of the tICA driver dynamics
        target_dynamics: 1D array of the sICA target dynamics
    """
    driver_mode = metric_kwargs.get('driver_mode', 'envelope_variance')
    
    if driver_mode == 'envelope_variance':
        driver_env = compute_envelope(driver_tc)
        aligned_driver_feat = window_variance(driver_env, window_size=window_size)
    elif driver_mode == 'envelope_mean':
        driver_env = compute_envelope(driver_tc)
        aligned_driver_feat = window_mean(driver_env, window_size=window_size)
    elif driver_mode == 'variance':
        aligned_driver_feat = window_variance(driver_tc, window_size=window_size)
    elif driver_mode == 'mean':
        aligned_driver_feat = window_mean(driver_tc, window_size=window_size)
    elif driver_mode == 'raw_trimmed':
        aligned_driver_feat = driver_tc[window_size - 1:]
    else:
        raise ValueError(f"Unknown driver_mode: {driver_mode}")
        
    driver = aligned_driver_feat[:, driver_idx]
    
    if dynamics_metric == 'internal_coherence':
        coherence_mode = metric_kwargs.get('coherence_mode', 'abs')
        dfnc_tensor = compute_dfnc(window_size=window_size, ica_tc=target_tc)
        target_dynamics = compute_network_coherence(dfnc_tensor, target_group_indices, mode=coherence_mode, is_fisher_z=True)
    elif dynamics_metric == 'covariance':
        coherence_mode = metric_kwargs.get('coherence_mode', 'abs')
        dcov_tensor = compute_dfnc_covariance(window_size=window_size, ica_tc=target_tc)
        target_dynamics = compute_network_coherence(dcov_tensor, target_group_indices, mode=coherence_mode, is_fisher_z=False)
    elif dynamics_metric == 'degree_centrality':
        corr_type = metric_kwargs.get('centrality_corr_type', 'positive')
        cen_type = metric_kwargs.get('centrality_type', 'degree')
        dfnc_tensor = compute_dfnc(window_size=window_size, ica_tc=target_tc)
        centrality_seq = compute_centrality_sequence(dfnc_tensor, corr_type=corr_type, centrality_type=cen_type)
        target_dynamics = np.array([
            np.mean([centrality_seq[win_idx][node] for node in target_group_indices])
            for win_idx in range(len(centrality_seq))
        ])
    elif dynamics_metric == 'coactivation':
        coact_mode = metric_kwargs.get('coactivation_mode', 'mean')
        target_mode = metric_kwargs.get('target_mode', 'variance')
        
        if target_mode == 'variance':
            aligned_target_feat = window_variance(target_tc, window_size=window_size)
        elif target_mode == 'mean':
            aligned_target_feat = window_mean(target_tc, window_size=window_size)
        elif target_mode == 'envelope_variance':
            target_env = compute_envelope(target_tc)
            aligned_target_feat = window_variance(target_env, window_size=window_size)
        elif target_mode == 'envelope_mean':
            target_env = compute_envelope(target_tc)
            aligned_target_feat = window_mean(target_env, window_size=window_size)
        elif target_mode == 'raw_trimmed':
            aligned_target_feat = target_tc[window_size - 1:]
        else:
            raise ValueError(f"Unknown target_mode: {target_mode}")
            
        target_dynamics = aggregate_group_timecourses(aligned_target_feat, target_group_indices, mode=coact_mode)
    else:
        raise ValueError(f"Unknown DYNAMICS_METRIC: {dynamics_metric}")
        
    return driver, target_dynamics


def evaluate_all_network_associations(
    driver_tc, target_tc,
    driver_map, target_comp_subsets,
    window_size,
    dynamics_metric='internal_coherence',
    matching_method='lagged_correlation',
    max_lag_trs=5,
    **metric_kwargs
):
    """
    Computes associations (e.g., lagged correlation) between all specified driver components 
    and target dynamic groups for a single subject efficiently.
    
    This function precomputes the sliding-window features (like variance or dFNC) for both the 
    driver and target timecourses to minimize redundant calculations during the loop.

    Args:
        driver_tc (np.ndarray): 2D array of driver timecourses, shape (n_timepoints, n_driver_components).
                                Typically derived from tICA.
        target_tc (np.ndarray): 2D array of target timecourses, shape (n_timepoints, n_target_components).
                                Typically derived from sICA.
        driver_map (dict): A dictionary mapping driver domain names to their component indices.
                           Format: { 'DomainName': [idx1, idx2, ...] }.
        target_comp_subsets (list of tuples): A list containing all target component groups to be evaluated.
                                              Each tuple contains the indices of target components.
                                              Format: [(0,), (1, 2), (0, 1, 2), ...].
        window_size (int): The size of the sliding window (in TRs) used for extracting dynamic features.
        dynamics_metric (str): The metric used to evaluate target group dynamics. Supported options:
            - 'internal_coherence': Dynamic Functional Network Connectivity (dFNC, sliding Pearson r).
            - 'covariance': Sliding covariance instead of correlation.
            - 'degree_centrality': Sliding degree centrality within the target group.
            - 'coactivation': Group-level co-activation (e.g., aggregating target variances or means).
        matching_method (str): The method to evaluate the association between the driver and target dynamics.
            - 'lagged_correlation' (default): Finds the max Pearson correlation within `max_lag_trs`.
        max_lag_trs (int): The maximum number of TRs to shift when searching for the optimal lagged correlation.
        **metric_kwargs: Additional keyword arguments to customize feature extraction. 
                         CRITICAL parameters include:
            - driver_mode (str): How to extract features from the driver. 
                Options: 'envelope_variance' (default), 'envelope_mean', 'variance', 'mean', 'raw_trimmed'.
            - target_mode (str): How to extract base features from targets (ONLY applies when dynamics_metric='coactivation').
                Options: 'variance' (default), 'mean', 'envelope_variance', 'envelope_mean', 'raw_trimmed'.
            - coactivation_mode (str): How to aggregate target features into a group dynamic (ONLY for 'coactivation').
                Options: 'mean' (default), 'sum', 'pca', 'max'.
            - coherence_mode (str): How to process connectivity edges (ONLY for 'internal_coherence' or 'covariance').
                Options: 'abs' (default), 'positive', 'negative', 'raw'.

    Returns:
        dict: A dictionary containing the association scores for each pair.
              Keys are tuples: (driver_domain (str), driver_idx (int), target_group_indices (tuple)).
              Values are the association scores (e.g., maximum lagged correlation coefficient r).
    """
    # 1. Compute drivers
    driver_mode = metric_kwargs.get('driver_mode', 'mean')
    
    if driver_mode == 'envelope_variance':
        driver_env = compute_envelope(driver_tc)
        aligned_driver_feat = window_variance(driver_env, window_size=window_size)
    elif driver_mode == 'envelope_mean':
        driver_env = compute_envelope(driver_tc)
        aligned_driver_feat = window_mean(driver_env, window_size=window_size)
    elif driver_mode == 'variance':
        aligned_driver_feat = window_variance(driver_tc, window_size=window_size)
    elif driver_mode == 'mean':
        aligned_driver_feat = window_mean(driver_tc, window_size=window_size)
    elif driver_mode == 'raw_trimmed':
        aligned_driver_feat = driver_tc[window_size - 1:]
    else:
        raise ValueError(f"Unknown driver_mode: {driver_mode}")
    
    # 2. Precompute target base tensors to save time
    if dynamics_metric == 'internal_coherence':
        coherence_mode = metric_kwargs.get('coherence_mode', 'abs')
        dfnc_tensor = compute_dfnc(window_size=window_size, ica_tc=target_tc)
    elif dynamics_metric == 'covariance':
        coherence_mode = metric_kwargs.get('coherence_mode', 'abs')
        dcov_tensor = compute_dfnc_covariance(window_size=window_size, ica_tc=target_tc)
    elif dynamics_metric == 'degree_centrality':
        corr_type = metric_kwargs.get('centrality_corr_type', 'positive')
        cen_type = metric_kwargs.get('centrality_type', 'degree')
        dfnc_tensor = compute_dfnc(window_size=window_size, ica_tc=target_tc)
        centrality_seq = compute_centrality_sequence(dfnc_tensor, corr_type=corr_type, centrality_type=cen_type)
    elif dynamics_metric == 'coactivation':
        coact_mode = metric_kwargs.get('coactivation_mode', 'mean')
        target_mode = metric_kwargs.get('target_mode', 'variance')
        
        if target_mode == 'variance':
            aligned_target_feat = window_variance(target_tc, window_size=window_size)
        elif target_mode == 'mean':
            aligned_target_feat = window_mean(target_tc, window_size=window_size)
        elif target_mode == 'envelope_variance':
            target_env = compute_envelope(target_tc)
            aligned_target_feat = window_variance(target_env, window_size=window_size)
        elif target_mode == 'envelope_mean':
            target_env = compute_envelope(target_tc)
            aligned_target_feat = window_mean(target_env, window_size=window_size)
        elif target_mode == 'raw_trimmed':
            aligned_target_feat = target_tc[window_size - 1:]
        else:
            raise ValueError(f"Unknown target_mode: {target_mode}")
    else:
        raise ValueError(f"Unknown DYNAMICS_METRIC: {dynamics_metric}")

    results = {}
    
    # 3. Nested loop for all driver-target combinations
    for driver_domain, driver_indices in driver_map.items():
        for driver_idx in driver_indices:
            driver = aligned_driver_feat[:, driver_idx]
            
            for target_group_indices in target_comp_subsets:
                # For internal coherence/covariance, we need at least 2 components
                if dynamics_metric in ['internal_coherence', 'covariance'] and len(target_group_indices) < 2:
                    continue
                    
                # Compute target dynamics for this specific group
                if dynamics_metric == 'internal_coherence':
                    target_dynamics = compute_network_coherence(
                        dfnc_tensor, target_group_indices, mode=coherence_mode, is_fisher_z=True
                    )
                elif dynamics_metric == 'covariance':
                    target_dynamics = compute_network_coherence(
                        dcov_tensor, target_group_indices, mode=coherence_mode, is_fisher_z=False
                    )
                elif dynamics_metric == 'degree_centrality':
                    target_dynamics = np.array([
                        np.mean([centrality_seq[win_idx][node] for node in target_group_indices])
                        for win_idx in range(len(centrality_seq))
                    ])
                elif dynamics_metric == 'coactivation':
                    target_dynamics = aggregate_group_timecourses(
                        aligned_target_feat, target_group_indices, mode=coact_mode
                    )
                
                # Evaluate association
                score = evaluate_association(
                    driver, target_dynamics, 
                    method=matching_method, max_lag=max_lag_trs
                )
                
                key = (driver_domain, driver_idx, tuple(target_group_indices))
                results[key] = score
                
    return results

