import numpy as np


def sample_inhomogeneous_poisson_spikes(
    rate: np.ndarray, # Hz
    dt: float , # ms
    rng=np.random.default_rng(), 
):
    lmd = np.maximum(rate, 0.0) * (dt / 1000.0)
    
    return rng.poisson(lmd)


def binning_spikes(
    spikes: np.ndarray, 
    bin_duration: float, # ms
    dt: float, # ms
):
    bin_size = int(round(bin_duration / dt))
    
    T, N = spikes.shape
    T_valid = (T // bin_size) * bin_size
    spikes = spikes[:T_valid]

    binned_spikes = spikes.reshape(T_valid // bin_size, bin_size, N).sum(axis=1)
    
    return binned_spikes


def compute_fano_factor(
    spikes: np.ndarray, 
    bin_duration: float, # ms
    dt: float, # ms
):
    binned_spikes = binning_spikes(spikes, bin_duration, dt)
    mean = binned_spikes.mean(axis=0)
    variance = binned_spikes.var(axis=0, ddof=1)
    fano = np.divide(variance, mean, out=np.full_like(variance, np.nan), where=mean>0)
    
    return fano
