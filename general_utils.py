import numpy as np
from scipy.stats import norm, multivariate_normal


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


def gabor_2d(
    size: int, 
    wavelength: float, 
    sigma: float, 
    orientation_deg: float, 
    phase: float = 0.0, 
    aspect_ratio: float = 0.5, 
):
    """
    2D Gabor filter (with normalised) given the specified orientation.
    """
    theta = np.deg2rad(orientation_deg)
    
    xs = np.linspace(-(size-1)/2, (size-1)/2, size)
    X, Y = np.meshgrid(xs, xs)
    
    x_theta = X * np.cos(theta) + Y * np.sin(theta)
    y_theta = -X * np.sin(theta) + Y * np.cos(theta)
    
    envelope = np.exp(-(x_theta ** 2 + (aspect_ratio ** 2) * (y_theta ** 2)) / (2 * sigma ** 2))
    carrier = np.cos(2 * np.pi * x_theta / wavelength + phase)
    g = envelope * carrier
    g -= g.mean()
    norm = np.linalg.norm(g.ravel()) + 1e-12

    return (g / norm).astype(np.float64)


def gabor_2d_generic(
    theta: float, 
    sigma: float = 1.0, 
    lmd: float = 2.0, 
    psi: float = 0.0, 
    gamma: float = 1.0, 
    L: int = 16, 
):
    sigma_x = sigma
    sigma_y = sigma / gamma
    
    n_sigmas = 3
    
    x_max = sigma * n_sigmas
    y_max = sigma * n_sigmas
    x_min = -x_max
    y_min = -y_max
    xs = np.linspace(x_min, x_max, L)
    ys = np.linspace(y_min, y_max, L)
    
    x, y = np.meshgrid(xs, ys)
    x_theta = x * np.cos(theta) + y * np.sin(theta)
    y_theta = -x * np.sin(theta) + y * np.cos(theta)
    
    gaussian_envelope = np.exp(
        -0.5 * (x_theta ** 2 / sigma_x ** 2 + y_theta ** 2 / sigma_y ** 2)
    )
    cosine_grating = np.cos(2 * np.pi * x_theta / lmd + psi)
    
    gb = gaussian_envelope * cosine_grating
    gb /= np.linalg.norm(gb)

    return gb


def ring_orientations(
    n_units: int, 
    start_angle: float = -90.0, 
    end_angle: float = 90.0, 
):
    return np.linspace(start_angle, end_angle, n_units)


def construct_projective_fields(
    im_size: int, 
    n_units: int, 
    wavelength: float, 
    sigma: float, 
    phase: float = 0.0,
    aspect_ratio: float = 0.5, 
):
    orientations = ring_orientations(n_units)
    fs = [
        gabor_2d(
            size=im_size, 
            wavelength=wavelength,
            sigma=sigma,
            orientation_deg=orientation,
            phase=phase,
            aspect_ratio=aspect_ratio, 
        )
        for orientation in orientations
    ]
    A = np.stack([f.ravel() for f in fs], axis=1)
    return A, orientations


def construct_projective_fields_generic(
    im_size: int,
    n_units: int,
    sigma: float = 1.0, 
    lmd: float = 2.0, 
    psi: float = 0.0, 
    gamma: float = 1.0, 
):
    orientations = np.pi * np.arange(n_units) / n_units
    orientations_deg = 180.0 * np.arange(n_units) / n_units
    fs = [
        gabor_2d_generic(
            theta=orientation,
            sigma=sigma,
            lmd=lmd,
            psi=psi,
            gamma=gamma,
            L=im_size,
        )
        for orientation in orientations
    ]
    A = np.stack([f.ravel() for f in fs], axis=1)
    return A, orientations_deg


def circulant_prior_cov(
    orientations: np.ndarray, 
    rho_same: float = 0.6, 
    rho_orthogonal: float = -0.2, 
    kappa: float = 2.0, 
):  
    n_units = len(orientations)
    C = np.zeros((n_units, n_units), dtype=np.float64)
    for i in range(n_units):
        for j in range(n_units):
            delta = absolute_angular_difference_180(orientations[i], orientations[j]) / 90.0
            w = np.exp(-kappa * delta ** 2)
            C[i, j] = rho_orthogonal + (rho_same - rho_orthogonal) * w
    
    jitter = 1e-4
    C += jitter * np.eye(n_units)
    diagonal = np.sqrt(np.diag(C))
    C = C / diagonal[:, None] / diagonal[None, :]
    return C


def circulant_prior_cov_from_fourier(
    base: np.ndarray, 
    decay_length: float, 
    jitter: float = 0.01, 
):
    n_units = len(base)
    C = jitter * np.eye(n_units)
    for i in range(n_units):
        v = base[:, i]
        lmd = 20 * np.exp(-(i // 2) / decay_length)
        C += lmd * (np.outer(v, v))
    
    C = C - 0.25
    C = C * 4.0 / C[0, 0]
    return C


def get_fourier_basis(n_units: int):
    base = np.zeros((n_units, n_units))
    L = 2 * np.pi / n_units
    
    for j in range(n_units):
        f = j // 2
        if (j % 2) == 0:
            base[j, :] = np.cos(L * f * np.arange(n_units))
        else:
            base[j, :] = np.sin(L * f * np.arange(n_units))

        norm = np.linalg.norm(base[j])
        if norm != 0:
            base[j] /= norm
    
    return base.T


def absolute_angular_difference_180(angle1: float, angle2: float) -> float:
        diff = np.abs(angle1 - angle2)
        return np.minimum(diff, 180 - diff)
    
    
def convert_posterior_to_membrane_potentials(
    mu: np.ndarray, 
    Sigma: np.ndarray, 
    alpha: float, 
    beta: float, 
    gamma: float, 
    num_samples: int = 2000, 
):
    y = np.random.default_rng(0).multivariate_normal(
        mean=mu, cov=Sigma, size=(num_samples, ), 
    )
    u = alpha * np.power(np.maximum(y + beta, 0), gamma)
    
    u_mean = np.mean(u, axis=0)
    u_std = np.std(u, axis=0)
    u_cov = np.cov(u, rowvar=False)
    
    return u_mean, u_std, u_cov


def posterior_to_membrane_potential_nonlinearity(
    y: np.ndarray, 
    alpha: float, 
    beta: float, 
    gamma: float, 
):
    return alpha * np.power(np.maximum(y + beta, 0), gamma)


def estimate_membrane_potential_moments(
    xs: np.ndarray, 
    y_mu: np.ndarray, 
    y_std: np.ndarray, 
    y_cov: np.ndarray, 
    alpha: float, 
    beta: float, 
    gamma: float, 
):
    n_units = len(y_mu)
    n_points = len(xs)
    
    u_mu = np.zeros((n_units, ))
    u_var = np.zeros((n_units, ))
    u_cov = np.zeros((n_units, n_units))
    
    for i in range(n_units):
        mu = y_mu[i]
        std = y_std[i]
        xs_transformed = mu + std * xs
        density_xs = norm.pdf(xs_transformed, loc=mu, scale=std)
        norm_density = np.sum(density_xs)
        u_xs = posterior_to_membrane_potential_nonlinearity(
            xs_transformed, alpha, beta, gamma
        )
        u_mu[i] = np.sum(u_xs * density_xs) / norm_density
        u_var[i] = np.sum(density_xs * (u_xs - u_mu[i]) ** 2) / norm_density
    
    for i in range(n_units):
        u_cov[i, i] = u_var[i]  
        for j in range(i+1, n_units):
            y_mu_i = y_mu[i]
            y_mu_j = y_mu[j]
            y_std_i = y_std[i]
            y_std_j = y_std[j]
            
            y_mu_ij = np.array([y_mu_i, y_mu_j])
            y_cov_ij = np.array([
                [y_cov[i, i], y_cov[i, j]],
                [y_cov[j, i], y_cov[j, j]],
            ])
            xs_i = y_mu_i + y_std_i * xs
            xs_j = y_mu_j + y_std_j * xs
            x, y = np.meshgrid(xs_i, xs_j)
            xy = np.vstack([x.ravel(), y.ravel()]).T
            density_xy = multivariate_normal.pdf(xy, mean=y_mu_ij, cov=y_cov_ij).reshape((n_points, n_points))
            norm_density = np.sum(density_xy)
            integrand = np.outer(
                posterior_to_membrane_potential_nonlinearity(xs_i, alpha, beta, gamma) - u_mu[i], 
                posterior_to_membrane_potential_nonlinearity(xs_j, alpha, beta, gamma) - u_mu[j], 
            )
            
            u_cov[i, j] = np.sum(density_xy * integrand) / norm_density
        
    for i in range(n_units):
        for j in range(0, i):
            u_cov[i, j] = u_cov[j, i]
    
    return u_mu, u_var, u_cov
