from typing import Optional, List

import numpy as np
from scipy.stats import gamma, multivariate_normal

from general_utils import (
    construct_projective_fields, 
    construct_projective_fields_generic, 
    ring_orientations, 
    circulant_prior_cov, 
    absolute_angular_difference_180, 
    circulant_prior_cov_from_fourier, 
    get_fourier_basis, 
    estimate_membrane_potential_moments, 
)


class GSMConfig:
    im_size: int = 16
    n_units: int = 50
    wavelength: float = 9.0
    sigma: float = 4.0
    aspect_ratio: float = 0.6
    phase: float = 0.0
    sigma_x: float = 10.0
    # prior covariance hyperparams
    rho_same: float = 0.8
    rho_orthogonal: float = -0.3
    kappa: float = 2.5
    # generic gabor filter parameters
    sigma_generic: float = 1.0
    lmd_generic: float = 2.0
    psi_generic: float = 0.0
    gamma_generic: float = 1.0
    # parameters for the gamma prior over z
    alpha_z: float = 2.0 # shape
    theta_z: float = 2.0 # scale


class GaussianScaleMixture:
    def __init__(self, cfg: GSMConfig, generic_implementation: bool = True):
        self.cfg = cfg
        self.generic_implementation = generic_implementation
        if generic_implementation:
            self.A, self.orientations = construct_projective_fields_generic(
                im_size=cfg.im_size,
                n_units=cfg.n_units,
                sigma=cfg.sigma_generic,
                lmd=cfg.lmd_generic,
                psi=cfg.psi_generic,
                gamma=cfg.gamma_generic,
            )
        else:
            self.A, self.orientations = construct_projective_fields(
                im_size=cfg.im_size, 
                n_units=cfg.n_units, 
                wavelength=cfg.wavelength, 
                sigma=cfg.sigma, 
                phase=cfg.phase, 
                aspect_ratio=cfg.aspect_ratio, 
            )
        
        base = get_fourier_basis(cfg.n_units)
        decay_length = cfg.n_units / 50.0
        jitter = 0.01
        # self.C = circulant_prior_cov(
        #     orientations=self.orientations, 
        #     rho_same=cfg.rho_same, 
        #     rho_orthogonal=cfg.rho_orthogonal, 
        #     kappa=cfg.kappa, 
        # )
        self.C = circulant_prior_cov_from_fourier(
            base=base, 
            decay_length=decay_length, 
            jitter=jitter, 
        )
        
        self.C_inv = np.linalg.inv(self.C)
        self.ATA = self.A.T @ self.A
        self.ACAT = self.A @ self.C @ self.A.T
        self.obs_dim = cfg.im_size * cfg.im_size
        self.n_units = cfg.n_units
        
    def sample_y(self, rng: np.random.Generator):
        return rng.multivariate_normal(mean=np.zeros((self.n_units, )), cov=self.C)
    
    def sample_x(
        self, 
        y: np.ndarray, 
        z: float, 
        rng: Optional[np.random.Generator] = None,
    ):
        mu = z * (self.A @ y)
        if rng is None:
            rng = np.random.default_rng()
        x = mu + self.cfg.sigma_x * rng.standard_normal((self.obs_dim, ))
        return x
    
    
    def log_prior_z(self, z: float):
        return gamma.logpdf(z, self.cfg.alpha_z, loc=0, scale=self.cfg.theta_z)
    
    
    def posterior_z_given_x(
        self, 
        zs: np.ndarray, 
        x: np.ndarray, 
    ):
        # numerical approximation of the posterior distribution of z given x (marginalising y out)
        log_p = np.zeros_like(zs)
        mean_x_given_z = np.zeros((self.obs_dim,))
        dz = zs[1] - zs[0]
        
        for i, z in enumerate(zs):
            cov = z * z * self.ACAT + self.cfg.sigma_x * self.cfg.sigma_x * np.eye(self.obs_dim)
            log_p[i] = self.log_prior_z(z) + multivariate_normal.logpdf(x, mean=mean_x_given_z, cov=cov)

        p_z_given_x = np.exp(log_p - np.max(log_p))
        p_z_given_x /= (np.sum(p_z_given_x) * dz)
        
        return p_z_given_x
    
    
    def posterior_y_given_x(
        self, 
        x: np.ndarray, 
        z_gt: float, 
        z_min: float = 0.0, 
        z_max: float = 5.0, 
        n_z: int = 201, 
        threshold: float = 10000.0, 
    ):
        posterior_mu_z_gt, posterior_cov_z_gt = self.posterior_y_given_x_true_z(
            x=x, z=z_gt
        )
        posterior_mu_z_map, posterior_cov_z_map = self.posterior_y_given_x_z_map(
            x=x, z_min=z_min, z_max=z_max, n_z=n_z
        )
        posterior_mu_z_full, posterior_cov_z_full = self.posterior_y_given_x_full_inference(
            x=x, z_min=z_min, z_max=z_max, n_z=n_z, threshold=threshold
        )
        
        return (posterior_mu_z_gt, posterior_cov_z_gt), \
               (posterior_mu_z_map, posterior_cov_z_map), \
               (posterior_mu_z_full, posterior_cov_z_full)
        
    
    def posterior_y_given_x_true_z(
        self, 
        x: np.ndarray, 
        z: float, 
    ):
        posterior_cov = np.linalg.inv(
            self.C_inv + (z ** 2 / self.cfg.sigma_x ** 2) * self.ATA
        )
        posterior_mu = z / (self.cfg.sigma_x ** 2) * posterior_cov @ self.A.T @ x
        
        return posterior_mu, posterior_cov
    
    
    def posterior_y_given_x_z_map(
        self, 
        x: np.ndarray, 
        z_min: float = 0.0, 
        z_max: float = 5.0, 
        n_z: int = 201, 
    ):
        zs = np.linspace(z_min, z_max, n_z, endpoint=True)
        p_z_given_x = self.posterior_z_given_x(zs, x)
        z_map = zs[np.argmax(p_z_given_x)]
        
        posterior_mu, posterior_cov = self.posterior_y_given_x_true_z(x, z_map)
        
        return posterior_mu, posterior_cov
    
    
    def posterior_y_given_x_full_inference(
        self, 
        x: np.ndarray,
        z_min: float = 0.0, 
        z_max: float = 5.0, 
        n_z: int = 201, 
        threshold: float = 10000.0, 
    ):
        posterior_mu = np.zeros((self.n_units, ))
        posterior_cov = np.zeros((self.n_units, self.n_units))
        
        # approximate posterior over z
        zs = np.linspace(z_min, z_max, n_z, endpoint=True)
        dz = zs[1] - zs[0]
        p_z_given_x = self.posterior_z_given_x(zs, x)
        max_ind = np.argmax(p_z_given_x)
        p_z_max = np.max(p_z_given_x)
        left_ind, right_ind = 0, n_z - 1
        for i in range(max_ind, -1, -1):
            if p_z_given_x[i] <= p_z_max / threshold:
                left_ind = i
                break
        for i in range(max_ind, n_z):
            if p_z_given_x[i] <= p_z_max / threshold:
                right_ind = i
                break
    
        for i in range(left_ind, right_ind):
            z = zs[i]
            mu, cov = self.posterior_y_given_x_true_z(x, z)
            posterior_mu += (mu * p_z_given_x[i])
            posterior_cov += ((cov + np.outer(mu, mu)) * p_z_given_x[i])
        
        posterior_mu *= dz
        posterior_cov *= dz
        posterior_cov -= np.outer(posterior_mu, posterior_mu)
        
        return posterior_mu, posterior_cov
    
    
    def construct_training_set(
        self, 
        rng: Optional[np.random.Generator] = None,
        contrasts: List[float] = [0.2, 0.4, 0.6, 0.8, 1.0], 
    ):
        if rng is None:
            rng = np.random.default_rng()
            
        y_star = self.sample_y(rng)
        mu_img = self.A @ y_star
        
        data = {}
        for z in contrasts:
            x = z * mu_img + self.cfg.sigma_x * rng.standard_normal(self.obs_dim)
            data[z] = dict(x=x, y_star=y_star, mu_img=mu_img)
        return data
    
    def construct_training_set_zero_degree_dominant(
        self, 
        contrasts: List[float] = [0.0, 0.125, 0.25, 0.5, 1.0, 2.0], 
        sigma_y_factor: float = 0.15, 
        y_scale: float = 6.0, 
        d_y: float = 0.0, # average mean of y in units of sd's
        x_noise: bool = False, 
    ):
        centre = self.n_units // 2
        sigma_y = self.n_units * sigma_y_factor
        
        y_bar = np.exp(
            -0.5 * ((np.arange(self.n_units) - centre) / sigma_y) ** 2
        )
        y_bar -= np.mean(y_bar)
        y_bar *= (np.sqrt(self.C[0, 0]) / np.std(y_bar))
        y_bar += d_y * np.sqrt(self.C[0, 0])
        
        mu_img = self.A @ y_bar
        data = {}
        for z in contrasts:
            x = z * mu_img
            if x_noise:
                x += np.random.normal(scale=self.cfg.sigma_x, size=(len(x), ))
            data[z] = dict(x=x, y_star=y_bar, mu_img=mu_img)
            
        return data

    
    def full_inference(
        self, 
        contrasts: List[float] = [0.0, 0.125, 0.25, 0.5, 1.0, 2.0], 
        sigma_y_factor: float = 0.15, 
        y_scale: float = 6.0, 
        d_y: float = 0.0, # average mean of y in units of sd's
        x_noise: bool = False, 
        z_min: float = 0.0, 
        z_max: float = 5.0, 
        n_z: int = 201, 
        threshold: float = 10000.0, 
        alpha_nl: float = 2.4, 
        beta_nl: float = 1.9, 
        gamma_nl: float = 0.6, 
        xs_min_nl: float = -4.0, 
        xs_max_nl: float = 4.0, 
        n_xs_nl: int = 201,
    ):
        if self.generic_implementation:
            data = self.construct_training_set_zero_degree_dominant(
                contrasts=contrasts, 
                sigma_y_factor=sigma_y_factor, 
                y_scale=y_scale, 
                d_y=d_y, 
                x_noise=x_noise,
            )
        else:
            data = self.construct_training_set(
                contrast=contrasts, 
                rng=None, 
            )
            
        posterior_moments_y = {}
        posterior_moments_u = {}
        
        xs = np.linspace(xs_min_nl, xs_max_nl, n_xs_nl, endpoint=True)
        beta_nl = (3.5 / alpha_nl)**(1.0 / gamma_nl) 
        
        for z in contrasts:
            x = data[z]["x"]
            (mu_gt, cov_gt), (mu_map, cov_map), (mu_full, cov_full) = self.posterior_y_given_x(
                x=x, 
                z_gt=z, 
                z_min=z_min, 
                z_max=z_max, 
                n_z=n_z, 
                threshold=threshold, 
            )
            
            std_gt = np.sqrt(np.diag(cov_gt))
            u_mu, u_var, u_cov = estimate_membrane_potential_moments(
                xs=xs, 
                y_mu=mu_gt, 
                y_std=std_gt, 
                y_cov=cov_gt, 
                alpha=alpha_nl, 
                beta=beta_nl, 
                gamma=gamma_nl, 
            )
            
            posterior_moments_y[z] = {
                "gt": (mu_gt, cov_gt),
                "map": (mu_map, cov_map),
                "full": (mu_full, cov_full),
            }

            posterior_moments_u[z] = {
                "mu": u_mu,
                "var": u_var,
                "cov": u_cov,
            }
        
        return data, posterior_moments_y, posterior_moments_u
