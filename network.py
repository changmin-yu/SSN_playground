from typing import Optional, List

import numpy as np
from tqdm import tqdm, trange

import torch
import torch.nn as nn
import torch.optim as optim

from network_utils import (
    ring_angles, 
    construct_block_circulant_weight_matrix, 
    construct_circulant_cov_ou_noise, 
)


class reduced_two_population_SSN:
    def __init__(
        self, 
        tau_E: float = 20, # ms
        tau_I: float = 10, # ms
        V_rest: float = -70, # mV
        V0: float = -70, # mV, rectification threshold potential
        k: float = 0.3, # non-linearity gain
        n: int = 2, # non-linearity exponent
        W_EE: float = 1.25, # mV x s
        W_IE: float = 1.2, # mV x s
        W_EI: float = 0.65, # mV x s
        W_II: float = 0.5, # mV x s
        tau_noise: float = 50, # noise correlation time constant, ms
        sigma_E0: float = 0.2, # noise standard deviation (E neurons)
        sigma_I0: float = 0.1, # noise standard deviation (I neurons)
    ):
        """
        Reduced two-population (one E and one I neurons) stochastic SSN with predefined weights
        and neuron-specific input variability.
        This is the network used in Figure 2 of Hennequin et al., 2018, Neuron.
        """
        self.tau_E = tau_E
        self.tau_I = tau_I
        self.V_rest = V_rest
        self.V0 = V0
        self.k = k
        self.n = n
        self.W_EE = W_EE
        self.W_IE = W_IE
        self.W_EI = W_EI
        self.W_II = W_II
        self.tau_noise = tau_noise
        self.sigma_E0 = sigma_E0
        self.sigma_I0 = sigma_I0
        
        self.V_E = V_rest
        self.V_I = V_rest
        self.eta_E = 0.0
        self.eta_I = 0.0
        
    def membrane_potential_differential(self, h: float):
        # constant-intensity input
        # eta is modelled as multivariate OU processes
        d_eta_E = (-self.eta_E + np.sqrt(2 * self.tau_noise) * self.sigma_E0 * np.random.normal()) / self.tau_noise
        d_eta_I = (-self.eta_I + np.sqrt(2 * self.tau_noise) * self.sigma_I0 * np.random.normal()) / self.tau_noise
        self.eta_E = self.eta_E + d_eta_E
        self.eta_I = self.eta_I + d_eta_I
        # eta_E = np.random.normal(0, self.sigma_E0)
        # eta_I = np.random.normal(0, self.sigma_I0)
        r_E = self.k * np.maximum(0, self.V_E - self.V0) ** self.n
        r_I = self.k * np.maximum(0, self.V_I - self.V0) ** self.n
        dVE_dt = (-self.V_E + self.V_rest + h + self.eta_E + self.W_EE * r_E - self.W_EI * r_I) / self.tau_E
        dVI_dt = (-self.V_I + self.V_rest + h + self.eta_I + self.W_IE * r_E - self.W_II * r_I) / self.tau_I
        
        return dVE_dt, dVI_dt
    
    
class StochasticRingSNN:
    def __init__(
        self, 
        N_E: int = 50, # number of E neurons
        N_I: int = 50, # number of I neurons
        ls_conn: float = 45, # degrees, connectivity lengthscales
        ls_noise: float = 60, # degrees, noise correlation lengthscales
        ls_stim: float = 60, # degrees, stimulus tuning lengthscale (input)
        b: float = 2, # mV, baseline input
        A_max: float = 20, # mV, maximum input modulation
        theta_stimulus: float = 0, # degree, stimulus direction
        V_rest: float = -70, # mV, resting potential
        V0: float = -70, # mV, rectification threshold potential
        k: float = 0.3, # non-linearity gain
        n: int = 2, # non-linearity exponent
        tau_E: float = 20, # ms
        tau_I: float = 10, # ms
        tau_noise: float = 50, # ms, noise correlation time constant, ms
        sigma_E0: float = 1.0, # noise standard deviation (E neurons)
        sigma_I0: float = 0.5, # noise standard deviation (I neurons)
        dt = 0.1, # ms, integration time step
        theta_min: float = -90, # degree, lower bound of angles
        theta_max: float = 90, # degree, upper bound of angles
        W_EE_magnitude: float = 1.25, 
        W_IE_magnitude: float = 1.2,
        W_EI_magnitude: float = 0.65,
        W_II_magnitude: float = 0.5, 
        verbose: bool = True, 
    ):
        """
        Stochastic rate-based ring SSN (Hennequin et al., 2018, Neuron)
        """
        self.N_E = N_E
        self.N_I = N_I
        self.ls_conn = np.deg2rad(ls_conn)
        self.ls_noise = np.deg2rad(ls_noise)
        self.ls_stim = np.deg2rad(ls_stim)
        self.b = b
        self.A_max = A_max
        self.theta_stimulus = np.deg2rad(theta_stimulus)
        self.V_rest = V_rest
        self.V0 = V0
        self.k = k
        self.n = n
        self.tau_E = tau_E
        self.tau_I = tau_I
        self.tau_noise = tau_noise
        self.sigma_E0 = sigma_E0
        self.sigma_I0 = sigma_I0
        self.dt = dt
        self.verbose = verbose

        self.theta_E = np.deg2rad(np.linspace(theta_min, theta_max, N_E, endpoint=True))
        self.theta_I = np.deg2rad(np.linspace(theta_min, theta_max, N_I, endpoint=True))

        self.W_EE_magnitude = W_EE_magnitude
        self.W_IE_magnitude = W_IE_magnitude
        self.W_EI_magnitude = W_EI_magnitude
        self.W_II_magnitude = W_II_magnitude
        
        self.make_connectivity_matrix()
        self.make_input_noise_covariance()
        
        self.V_E = np.ones(N_E) * V_rest
        self.V_I = np.ones(N_I) * V_rest
        self.eta = np.zeros(N_E + N_I)

    def make_connectivity_matrix(self):
        W_EE = np.exp(
            (np.cos(self.theta_E[:, None] - self.theta_E[None, :]) - 1) / np.square(self.ls_conn)
        )
        W_EE = W_EE / np.sum(W_EE, axis=1, keepdims=True) * self.W_EE_magnitude
        
        W_IE = np.exp(
            (np.cos(self.theta_I[:, None] - self.theta_E[None, :]) - 1) / np.square(self.ls_conn)
        )
        W_IE = W_IE / np.sum(W_IE, axis=1, keepdims=True) * self.W_IE_magnitude
        
        W_EI = np.exp(
            (np.cos(self.theta_E[:, None] - self.theta_I[None, :]) - 1) / np.square(self.ls_conn)
        )
        W_EI = W_EI / np.sum(W_EI, axis=1, keepdims=True) * self.W_EI_magnitude

        W_II = np.exp(
            (np.cos(self.theta_I[:, None] - self.theta_I[None, :]) - 1) / np.square(self.ls_conn)
        )
        W_II = W_II / np.sum(W_II, axis=1, keepdims=True) * self.W_II_magnitude

        self.W_EE = W_EE
        self.W_IE = W_IE
        self.W_EI = W_EI
        self.W_II = W_II
        
    def make_input(self, c: float):
        h_E = self.b + c * self.A_max * np.exp(
            (np.cos(self.theta_E - self.theta_stimulus) - 1) / np.square(self.ls_stim)
        )
        h_I = self.b + c * self.A_max * np.exp(
            (np.cos(self.theta_I - self.theta_stimulus) - 1) / np.square(self.ls_stim)
        )
        
        return h_E, h_I
        
    def make_input_noise_covariance(self):
        sigma_E = self.sigma_E0 * np.sqrt(1 + self.tau_E / self.tau_noise)
        sigma_I = self.sigma_I0 * np.sqrt(1 + self.tau_I / self.tau_noise)

        Sigma_EE_noise = sigma_E * sigma_E * np.exp(
            (np.cos(self.theta_E[:, None] - self.theta_E[None, :]) - 1) / np.square(self.ls_noise)
        )
        Sigma_II_noise = sigma_I * sigma_I * np.exp(
            (np.cos(self.theta_I[:, None] - self.theta_I[None, :]) - 1) / np.square(self.ls_noise)
        )
        Sigma_EI_noise = sigma_E * sigma_I * np.exp(
            (np.cos(self.theta_E[:, None] - self.theta_I[None, :]) - 1) / np.square(self.ls_noise)
        )
        Sigma_IE_noise = sigma_I * sigma_E * np.exp(
            (np.cos(self.theta_I[:, None] - self.theta_E[None, :]) - 1) / np.square(self.ls_noise)
        )
        
        self.Sigma_noise = np.concatenate([
            np.concatenate([Sigma_EE_noise, Sigma_EI_noise], axis=1),
            np.concatenate([Sigma_IE_noise, Sigma_II_noise], axis=1)
        ], axis=0)
        self.L_noise = np.linalg.cholesky(
            self.Sigma_noise + 1e-10 * np.eye(self.Sigma_noise.shape[0])
        )
        
    def membrane_potential_differential(self, c: float):
        decay = 1.0 - self.dt / self.tau_noise
        factor = np.sqrt(2.0 * self.dt / self.tau_noise)
        self.eta = decay * self.eta + factor * (self.L_noise @ np.random.normal(size=(self.L_noise.shape[0], )))
        # d_eta = (-self.eta + np.sqrt(2 * self.tau_noise) * self.L_noise @ np.random.normal(size=(self.L_noise.shape[0], ))) / self.tau_noise
        # self.eta = self.eta + d_eta
        eta_E = self.eta[:self.N_E]
        eta_I = self.eta[self.N_E:]
        h_E, h_I = self.make_input(c)

        r_E = self.k * np.maximum(0, self.V_E - self.V0) ** self.n
        r_I = self.k * np.maximum(0, self.V_I - self.V0) ** self.n
        dVE_dt = (-self.V_E + self.V_rest + h_E + eta_E + self.W_EE @ r_E - self.W_EI @ r_I) / self.tau_E
        dVI_dt = (-self.V_I + self.V_rest + h_I + eta_I + self.W_IE @ r_E - self.W_II @ r_I) / self.tau_I
        
        return dVE_dt, dVI_dt
    
    def integrate_dynamics(self, duration: float, c: float):
        n_steps = int(duration / self.dt)

        V_E_trace = np.empty((n_steps, self.N_E))
        V_I_trace = np.empty((n_steps, self.N_I))
        rE_trace = np.empty((n_steps, self.N_E))
        rI_trace = np.empty((n_steps, self.N_I))

        for i in tqdm(range(n_steps), disable=not self.verbose):
            dVE_dt, dVI_dt = self.membrane_potential_differential(c)  # assumes constant input
            self.V_E = self.V_E + self.dt * dVE_dt
            self.V_I = self.V_I + self.dt * dVI_dt
            
            rE_trace[i] = self.k * np.maximum(0, self.V_E - self.V0) ** self.n
            rI_trace[i] = self.k * np.maximum(0, self.V_I - self.V0) ** self.n
            V_E_trace[i] = self.V_E
            V_I_trace[i] = self.V_I
        
        return V_E_trace, V_I_trace, rE_trace, rI_trace


class RingSSNConfig:
    n_E: int = 50
    n_I: int = 50
    tau_E_ms: float = 20.0
    tau_I_ms: float = 10.0
    tau_eta_ms: float = 20.0 # OU-process noise time constant
    n_nl: float = 2.0 # non-linearity exponent (u -> r)
    k_nl: float = 0.3 # non-linearity scale/gain (u -> r)
    dt_ms: float = 0.2 # ms
    t_max_ms: float = 500.0
    subsample_ms: float = 10.0 # sampling peiord inside cost
    t_slow_ms: float = 500.0 # horizon for slowness cost
    
    # loss objective
    lmd_mean: float = 1.0
    lmd_var: float = 1.0
    lmd_cov: float = 1.0
    lmd_slow: float = 0.0
    lmd_noise: float = 0.0 # penalise diag(Sigma_eta) towards "input noise size"
    lmd_noise_width: float = 0.0 # ppenalise small noise width
    lmd_rates: float = 0.0 # EI mean-rate balance regularisation
    lmd_sigma: float = 0.0 # EI variance balance reg
    lmd_reg_ratio: float = 0.0 # penalise small mu/sigma ratio
    lmd_reg_var: float = 0.0 # penalise (variance I - variance E)
    
    input_noise_size: float = 4.0
    input_baseline_lb: float = 0.1 # safety lower bound for baseline in h()
    
    # input non-linearity
    init_alpha_h: float = 1.0
    init_beta_h: float = 1.0
    init_gamma_h: float = 1.0

    # weight initialisation
    init_w_scale: float = 0.02
    init_w_lengthscale: float = 0.8
    init_sigma_E: float = 2.0
    init_sigma_I: float = 2.0
    init_rho: float = 0.5
    init_noise_lengthscale: float = 0.8
    
    # additional training params
    n_trials: Optional[int] = 50
    soft_clip_gain: float = 100.0 # tanh soft clip on u during stochastic simulation
    # device
    device: str = "cpu"

class StochasticSamplingRingSSN(nn.Module):
    def __init__(
        self, 
        # Wff: np.ndarray, 
        cfg: RingSSNConfig, 
        h_vec: List[np.ndarray] = None,
    ):
        """
        Stochastic sampling-based ring SSN (Echeveste et al., 2020, Nature Neuroscience).
        """
        super().__init__()
        self.cfg = cfg
        self.device = torch.device(cfg.device)
        
        self.n_E = cfg.n_E
        self.n_I = cfg.n_I
        self.n_units = self.n_E + self.n_I
        
        # learnable parameters (unconstrained), weight heights and widths
        self.raw_a_EE = nn.Parameter(torch.tensor(cfg.init_w_scale, dtype=torch.float64, device=self.device))
        self.raw_a_EI = nn.Parameter(torch.tensor(cfg.init_w_scale, dtype=torch.float64, device=self.device))
        self.raw_a_IE = nn.Parameter(torch.tensor(cfg.init_w_scale, dtype=torch.float64, device=self.device))
        self.raw_a_II = nn.Parameter(torch.tensor(cfg.init_w_scale, dtype=torch.float64, device=self.device))
        self.raw_d_EE = nn.Parameter(torch.tensor(cfg.init_w_lengthscale, dtype=torch.float64, device=self.device))
        self.raw_d_EI = nn.Parameter(torch.tensor(cfg.init_w_lengthscale, dtype=torch.float64, device=self.device))
        self.raw_d_IE = nn.Parameter(torch.tensor(cfg.init_w_lengthscale, dtype=torch.float64, device=self.device))
        self.raw_d_II = nn.Parameter(torch.tensor(cfg.init_w_lengthscale, dtype=torch.float64, device=self.device))

        # process noise parameters
        self.raw_sigma_E = nn.Parameter(torch.tensor(cfg.init_sigma_E, dtype=torch.float64, device=self.device))
        self.raw_sigma_I = nn.Parameter(torch.tensor(cfg.init_sigma_I, dtype=torch.float64, device=self.device))
        self.raw_rho = nn.Parameter(torch.tensor(cfg.init_rho, dtype=torch.float64, device=self.device))
        self.raw_d_sigma = nn.Parameter(torch.tensor(cfg.init_noise_lengthscale, dtype=torch.float64, device=self.device))

        # input non-linearity parameters
        self.raw_alpha_h = nn.Parameter(torch.tensor(cfg.init_alpha_h, dtype=torch.float64, device=self.device))
        self.raw_beta_h = nn.Parameter(torch.tensor(cfg.init_beta_h, dtype=torch.float64, device=self.device))
        self.raw_gamma_h = nn.Parameter(torch.tensor(cfg.init_gamma_h, dtype=torch.float64, device=self.device))

        # # fixed feedforward weights (W_ff = [A; A]^T/15)
        # Wff = torch.as_tensor(Wff, dtype = torch.float64)
        # self.register_buffer('Wff', Wff)
        
        # constants (as buffers)
        tau_E = torch.full((self.n_E, ), cfg.tau_E_ms, dtype=torch.float64, device=self.device)
        tau_I = torch.full((self.n_I, ), cfg.tau_I_ms, dtype=torch.float64, device=self.device)
        tau_network = torch.cat([tau_E, tau_I], dim=0)
        inverse_tau_network = 1.0 / tau_network
        self.register_buffer('tau_network', tau_network)
        self.register_buffer('inverse_tau_network', inverse_tau_network)
        
        theta_E = ring_angles(self.n_E).to(self.device)
        theta_I = ring_angles(self.n_I).to(self.device)
        self.register_buffer('theta_E', theta_E)
        self.register_buffer('theta_I', theta_I)
        
        self.register_buffer("I_n", torch.eye(self.n_units, dtype=torch.float64, device=self.device))
        
        dt = torch.tensor(cfg.dt_ms, dtype=torch.float64, device=self.device)
        self.register_buffer('dt', dt)
        tau_eta = torch.tensor(cfg.tau_eta_ms, dtype=torch.float64, device=self.device)
        self.register_buffer("eps1", 1.0 - dt / tau_eta)
        self.register_buffer("eps2", dt * (1.0 + dt / tau_eta))
        self.register_buffer("eps3", torch.sqrt(2.0 * dt / tau_eta))
        
        self.input_baseline_lb = self._input_baseline_lb(h_vec)

    def _constrain_postivity(self, x: torch.Tensor, jitter: float = 1e-10):
        return torch.square(x) + jitter
    
    def _input_baseline_lb(self, h_targets: List[np.ndarray]):
        return self.cfg.input_baseline_lb - np.min([np.min(h) for h in h_targets])
    
    def _input_params(self):
        alpha_h = self._constrain_postivity(self.raw_alpha_h)
        beta_h = self.input_baseline_lb + self._constrain_postivity(self.raw_beta_h)
        gamma_h = self._constrain_postivity(self.raw_gamma_h)
        return alpha_h, beta_h, gamma_h
    
    def _weight_params(self):
        a_EE = 0.01 + self._constrain_postivity(self.raw_a_EE)
        a_EI = 0.01 + self._constrain_postivity(self.raw_a_EI)
        a_IE = 0.01 + self._constrain_postivity(self.raw_a_IE)
        a_II = 0.01 + self._constrain_postivity(self.raw_a_II)
        
        d_EE = self._constrain_postivity(self.raw_d_EE)
        d_EI = self._constrain_postivity(self.raw_d_EI)
        d_IE = self._constrain_postivity(self.raw_d_IE)
        d_II = self._constrain_postivity(self.raw_d_II)
        
        return a_EE, a_EI, a_IE, a_II, d_EE, d_EI, d_IE, d_II
    
    def _sigma_eta_params(self):
        sigma_E = self._constrain_postivity(self.raw_sigma_E)
        sigma_I = self._constrain_postivity(self.raw_sigma_I)
        rho = 0.5 * (1.0 + torch.tanh(self.raw_rho))
        d_sigma = self._constrain_postivity(self.raw_d_sigma)
        
        return sigma_E, sigma_I, rho, d_sigma
        
    def construct_recurrent_weight_matrix(self):
        a_EE, a_EI, a_IE, a_II, d_EE, d_EI, d_IE, d_II = self._weight_params()
        W = construct_block_circulant_weight_matrix(
            self.n_E, self.n_I, 
            a_EE, a_EI, a_IE, a_II, 
            d_EE, d_EI, d_IE, d_II, 
            device=self.device, 
        )
        return W
    
    def construct_Sigma_eta(self):
        sigma_E, sigma_I, rho, d_sigma = self._sigma_eta_params()
        Sigma_eta = construct_circulant_cov_ou_noise(
            self.n_E, self.n_I, 
            sigma_E, sigma_I, d_sigma, rho, 
            device=self.device
        )
        Sigma_eta += 0.01 * self.I_n
        
        return Sigma_eta
    
    def construct_input(self, x_np: np.ndarray):
        alpha_h, beta_h, gamma_h = self._input_params()
        x = torch.as_tensor(x_np, dtype=torch.float64, device=self.device)
        return alpha_h * torch.exp(gamma_h * torch.log(x + beta_h))
    
    def rates_from_u(self, u: torch.Tensor):
        return self.cfg.k_nl * torch.relu(u).pow(2.0)

    # Gaussian moment for ADF
    @staticmethod
    def _phi(a: torch.Tensor):
        # standard normal PDF
        return torch.exp(-0.5 * a * a) / np.sqrt(2.0 * np.pi)
    
    @staticmethod
    def _Phi(a: torch.Tensor):
        # standard normal CDF
        return 0.5 * (1.0 + torch.erf(a / np.sqrt(2.0)))
    
    def expected_relu_squared(self, mu: torch.Tensor, std: torch.Tensor):
        a = mu / (std + 1e-12)
        return (mu * mu + std * std) * self._Phi(a) + mu * std * self._phi(a) # do we need 2.0 here?
    
    def dE_relu_squared_dmu(self, mu: torch.Tensor, std: torch.Tensor):
        a = mu / (std + 1e-12)
        return 2.0 * mu * self._Phi(a) + 2.0 * std * self._phi(a)
    
    def adf_evolution(
        self, 
        h: torch.Tensor, 
        t_max_ms: Optional[float] = None,
        mu0: Optional[torch.Tensor] = None,
        Sigma0: Optional[torch.Tensor] = None,
    ):
        steps = int(
            np.round(((self.cfg.t_max_ms if t_max_ms is None else t_max_ms) / float(self.dt)))
        )
        W = self.construct_recurrent_weight_matrix()
        Sigma_eta = self.construct_Sigma_eta()
        T_inv = torch.diag(self.inverse_tau_network)
        
        if mu0 is None:
            mu = torch.zeros((self.n_units, ), dtype=torch.float64, device=self.device)
        else:
            mu = mu0.clone()
        if Sigma0 is None:
            Sigma = 4.0 * torch.eye(self.n_units, dtype=torch.float64, device=self.device)
        else:
            Sigma = Sigma0.clone()
        Sigma_star = 4.0 * torch.eye(self.n_units, dtype=torch.float64, device=self.device)
        
        for _ in range(steps):
            std = torch.sqrt(torch.clamp(torch.diag(Sigma), min=1e-12))
            E_r = self.cfg.k_nl * self.expected_relu_squared(mu, std)
            dE_dmu = self.cfg.k_nl * self.dE_relu_squared_dmu(mu, std)
            
            # time-varying Jacobian
            J = T_inv @ (-torch.eye(self.n_units, dtype=torch.float64, device=self.device) + W @ torch.diag(dE_dmu))
            
            # mu
            mu = mu + self.cfg.dt_ms * (T_inv @ (-mu + h + W @ E_r))
            # Sigma and Sigma_star (through dynamically updating Cov(u_t, \eta_{t+\Delta}))
            J_Sigma_star = J @ Sigma_star
            P = torch.eye(self.n_units, dtype=torch.float64, device=self.device) + self.cfg.dt_ms * J
            Sigma = P @ Sigma @ P.T + self.cfg.dt_ms * (
                Sigma_star @ T_inv + 
                (Sigma_star @ T_inv).T + 
                self.cfg.dt_ms * (J_Sigma_star  + J_Sigma_star.T)
            )
            Sigma_star = self.eps1 * (Sigma_star + self.cfg.dt_ms * J_Sigma_star) + self.eps2 * Sigma_eta @ T_inv
            
        return mu, Sigma
    
    # @torch.no_grad() # do we want gradients here?
    def simulate(
        self, 
        h: torch.Tensor, 
        t_max_ms: Optional[float] = None, 
        n_trials: int = 50, 
    ):
        steps = int(
            np.round(((self.cfg.t_max_ms if t_max_ms is None else t_max_ms) / float(self.dt)))
        )
        W = self.construct_recurrent_weight_matrix()
        Sigma_eta = self.construct_Sigma_eta()
        L = torch.linalg.cholesky(Sigma_eta + 1e-9 * self.I_n)
        
        T_inv = self.inverse_tau_network
        
        U = torch.empty((steps, n_trials, self.n_units), dtype=torch.float64, device=self.device)

        # init
        u = 2.0 * torch.randn(n_trials, self.n_units, dtype=torch.float64, device=self.device)
        eta = (L @ torch.randn(self.n_units, n_trials, dtype=torch.float64, device=self.device)).T
        
        for t in range(steps):
            r = self.rates_from_u(u)
            du = T_inv * (-u + h + r @ W.T + eta)
            u = u + self.dt * du
            
            # soft clipping
            u = self.cfg.soft_clip_gain * torch.tanh(u / self.cfg.soft_clip_gain)
            U[t] = u
            
            eps = torch.randn(n_trials, self.n_units, dtype=torch.float64, device=self.device)
            # Euler-Maruyama discretisation of the OU process
            eta = self.eps1 * eta + self.eps3 * (eps @ L.T)
            
        return U
    
    def temporal_weighting(
        self, 
        steps: int, 
        zero_up_to: int
    ):
        w = torch.ones(steps, dtype=torch.float64, device=self.device)
        w[:zero_up_to] = 0.0
        
        return w
    
    def moment_loss(
        self, 
        mu_t: torch.Tensor, 
        Sigma_t: torch.Tensor, 
        mu_t_gt: torch.Tensor, 
        Sigma_t_gt: torch.Tensor, 
        lmd_mean: float, 
        lmd_var: float, 
        lmd_cov: float, 
        weights_temporal: Optional[torch.Tensor] = None,
    ):
        if weights_temporal is None:
            weights_temporal = torch.ones(mu_t.shape[0], dtype=torch.float64, device=self.device)
            
        var_t = torch.diagonal(Sigma_t, dim1=1, dim2=2)
        var_t_gt = torch.diagonal(Sigma_t_gt.expand_as(Sigma_t), dim1=1, dim2=2)
        
        mean_loss = torch.sum(torch.square(mu_t - mu_t_gt), dim=1)
        var_loss = torch.sum(torch.square(var_t - var_t_gt), dim=1)
        cov_loss = torch.sum(torch.square(Sigma_t - Sigma_t_gt.expand_as(Sigma_t)), dim=(1, 2))
        
        loss = lmd_mean * (weights_temporal * mean_loss).mean()
        loss += lmd_var * (weights_temporal * var_loss).mean()
        loss += lmd_cov * (weights_temporal * cov_loss).mean()
        
        return loss
    
    def regularisation(
        self, 
        mu: torch.Tensor, 
        Sigma: torch.Tensor, 
        Sigma_eta: torch.Tensor, 
    ):
        loss = torch.zeros((), dtype=torch.float64, device=self.device)
        
        if self.cfg.lmd_noise > 0:
            diagonal = torch.diag(Sigma_eta)
            loss += self.cfg.lmd_noise * torch.mean(torch.square(diagonal - self.cfg.input_noise_size))
            
        # EI (mean) rate balance
        if self.cfg.lmd_rates > 0:
            loss += self.cfg.lmd_rates * torch.square(
                torch.sum(mu[:self.n_E]) - torch.sum(mu[self.n_E:])
            )
        
        # EI (variance) rate balance
        if self.cfg.lmd_sigma > 0:
            loss += self.cfg.lmd_sigma * torch.square(
                torch.diag(Sigma[:self.n_E]).sum() - torch.diag(Sigma[self.n_E:]).sum()
            )
        
        # regularising inverse Fano factor (not too small)
        if self.cfg.lmd_reg_ratio > 0:
            std_I = torch.sqrt(torch.clamp(torch.diag(Sigma)[self.n_E:], min=1e-12))
            fano = std_I / (mu[self.n_E:] + 1e-12)
            loss += self.cfg.lmd_reg_ratio * (torch.square(fano)).sum()
        
        # variance regularisation (between E and I)
        if self.cfg.lmd_reg_var > 0:
            loss += self.cfg.lmd_reg_var * torch.sum(torch.square(
                torch.diag(Sigma)[:self.n_E] - torch.diag(Sigma[self.n_E:])
            ))
        
        return loss
    
    def _slowness_cost(
        self, 
        W: torch.Tensor, 
        mu: torch.Tensor, 
        Sigma: torch.Tensor, 
    ):
        dt = float(self.dt)
        steps = int(np.round(self.cfg.t_slow_ms / dt))
        
        std = torch.sqrt(torch.clamp(torch.diag(Sigma), min=1e-12))
        dEdmu = self.cfg.k_nl * self.dE_relu_squared_dmu(mu, std)
        J = torch.diag(self.inverse_tau_network) @ (
            -torch.eye(self.n_units, dtype=torch.float64, device=self.device) + 
            W @ torch.diag(dEdmu)
        )
        
        s = Sigma.clone()
        cost = torch.zeros((), dtype=torch.float64, device=self.device)
        for _ in range(steps):
            ratio = torch.diag(s) / (torch.diag(Sigma) + 1e-12)
            cost = cost + (ratio ** 2).sum()
            s = s + self.dt * (s @ J.T)
        
        return cost / steps
    
    def train_stochastic(
        self, 
        h_vec: List[np.ndarray], 
        mu_e: List[np.ndarray],
        Sigma_e: List[np.ndarray], 
        n_iters: int = 300, 
        lr: float = 2e-3, 
        zero_up_to_fn = lambda it, T: int(0.95 * T), 
    ):
        assert len(h_vec) == len(mu_e) and len(mu_e) == len(Sigma_e), "Mismatch in number of training conditions"
        
        optimiser = optim.Adam(self.parameters(), lr=lr, eps=1e-8)
        dt = float(self.dt)
        steps = int(np.round(self.cfg.t_max_ms / dt))
        subsample_steps = int(np.round(self.cfg.subsample_ms / dt))
        
        with trange(n_iters, desc="Training Stochastic") as pbar:
            for i in pbar:
                optimiser.zero_grad()
                loss_total = torch.zeros((), dtype=torch.float64, device=self.device)
                zero_up_to = zero_up_to_fn(i, steps)
                weights_temporal = self.temporal_weighting(steps, zero_up_to)
                Sigma_eta = self.construct_Sigma_eta()
                
                for j, (h_gt, mu_gt, Sigma_gt) in enumerate(zip(h_vec, mu_e, Sigma_e)):
                    h = self.construct_input(h_gt).to(self.device)
                    U = self.simulate(h, n_trials=self.cfg.n_trials)
                    
                    mu_pred = U.mean(dim=1)[:, :self.n_E]
                    U_m = U - U.mean(dim=1, keepdim=True)
                    Sigma_pred = U_m.transpose(1, 2) @ U_m / max(U.shape[1] - 1, 1)
                    Sigma_pred = Sigma_pred[:, :self.n_E, :self.n_E]
                    
                    inds = torch.arange(0, steps, subsample_steps, dtype=torch.long, device=self.device)
                    loss_total += self.moment_loss(
                        mu_t=mu_pred[inds], 
                        Sigma_t=Sigma_pred[inds], 
                        mu_t_gt=torch.as_tensor(mu_gt, dtype=torch.float64, device=self.device), 
                        Sigma_t_gt=torch.as_tensor(Sigma_gt, dtype=torch.float64, device=self.device), 
                        lmd_mean=self.cfg.lmd_mean,
                        lmd_var=self.cfg.lmd_var, 
                        lmd_cov=self.cfg.lmd_cov, 
                        weights_temporal=weights_temporal[inds],
                    )
                    
                    # additional regularisations using last-time ADF snapshot
                    with torch.no_grad():
                        mu_adf, Sigma_adf = self.adf_evolution(
                            h=h, 
                            t_max_ms=self.cfg.t_max_ms, 
                        )
                    loss_total += self.regularisation(mu_adf, Sigma_adf, Sigma_eta)
                    
                loss_total.backward()
                torch.nn.utils.clip_grad_norm_(
                    self.parameters(), 
                    max_norm=np.sqrt(sum(p.numel() for p in self.parameters())) * 5.0, 
                )
                optimiser.step()

                pbar.set_description(f"Iter {i+1}/{n_iters} | Loss: {loss_total.item():.3e}")
                
    def train_adf(
        self, 
        h_vec: List[np.ndarray], 
        mu_e: List[np.ndarray],
        Sigma_e: List[np.ndarray], 
        lbfgs_max_iter: int = 200, 
        window_ms: float = 50.0, 
    ):
        dt = float(self.dt)
        window_steps = int(np.round(window_ms / dt))
        optimiser = optim.LBFGS(self.parameters(), lr=1.0, max_iter=lbfgs_max_iter, line_search_fn='strong_wolfe', history_size=50)
        
        def closure():
            optimiser.zero_grad()
            total_loss = torch.zeros((), dtype=torch.float64, device=self.device)
            W = self.construct_recurrent_weight_matrix()
            Sigma_eta = self.construct_Sigma_eta()
            
            for h_gt, mu_gt, Sigma_gt in zip(h_vec, mu_e, Sigma_e):
                h = self.construct_input(h_gt).to(self.device)
                mu_pred, Sigma_pred = self.adf_evolution(
                    h=h, 
                    t_max_ms=self.cfg.t_max_ms,
                )
                mu_pred_t = mu_pred[:self.n_E].unsqueeze(0).repeat(window_steps, 1)
                Sigma_pred_t = Sigma_pred[:self.n_E, :self.n_E].unsqueeze(0).repeat(window_steps, 1, 1)
                total_loss += self.moment_loss(
                    mu_t=mu_pred_t, 
                    Sigma_t=Sigma_pred_t, 
                    mu_t_gt=torch.as_tensor(mu_gt, dtype=torch.float64, device=self.device)[:self.n_E].unsqueeze(0).repeat(window_steps, 1), 
                    Sigma_t_gt=torch.as_tensor(Sigma_gt, dtype=torch.float64, device=self.device)[:self.n_E, :self.n_E].unsqueeze(0).repeat(window_steps, 1, 1), 
                    lmd_mean=self.cfg.lmd_mean,
                    lmd_var=self.cfg.lmd_var, 
                    lmd_cov=self.cfg.lmd_cov, 
                    weights_temporal=None,
                )
                total_loss += self.regularisation(mu_pred, Sigma_pred, Sigma_eta)
                
                if self.cfg.lmd_slow > 0:
                    total_loss += self.cfg.lmd_slow * self._slowness_cost(W, mu_pred, Sigma_pred)
            
            total_loss.backward()
            return total_loss
        
        optimiser.step(closure)
        print("ADF optimisation done.")
        
    @torch.no_grad()
    def generate(
        self, 
        h_vec: np.ndarray, 
        t_max_ms: Optional[float] = None, 
        n_trials: int = 100, 
        window_ms: float = 50.0, 
    ):
        h = self.construct_input(h_vec).to(self.device)
        U = self.simulate(h, t_max_ms=t_max_ms, n_trials=n_trials)
        dt = float(self.dt)
        window_steps = int(np.round(window_ms / dt))
        mu_pred = U.mean(dim=1)
        U_m = U - U.mean(dim=1, keepdim=True)
        Sigma_pred = U_m.transpose(1, 2) @ U_m / max(U.shape[1] - 1, 1)
        mu_window = mu_pred[-window_steps:, :self.n_E].mean(dim=0).cpu().numpy()
        std_window = np.sqrt(np.diagonal(
            Sigma_pred[-window_steps:, :self.n_E, :self.n_E].mean(dim=0).cpu().numpy()
        ))
        return mu_window, std_window
