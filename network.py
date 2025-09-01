import numpy as np
from tqdm import tqdm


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
            (np.cos(self.theta_E[:, None] - self.theta_I[None, :]) - 1) / np.square(self.ls_conn)
        )
        W_IE = W_IE / np.sum(W_IE, axis=1, keepdims=True) * self.W_IE_magnitude
        
        W_EI = np.exp(
            (np.cos(self.theta_I[:, None] - self.theta_E[None, :]) - 1) / np.square(self.ls_conn)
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
        d_eta = (-self.eta + np.sqrt(2 * self.tau_noise) * self.L_noise @ np.random.normal(size=(self.L_noise.shape[0], ))) / self.tau_noise
        self.eta = self.eta + d_eta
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
