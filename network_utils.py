import torch
import torch.nn.functional as F
import numpy as np


def ring_angles(n_unit: int, period: float = np.pi, device: str = "cpu"):
    return torch.arange(n_unit, dtype=torch.float64, device=device) * period / n_unit


def circulant_Gaussian_kernel(
    theta_i: torch.Tensor,
    theta_j: torch.Tensor,
    a_xy: torch.Tensor, 
    width: torch.Tensor, 
):
    # connectivity kernel
    return a_xy * torch.exp(
        (torch.cos(2 * (theta_i[:, None] - theta_j[None, :])) - 1) / (width ** 2)
    )
    
    
def toeplitz_circulant_from_top_row(kernel_top_row: torch.Tensor):
    n = len(kernel_top_row)
    ind = (torch.arange(n)[:, None] - torch.arange(n)[None, :]) % n
    return kernel_top_row[ind]


def construct_block_circulant_weight_matrix(
    nE: int, 
    nI: int, 
    a_EE: torch.Tensor, 
    a_EI: torch.Tensor, 
    a_IE: torch.Tensor, 
    a_II: torch.Tensor, 
    d_EE: torch.Tensor, 
    d_EI: torch.Tensor,
    d_IE: torch.Tensor,
    d_II: torch.Tensor,
    device: str = "cpu",
):
    theta_E = ring_angles(nE, device=device)
    theta_I = ring_angles(nI, device=device)

    W_EE_top_row = circulant_Gaussian_kernel(theta_E, theta_E, a_EE, d_EE)[0]
    W_EI_top_row = circulant_Gaussian_kernel(theta_E, theta_I, a_EI, d_EI)[0]
    W_IE_top_row = circulant_Gaussian_kernel(theta_I, theta_E, a_IE, d_IE)[0]
    W_II_top_row = circulant_Gaussian_kernel(theta_I, theta_I, a_II, d_II)[0]
    
    W_EE = toeplitz_circulant_from_top_row(W_EE_top_row)
    W_EI = -toeplitz_circulant_from_top_row(W_EI_top_row)
    W_IE = toeplitz_circulant_from_top_row(W_IE_top_row)
    W_II = -toeplitz_circulant_from_top_row(W_II_top_row)
    
    W_top = torch.cat([W_EE, W_EI], dim=1) # should it actually be W_IE?
    W_bottom = torch.cat([W_IE, W_II], dim=1)
    W = torch.cat([W_top, W_bottom], dim=0)
    
    return W


def construct_circulant_cov_ou_noise(
    nE: int, 
    nI: int, 
    sigma_E: torch.Tensor, 
    sigma_I: torch.Tensor, 
    d_sigma: torch.Tensor, 
    rho: torch.Tensor, 
    device: str = "cpu",
):
    theta_E = ring_angles(nE, device=device)
    theta_I = ring_angles(nI, device=device)

    Sigma_EE_top_row = circulant_Gaussian_kernel(theta_E, theta_E, sigma_E**2, d_sigma)[0]
    Sigma_EI_top_row = circulant_Gaussian_kernel(theta_E, theta_I, rho * sigma_E * sigma_I, d_sigma)[0]
    Sigma_II_top_row = circulant_Gaussian_kernel(theta_I, theta_I, sigma_I**2, d_sigma)[0]
    
    Sigma_EE = toeplitz_circulant_from_top_row(Sigma_EE_top_row)
    Sigma_EI = toeplitz_circulant_from_top_row(Sigma_EI_top_row)
    Sigma_IE = Sigma_EI.T
    Sigma_II = toeplitz_circulant_from_top_row(Sigma_II_top_row)
    
    Sigma_top = torch.cat([Sigma_EE, Sigma_EI], dim=1)
    Sigma_bottom = torch.cat([Sigma_IE, Sigma_II], dim=1)
    Sigma = torch.cat([Sigma_top, Sigma_bottom], dim=0)
    
    return Sigma
