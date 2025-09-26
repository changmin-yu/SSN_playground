import numpy as np
import pickle

import torch

from generative_models import GSMConfig, GaussianScaleMixture
from network import RingSSNConfig, StochasticSamplingRingSSN


def main():
    sample_gsm_logs = "logs/sample_gsm.pkl"
    try:
        with open(sample_gsm_logs, "rb") as f:
            h_vec, mu_e, Sigma_e = pickle.load(f)
        f.close()
    except:
        gsm_config = GSMConfig()
        gsm = GaussianScaleMixture(gsm_config, generic_implementation=True)
        contrasts = [0.0, 0.125, 0.25, 0.5, 1.0, 2.0]

        data, posterior_moments_y, posterior_moments_u = gsm.full_inference(
            contrasts=contrasts
        )
        A = gsm.A
        h_vec = []
        mu_e = []
        Sigma_e = []
        for z in contrasts:
            h_vec.append(np.concatenate([
                A.T @ data[z]["x"],
                A.T @ data[z]["x"],
            ], axis=0) / 15)
            mu_e.append(posterior_moments_u[z]["mu"])
            Sigma_e.append(posterior_moments_u[z]["cov"])
        
        with open(sample_gsm_logs, "wb") as f:
            pickle.dump((h_vec, mu_e, Sigma_e), f)
        f.close()

    ssn_config = RingSSNConfig()
    ssn_config.device = "cuda"
    ssn = StochasticSamplingRingSSN(ssn_config, h_vec=h_vec)
    
    ssn.train_stochastic(
        h_vec=h_vec,
        mu_e=mu_e,
        Sigma_e=Sigma_e, 
        zero_up_to_fn=lambda it, T: int(np.clip(T * it/200.0, 0, T - int(0.05*T))), 
    )
    
    ssn.train_adf(
        h_vec=h_vec,
        mu_e=mu_e,
        Sigma_e=Sigma_e, 
    )
    
    torch.save(ssn, "logs/test_ssn_model.pt")
    
    ssn_pred_moments = []
    for h in h_vec:
        mu_hat, std_hat = ssn.generate(
            h_vec=h, 
            t_max_ms=500.0, 
            n_trials=100, 
            window_ms=50.0, 
        )
        ssn_pred_moments.append((mu_hat, std_hat))

    return ssn_pred_moments


if __name__ == "__main__":
    ssn_pred_moments = main()
    