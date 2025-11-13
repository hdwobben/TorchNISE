import numpy as np
import matplotlib.pyplot as plt
import torch
import functools
from torchnise.spectral_functions import spectral_drude_lorentz_heom

import torchnise

torchnise.units.set_units(e_unit="cm-1",t_unit="fs")

def run(lam, dE, n_peak):
    dt=0.5
    total_time=1000
    realizations=10000
    device="cuda" #"cuda" for GPU "cpu" for CPU
    if device=="cuda":
        #torch.backends.cuda.preferred_linalg_library(backend="magma")
        torch.backends.cuda.preferred_linalg_library(backend="cusolver")
        #we find for some Hamiltonians that the magma backend is faster than cusolver.
        #while for other Hamiltonians the cusolver backend is faster.
        #we could not find a way to predict which backend is faster for a given Hamiltonian.
        #sometimes both are only abput as fast or even slower than cpu
        #other times we get a speedup of rouhgly 20x

    H = torch.tensor([[dE, 100],
                     [100, 0]])
    n_sites=H.shape[0]

    T = 300 #K
    Omega_k=torch.tensor([0,725,1200][:n_peak])/torchnise.units.HBAR
    lambda_k=torch.tensor([lam] * n_peak)
    gamma = 1/100
    v_k=torch.tensor([gamma] * n_peak)
    reorg = torch.tensor([lambda_k.sum()] * n_sites)

    spectralfunc=functools.partial(spectral_drude_lorentz_heom,omega_k=Omega_k,
                                lambda_k=lambda_k,vk=v_k,temperature=T)
    spectral_funcs=[spectralfunc]*n_sites #u can specify different spectral functions for different sites. for numerical spectral densites use interpolate1d from scipy

    psi0 = torch.zeros(n_sites)
    psi0[0] = 1

    population_i, t_axis_i = torchnise.nise.run_nise(H,realizations, total_time,dt, psi0,T, spectral_funcs,
                t_correction="reorg",reorg=reorg,mode="Population",averaging_method="standard", device=device,max_reps=8000
                ,save_interval=1)

    population, t_axis = torchnise.nise.run_nise(H,realizations, total_time,dt, psi0,T, spectral_funcs,
                   t_correction="none",mode="Population",averaging_method="standard", device=device,max_reps=8000
                   ,save_interval=1)

    fig, ax = plt.subplots()
    fig.suptitle(fr"$N_{{\text{{peak}}}}$ = {n_peak}, $\lambda$ = {lam} cm$^{{-1}}$, $\Delta E$ = {dE} cm$^{{-1}}$")

    ax.plot(t_axis_i, population_i[:, 0], label="TorchNISE, corrected")
    ax.plot(t_axis, population[:, 0], label="TorchNISE")
    ax.set_xlabel("time [fs]")
    ax.set_ylabel("$P_1$")
    ax.set_xlim(0, total_time)
    ax.set_ylim([ax.get_ylim()[0], 1])
    ax.legend()
    plt.show()

run(lam=250, dE=0, n_peak=1)