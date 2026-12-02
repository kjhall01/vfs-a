"""Independent quadrature for the JMD95 energy regression."""
import numpy as np
import torch
from vfs.ocean.eos import jmd95_seawater_density


def gauss(order=24):
    x, w = np.polynomial.legendre.leggauss(order)
    return torch.tensor((x+1)/2), torch.tensor(w/2)


def independent_energy(state, order=24):
    """Integrate the existing EOS twice; no candidate energy helper/derivative."""
    node, weight = gauss(order)
    h,t,s = state.h,state.temperature(),state.salinity()
    bottom = -state.column.total_depth_like(h) + h.flip(-1).cumsum(-1).flip(-1)-h
    z = bottom[...,None]+h[...,None]*node
    path = z[...,None]*node
    g,rho0 = state.column.gravity,state.column.rho0
    p = -rho0*g*path/1e4
    rho = jmd95_seawater_density(s[...,None,None],t[...,None,None],p)
    ref = jmd95_seawater_density(torch.full_like(s[...,None,None],35.),torch.full_like(t[...,None,None],10.),p)
    parcel = g/rho0*z*((rho-ref)*weight).sum(-1)
    return (rho0*state.mesh.cell_area[:,None]*h*(parcel*weight).sum(-1)).sum()
