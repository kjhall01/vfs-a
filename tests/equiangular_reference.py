"""Manufactured vector-field errors for the equiangular refinement test."""
import torch
from vfs.geometry import EquiangularGrid


def measure(n, poles, mode):
    lat=torch.linspace(90.,-90.,n+1,dtype=torch.float64) if poles else torch.linspace(90.-90/n,-90.+90/n,n,dtype=torch.float64)
    lon=torch.arange(2*n,dtype=lat.dtype)*180/n
    g=EquiangularGrid.from_coordinates(lat,lon,radius=1.)
    p,l=map(torch.deg2rad,g.meshgrid())
    if mode=='axial':
        q=p.sin();gu=torch.zeros_like(q);gv=p.cos();eigenvalue=2
    elif mode=='tilted':
        q=p.cos()*l.cos();gu=-l.sin();gv=-p.sin()*l.cos();eigenvalue=2
    elif mode=='degree2':
        q=p.sin()*p.cos()*l.cos();gu=-p.sin()*l.sin();gv=(2*p).cos()*l.cos();eigenvalue=6
    else:
        raise ValueError(mode)
    u,v=gu+gv,gv-gu
    fields={'div':(g.div_from_collocated(u,v),-eigenvalue*q),
            'curl':(g.curl_from_collocated(u,v),eigenvalue*q),
            'stress_curl':(g.curl_from_collocated(.1*u,.1*v),.1*eigenvalue*q),
            'rotational_div':(g.div_from_collocated(gv,-gu),torch.zeros_like(q)),
            'irrotational_curl':(g.curl_from_collocated(gu,gv),torch.zeros_like(q))}
    row={'nlat':g.nlat,'nlon':g.nlon,'layout':'pole' if poles else 'center','mode':mode}
    for name,(actual,exact) in fields.items():
        err=actual-exact
        row[name]={'rms':float(g.mean(err.square()).sqrt()),
                   'polar_max':float(err[[0,-1]].abs().max()),
                   'polar_band_max':float(err[p.abs()>=torch.deg2rad(p.new_tensor(75.))].abs().max()),
                   'interior_max':float(err[1:-1].abs().max()),
                   'global_integral':float(g.integral(actual))}
    return row
