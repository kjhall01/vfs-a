import torch
from vfs import VoronoiMesh
from vfs.ocean import OceanColumn
from vfs.ocean.stratified import StratifiedOcean, AdaptiveThermalRemapper, OceanSurfaceFluxes
from vfs.ocean.temperature.roquet import RoquetOcean


def setup(cells,layers,patch=False,quadrature_order=4):
    mesh=VoronoiMesh(n_cells=cells,lloyd_iters=0,rotation_scheme='compatible')
    options={} if quadrature_order==4 else {'quadrature_order':quadrature_order}
    ocean=StratifiedOcean(mesh,OceanColumn(layers,total_depth=100.),**options)
    r=torch.linspace(0,1,layers+1,dtype=torch.float64)[None]
    interfaces=100*(r+.15*mesh.cell_xyz[:,:1]*torch.sin(2*torch.pi*r)/(2*torch.pi))
    h=interfaces[:,1:]-interfaces[:,:-1];z=(interfaces[:,1:]+interfaces[:,:-1])/2
    he=mesh.cell_to_edge(h);ze=he.cumsum(-1)-he/2
    t=10+2.5*(1-torch.tanh((z-20)/5));s=35-.1*(t-10)
    u=.004*torch.exp(-ze/25)*(1+.2*mesh.edge_xyz[:,2:3])
    state=ocean.state(u_e=u,h=h,temperature=t,salinity=s,tracer=(1+torch.sin(z/30))[...,None])
    k=torch.full_like(h,1e-4)
    if patch:k=torch.where(mesh.cell_xyz[:,2:3]>.95,k*1e-6,k)
    return ocean,state,k


def forced_column(cells,layers,compiled):
    o,e,k=setup(cells,layers);o.warm_start=True;o.remapper=AdaptiveThermalRemapper()
    if compiled:o.compile_thermodynamics()
    s=o.check_state(e);cell=lambda x:torch.full_like(s.h[:,0],x)
    f=dict(surface_stress=.05*torch.ones_like(s.u_e[:,0]),shortwave=cell(200),surface_heat=cell(-50),
        surface_fluxes=OceanSurfaceFluxes(precipitation=cell(1e-5),evaporation=cell(5e-6),sensible_heat=cell(-10),latent_heat=cell(-12.5),water_energy_flux=cell(.25),water_momentum_flux=torch.zeros_like(s.u_e[:,0])))
    return o,e,s,k,f


def eddy_front(cells=32, layers=8, radius=100000.0, eddy_energy=0.1, front="density"):
    mesh = VoronoiMesh(n_cells=cells, radius=radius, lloyd_iters=2, verbose=False)
    model = RoquetOcean(mesh, OceanColumn(layers, total_depth=1000.0))
    h = torch.full((cells, layers), 1000.0 / layers)
    z = -(torch.arange(layers) + 0.5) * 1000.0 / layers
    ct = torch.full_like(h, 10.0)
    sa = 35.0 - 0.001 * z[None, :] + 0.15 * mesh.cell_xyz[:, 1:2]
    if front == "cold":
        ct = 0.001 * z[None, :] + 0.05 * mesh.cell_xyz[:, :1]
        sa = 35.0 - 0.0001 * z[None, :] - 0.05 * mesh.cell_xyz[:, :1]
    elif front == "warm":
        ct = 15.0 + 0.005 * z[None, :] + 0.5 * mesh.cell_xyz[:, :1]
        sa = 35.0 - 0.0003 * z[None, :] - 0.1 * mesh.cell_xyz[:, 1:2]
    elif front != "density":
        raise ValueError("unknown front")
    tracer = (1.0 + 0.2 * mesh.cell_xyz[:, :1] + 0.1 * torch.cos(z / 1000.0))[..., None]
    state = model.state(
        u_e=torch.zeros(mesh.nEdges, layers),
        h=h,
        conservative_temperature=ct,
        absolute_salinity=sa,
        tracer=tracer,
        tke=1e-4,
        eddy_energy=eddy_energy,
    )
    return model, state
