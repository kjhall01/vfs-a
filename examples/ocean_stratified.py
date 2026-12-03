"""Advance a three-layer unforced ocean using the coupled campaign’s Roquet EOS."""
import torch
from vfs.geometry.mesh import VoronoiMesh
from vfs.ocean import OceanColumn
from vfs.ocean.temperature.roquet import RoquetOcean


def main():
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(1)
    mesh = VoronoiMesh(n_cells=32, lloyd_iters=2, verbose=False)
    column = OceanColumn(3, total_depth=3000.)
    ocean = RoquetOcean(mesh, column)
    h = torch.tensor([500., 1000., 1500.]).expand(mesh.nCells, 3).clone()
    temperature = torch.tensor([17., 10., 4.])[None, :] + .4*mesh.cell_xyz[:, :1]
    salinity = torch.tensor([34., 35., 35.5])[None, :] + .05*mesh.cell_xyz[:, 1:2]
    state = ocean.state(u_e=torch.zeros(mesh.nEdges, 3), h=h,
        conservative_temperature=temperature, absolute_salinity=salinity, tracer=torch.ones(mesh.nCells, 3, 1))
    # CT is in degrees Celsius and Absolute Salinity is in g/kg.
    # Multiply layer contents by rho0 and horizontal area to obtain inventories.
    mass_per_metre = column.rho0 * mesh.cell_area[:, None]

    def inventories(state):
        heat = ocean.config.cp * (mass_per_metre * state.ocean.temp_h).sum()
        salt = (mass_per_metre * state.ocean.salt_h).sum() / 1000
        return heat, salt, ocean.total_energy(state)

    initial = inventories(state)
    with torch.no_grad():
        state, _ = ocean.step_with_report(state, 10.)
    final = inventories(state)
    for label, before, after in zip(("Heat (J)", "Salt (kg)", "Total energy (J)"), initial, final):
        print(f"{label}: initial={before.item():.12g}, change={(after-before).item():.6g}")


if __name__ == '__main__':
    main()
