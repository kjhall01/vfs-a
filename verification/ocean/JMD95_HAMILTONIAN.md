# Active JMD95 ocean: energy-derived experimental runtime

This is a separately selected numerical formulation on top of draft #30
(`8efd7ff6f16d538e2438601d8d3b537f938ecb24`). It implements active potential
temperature and salinity, nonlinear pressure-dependent JMD95 density, and a
matched spatial energy budget. The archived ocean and constant-density model
remain unchanged, including defaults, fixtures and regression tolerances.

## Supported equations and ownership

```python
from vfs.ocean import Ocean
from vfs.ocean.jmd95 import JMD95Dynamics, checked_ssprk3

model = Ocean(mesh, column, dynamics=JMD95Dynamics(), stepper=checked_ssprk3)
```

See [Hamiltonian tests](../../tests/ocean/test_jmd95_hamiltonian.py). State remains the existing tensor-owned OceanState;
mesh and column belong to the model. `JMD95Energy` owns the energy definition and
its analytic derivatives. `JMD95Dynamics` pairs them with transport and reuses
the existing ocean kinetic-metric rotation. Neither new module imports atmosphere.
Shared spherical geometry and the existing SSPRK3 sequence remain shared.

| Symbol / stored field | Meaning | Units / location |
| --- | --- | --- |
| h | Positive material-layer thickness | m; cell/layer |
| u / u_e | Horizontal normal velocity | m/s; edge/layer |
| Theta / temp_h = h T | Potential-temperature content | m degC; cell/layer |
| Sigma / salt_h = h S | Practical-salinity content | m PSS-78; cell/layer |
| hq / tracer_h | Optional passive contents | concentration times m |
| z, eta | Height and surface displacement from fixed mean sea level | m |
| H_bottom | Fixed bathymetric depth | m, positive down |
| rho0 | Constant inertial reference density | kg/m3 |
| rho(T,S,p) | JMD95 in-situ density | kg/m3 |
| Psi | Parcel dynamic-enthalpy potential defined below | m2/s2 |
| A_c, A_e | Cell area and grad/div edge metric dc*dv | m2 |

T is the potential-temperature argument of the retained JMD95 polynomial
(the MITgcm implementation specifies IPTS-68 degrees Celsius), not in-situ or
Conservative Temperature. No temperature/salinity scale conversion is hidden.
Inviscid T and S are material scalars. Their volume inventories are conserved;
`temperature_content` is not heat in joules. There is no caloric EOS, entropy,
heat-release correction, nonlinear mixing parameterization, surface forcing,
vertical remapping, convection, open boundary or wetting/drying in this candidate.
Global wet geometry and static closed coast masks are supported by algebra tests.
No realistic coastline/bathymetry campaign is claimed.

## A pressure-dependent energy functional

Layers are ordered from top to bottom. Their physical boundaries are

```text
z_bottom,k = -H_bottom + sum_{j>k} h_j
z_top,k    = z_bottom,k + h_k
eta        = sum_k h_k - H_bottom.
```

Use the **fixed-datum** thermodynamic pressure
`p(z)=-rho0*g*z/10^4` in dbar and the reference column
`rho_ref(z)=JMD95(S0,T0,p(z))`, with T0=10, S0=35. Define this model's conventional
Boussinesq buoyancy and parcel potential as

```text
f(T,S,z) = g [rho(T,S,p(z)) - rho_ref(z)]/rho0 = -buoyancy
Psi(T,S,z) = integral_0^z f(T,S,x) dx.
```

In particular Psi_z=f for the continuum integral, so moving a material parcel
changes this energy by minus buoyancy work. The reference density removes the
resting reference column's compressibility profile. This is an explicit choice
of modeled buoyancy; it is not a claim of exact equivalence to every seawater
Boussinesq convention. The reference contribution is part of the functional.

The dynamic-enthalpy approach is motivated by
[Young (2010), DOI 10.1175/2009JPO4294.1](https://doi.org/10.1175/2009JPO4294.1)
and the thermodynamic consistency discussion in
[Tailleux, Boussinesq thermodynamic consistency](https://arxiv.org/abs/1011.5071).
Our conventional density-anomaly buoyancy, potential-temperature material
variable and discrete layered construction are specified here; they are not
asserted to be Young's complete thermodynamic system (which uses Conservative
Temperature and a specific-volume buoyancy). For adiabatic material T/S this
potential gives the explicitly modeled mechanical/dynamic-enthalpy invariant.
It does not establish diabatic total-seawater-energy conservation.

EOS pressure must be a fixed function of physical height for this derivation.
The archived solver uses depth below the instantaneous free surface instead.
The candidate therefore deliberately changes the pressure convention, not just
an EOS flag. Near a positive free surface p is slightly negative sea pressure:
the signed polynomial is used without a pressure floor. Physical EOS validity
under extreme extrapolation is not established by the finite/positive-density
checks. This candidate is for small free-surface excursions and oceanic T/S.

The Hamiltonian is

```text
H = rho0/2 sum_e,k A_e I(h)_e,k u_e,k^2
  + rho0*g/2 sum_c A_c eta_c^2
  + rho0 sum_c,k A_c integral_zbottom^ztop Psi(T_k,S_k,z) dz.
```

Replacing the last term with `g sum A h rho'(T,S,p(zmid)) zmid` would introduce
extra pressure-derivative forces. That simpler expression is not this nonlinear
EOS Hamiltonian. A pressure-independent affine anomaly reduces the continuum
last term to the linear-EOS expression in #30. Constant reference composition
has zero anomaly energy, but its content derivatives are still nonzero: setting
the anomaly energy value to zero alone does not make active scalars passive.

## Exact derivatives of the chosen quadrature

Both height integrals use fixed Gauss-Legendre quadrature (default order 4).
The quadrature *defines the discrete Hamiltonian*. Its moving nodes are included
in the derivatives, so energy cancellation does not rely on quadrature accuracy.
The independent 16/24-point checks separately measure integration accuracy.

For parcel nodes x_i=z xi_i and weights w_i,

```text
Psi_q   = z sum_i w_i f(T,S,x_i)
Psi_q,T = z sum_i w_i f_T(T,S,x_i)
Psi_q,S = z sum_i w_i f_S(T,S,x_i)
Psi_q,z = sum_i w_i [f(T,S,x_i) + x_i f_z(T,S,x_i)].
```

Analytic JMD95 partials include the dbar-to-bar factor. `jmd95_partials` groups
the existing polynomial in Horner form; its value and derivatives are tested
against the retained EOS and autograd. Keeping the new evaluator local avoids
changing the archived evaluator's arithmetic. This small coefficient duplication
is intentional and covered by equivalence tests. The MITgcm documented density
check at S=35.5, T=3, p=3000 dbar is 1041.83267 kg/m3, at its published precision:
[MITgcmutils source](https://github.com/MITgcm/MITgcm/blob/master/utils/python/MITgcmutils/MITgcmutils/density.py).

Let < > denote layer quadrature at z_bottom+h xi, and let E_b,c be the cell's
anomaly energy divided by rho0 A_c. At fixed stored contents Theta and Sigma,

```text
b_T,k = d E_b,c/d Theta_k = <Psi_T>_k
b_S,k = d E_b,c/d Sigma_k = <Psi_S>_k
b_h,k = d E_b,c/d h_k
      = <Psi>_k - T_k<Psi_T>_k - S_k<Psi_S>_k
        + h_k<xi Psi_z>_k + sum_{j<k} h_j<Psi_z>_j.
```

The final sum accounts for lifting every layer above k. Differentiating at
fixed concentrations would miss the two negative content terms. Production
uses these analytic expressions, not autograd-generated tendencies. Tensor
operations remain differentiable; independent tests use AD and finite differences.

## Paired operators and the zero-velocity issue

Let b_h, b_T, b_S now include the full H derivatives divided by rho0 A_c.
Use velocity-independent arithmetic face concentrations T_f, S_f and q_f:

```text
F           = I(h) u
h_dot       = -D F
Theta_dot   = -D(F T_f)
Sigma_dot   = -D(F S_f)
(hq)_dot    = -D(F q_f)
u_dot       = R_skew(u) - G b_h - T_f G b_T - S_f G b_S.
```

The discrete grad/div adjoint identity gives scalar work
`rho0 sum A_e F [G b_h + T_f G b_T + S_f G b_S]`.
Because `H_u=rho0 A_e F`, momentum cancels it. The unchanged ocean rotation is
skew in that same kinetic metric and does no work. This gives an energy-derived
skew evolution operator, with global closed-boundary volume and scalar inventories.
It does **not** prove a discrete Poisson bracket, Jacobi identity, PV or enstrophy
conservation. The inherited rotation/kinetic accuracy limitations in #28 remain.
SSPRK3 adds temporal truncation error; it is not an energy-preserving time map.

The atmospheric work supplied the design lesson: separate a consistent baseline
from dissipative transport corrections, and identify where their energy goes.
The new baseline uses the same centered traces in scalar fluxes and the matched
force. It does not import atmospheric Gibbs means or silently center only the
force while leaving donor scalar fluxes. Therefore no donor sign switch enters
this pressure force. Any future limiter requires a new, ocean-specific budget
for its mixing work; adding donor fluxes alone would break this argument.

Centered transport does not enforce scalar bounds. `checked_ssprk3` validates
all three full Euler endpoints **before** the SSP convex combinations, then the
final state. It rejects negative salinity, nonfinite tensors or invalid thickness
and density without clipping, retrying or shrinking dt. This is an explicit
acceptance policy, not a monotonicity, positivity or wave-CFL theorem. Negative
Celsius temperature is allowed. Use the checked stepper explicitly; the generic
Ocean facade does not automatically select it when a dynamics object changes.
Other integrators need their own stage acceptance and energy-error assessment.
