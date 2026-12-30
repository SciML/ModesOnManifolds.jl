# Air-gap block for rotating machines

## Prior art

**Summary.** The method is established. Replacing the air gap by its Fourier solution dates
from 1982, and applying rotation as one phase factor per harmonic, a symmetric operator, torque
from the harmonics and torque that is smooth in the rotor angle on non-matching meshes were all
published by 2005 or 2021. What this package can add is packaging, listed at the end, and not a
new numerical method.

**Air-gap element.** Abdel-Razek, Coulomb, Féliachi and Sabonnadière (IEEE Trans. Magn. 18(2),
655–659, 1982, [abstract](https://scilit.com/publications/0b9f2f797fe23b5960d07403a72f2667))
couple an analytical solution of Laplace's equation in the gap to finite elements in the iron.
De Gersem and Weiland ([2005, arXiv:2312.16984](https://arxiv.org/abs/2312.16984)) restate it
as a spectral Dirichlet-to-Neumann operator between finite element nodes. Their paper has the
rotation as a diagonal matrix of phasors, a proof that the operator is real and symmetric,
application by fast Fourier transforms without assembling the matrix, a preconditioned
conjugate gradient solver, torque from the harmonics, skew, and small eccentricity. They match
at nodes, which they call a variational crime, leave out order 0, and mention non-uniform nodes
through non-equispaced transforms. They explain why the element "did not become standard": it
puts "a cumbersome, dense block" into a sparse matrix.

**Harmonic mortar methods.** A single interface circle with trigonometric Lagrange multipliers:
De Gersem and Weiland (IEEE Trans. Magn. 40, 545–548, 2004, cited in the next paper) and Egger,
Harutyunyan, Löscher, Merkel and Schöps ([2021, arXiv:2112.05572](https://arxiv.org/abs/2112.05572)).
The latter integrates finite element shape functions against the harmonics, allows non-matching
meshes, builds the coupling matrix for one angle and rotates it, and proves that the torque
satisfies the discrete energy balance and is infinitely differentiable in the angle. It is a
saddle-point problem and is stable only if the number of harmonics is not too large; the paper
reports instability at order 250 for its mesh.

**Moving band and sliding interfaces.** The usual alternatives remesh one layer of the gap, or
interpolate across a sliding circle. They keep the matrix sparse. The air-gap element paper
and Meeker ([FEMM](https://femm.info/wiki/SlidingBand)) both describe their weakness: a band of
first-order triangles changes topology as the rotor moves, which gives torque ripple or a
discontinuous back-EMF. FEMM therefore keeps a fixed ring of quadrilaterals and interpolates its
nodes from both meshes by cubic splines, so the matrix is once continuously differentiable in the
angle. FEMM's page objects to the air-gap element that it "decreases the sparsity of the global
stiffness matrix and increases solution time"; the measurements below agree.

**Subdomain models.** Slotless surface-magnet machines have closed-form fields: Zhu, Howe and
Chan ([IEEE Trans. Magn. 38(1), 229–238, 2002](https://eprints.whiterose.ac.uk/id/eprint/874/)).
Their equations (15) to (18) are a reference solution here. Exact models with semi-closed
slots exist too ([IEEE Trans. Magn., 2011](https://hal.science/hal-00558543)), for iron of
infinite permeability.

**Tools.**

| Tool | Gap treatment found | Source |
|---|---|---|
| FEMM | fixed band of quadrilaterals, cubic interpolation to both meshes, smooth torque | [Meeker 2018](https://femm.info/wiki/RotorMotion) |
| GetDP/ONELAB | the machine template calls `MovingBand2D` | [template](https://gitlab.onelab.info/doc/models/-/tree/master/ElectricMachines) |
| Ansys Maxwell | moving parts enclosed in a "band" object with its own gap mesh | [workshop](https://innovationspace.ansys.com/courses/wp-content/uploads/sites/5/2021/07/MAXW_GS_2020R2_EN_WS03.1.pdf), search summary only |
| Motor-CAD, JMAG, Pyleecan | not established | no usable source found |
| Julia | no machine or air-gap package found in two searches | absence is not proven |

**What may be new, as packaging.** I found no open implementation that offers the gap as a
separate block of constant real arrays with conservative ports for a system-level model, smooth in
the angle through `cos(mα)` and `sin(mα)`, with the exact derivative in the angle and batches of
angles. I searched only briefly, so this is "not found", not "does not exist".

Eliminating the gap field makes the operator a sum of positive semidefinite terms, one per
harmonic. It therefore has no stability limit on the number of harmonics, unlike the harmonic
mortar method, but too many still cost accuracy (see Results). This is not new: it belongs to
the air-gap element family. Nor is integrated instead of nodal matching, since De Gersem and
Weiland present nodal matching as their departure from the earlier formulations.

**Not verified.** The 1982 paper beyond its abstract; its second-order successor in FLUX; the
2004 paper; the original moving-band papers; the author list of the 2011 slot model; how
Maxwell treats the band internally.

## Port block: arrays and conventions

```julia
gap = AirGap(θ_rotor, θ_stator, r1, r2; orders, reluctivity = 1/μ0, rotor_elements = nothing,
             stator_elements = nothing, sectors = 1, antiperiodic = false, ArrayType = Array, T = Float64)
K  = airgap_matrix(gap, α)                    # [rotor; stator] ordering, symmetric
dK = airgap_matrix(gap, α; derivative = 1)    # any order; diagonal blocks are zero
f_rotor, f_stator = airgap_flux(gap, u_rotor, u_stator, α; derivative = 0)   # matrix-free
airgap_energy(gap, u_rotor, u_stator, α)
airgap_torque(gap, u_rotor, u_stator, α; derivative = 0)
airgap_stress_torque(gap, u_rotor, u_stator, α, r)
AirGapOperator(gap, α; derivative = 0)         # matrix-free, with size, * and mul!
airgap_field(gap, u_rotor, u_stator, α, r, θ)  # (; A, Br, Bθ), θ in the stator frame
```

- **Equation.** Unknowns are nodal values of `A_z` in Wb/m. The finite element system is
  `K_fe u + K(α) u = load`, with `K_fe = ∫ν∇φ_i·∇φ_j` over rotor and stator only and no
  other term on the two circles. Everything is per metre of axial length.
- **Sign.** `f = K(α) u` is the boundary term `-∮ ν ∂A/∂n φ_i` of the finite element weak form,
  with `n` pointing out of the finite element region into the gap: an integrated nodal load in
  A, not an average. With `A` as potential and `-ν∇A` as flux density, `f` is **positive into the
  block**, and `u'f` is twice the energy in the gap.
- **Compared with `cylinder_ports`.** The sign is the same. The block here is an admittance
  (potential in, flux out), the inverse kind of the cylinder's matrix `S` (flux in, potential
  out). The cylinder's flow `j_i` is the total through a port, spread as `j_i N_i / A_i`, and its
  read-out is an average. The nodal loads of that flow are `G (j ./ A)` with `G_ik = ∮ N_i N_k`.
- **Quadrature.** The integrals of `φ_i cos(mθ)` are done with enough Gauss points per element
  to be exact to round-off (checked against the closed form for hat functions, 1e-13). A caller who
  supplies the rule, `circle_trace(θ, W, orders)`, must resolve the highest order: with linear
  elements and orders up to half the node count, 1, 2, 3, 4 and 6 points per element gave errors
  of 25 %, 2.6 %, 8e-4, 1e-5 and 5e-10. The balance of fluxes does not reveal a poor rule: with
  one point it closed to 1e-12 while the torque was off by more than 10 %.
- **Angles.** `θ_rotor` is in the rotor's frame and never changes. Rotor node `j` is at
  `θ_rotor[j] + α`, counter-clockwise positive. Node order is the caller's, and `u` uses it too.
- **Elements.** By default neighbouring nodes are joined linearly. For quadratic elements pass
  a `3 x n` matrix of positions in `θ_rotor`, one column per boundary element.
- **Sectors.** With `sectors = S` list the nodes of one sector without the repeated end node.
  `K` and `f` are for one sector; energy and torque are for the whole machine.
- **Torque** is on the rotor, positive towards increasing `α`, in N m per metre. Its
  derivative in the nodal potentials of one sector is `-S` times the flux with `derivative = 1`.

The stored arrays (`M` orders, cosine rows first, then sine rows). `airgap_ports(gap)` returns
them as plain `Array{Float64}`; see the hand-off section.

| Field | Size | Meaning |
|---|---|---|
| `gap.orders` | `M` | angular orders `m` |
| `gap.rotor`, `gap.stator` | `2M x n` | `B`: weights `∫ φ_i cos(mθ)/√π`, `∫ φ_i sin(mθ)/√π` (`1/√(2π)` for `m = 0`), times `√S` |
| `gap.self`, `gap.mutual` | `2M` | `ν m coth(mL)` and `-ν m csch(mL)`, `L = ln(r2/r1)`; `±ν/L` for `m = 0` |
| `gap.rotor_self`, `gap.stator_self` | `n x n` | the two diagonal blocks of `K`, independent of `α` |

The coupling block is `K_sr(α) = B_stator' * Diagonal(mutual) * R(α) * B_rotor`, where `R(α)` turns
the pair of order `m`: `cos' = cos(mα) cos - sin(mα) sin` and `sin' = sin(mα) cos + cos(mα) sin`.

## Results

`motor/` is a validation fixture. The machine is invented: 4 poles, 12 slots with semi-closed
openings, surface magnets, a 1 mm gap, in two dimensions. Rotor and stator are meshed separately
with Ferrite (160 and 240 nodes on the circles on the coarse mesh, twice that on the fine one).
Everything except the gap operator is shared. Two conventional methods fill the space between the
same two circles:

- **Moving band:** one layer of linear triangles meshed anew at each angle, with torque from
  Arkkio's formula.
- **Sliding band:** our implementation of FEMM's scheme, a fixed ring of quadrilaterals with
  cubic interpolation from the rotor nodes. The ring has one element per stator edge and shares
  the stator nodes, where FEMM interpolates both sides. It uses bilinear elements and torque by
  virtual work, where FEMM uses elements of constant flux density and a Fourier transform along
  the centreline. FEMM itself was not run.

`motor/run_motor.jl` produces the numbers and `motor/results/run_motor.log` holds the output;
`motor/plot.jl` draws `motor/results/comparison.png`.

**In short.** Against the moving band the block is more accurate and free of mesh noise. Against
the sliding band its torque is no more accurate, and it is slower. What remains is a more accurate
gap field, less mesh noise, derivatives of every order in the angle, and no need for a layer of
elements between the circle and the nearest corner.

**Known answers.** With finite elements on both sides the block reproduces the slotless machine
of Zhu, Howe and Chan. The error of `B_r` falls at second order to 1.8e-4 with linear elements,
and is 1.3e-5 with quadratic ones. The torque error stops at 1.3e-5 for both quadratic meshes,
probably because the reference treats the thin current layer as a sheet. The field formula is
theirs; the torque reference is our Lorentz force of the sheet in that field
(`motor/check_slotless.jl`). For the slotted machine with linear
iron the torque equals `-d/dα` of the minimised energy functional to 3e-9.

**Accuracy with saturating iron**, relative rms error over 101 angles against quadratic elements
with 61,120 unknowns. "Block, no layer" ends the meshes at the magnet surface and the bore.

| Mesh | Gap | Unknowns | Cogging | Loaded torque | `B_r` in the gap | Mean torque, N m/m | Ripple, N m/m |
|---|---|---|---|---|---|---|---|
| coarse | block, 80 orders | 4,320 | 14.6 % | 0.61 % | 1.6 % | 98.15 | 19.45 |
| coarse | moving band | 4,320 | 18.0 % | 0.78 % | 4.1 % | 98.59 | 19.98 |
| coarse | sliding band | 4,320 | 15.0 % | 0.62 % | 4.1 % | 98.16 | 19.59 |
| coarse | block, no layer, 120 orders | 3,920 | 15.4 % | 0.63 % | 1.3 % | 98.19 | 19.63 |
| fine | block, 160 orders | 15,680 | 4.6 % | 0.20 % | 0.57 % | 98.27 | 17.90 |
| fine | moving band | 15,680 | 6.7 % | 0.28 % | 2.9 % | 98.38 | 18.34 |
| fine | sliding band | 15,680 | 4.4 % | 0.19 % | 2.2 % | 98.27 | 17.91 |
| fine | block, no layer, 240 orders | 14,880 | 4.0 % | 0.17 % | 0.34 % | 98.29 | 17.86 |
| finest | moving band | 59,520 | 3.4 % | 0.14 % | 2.6 % | 98.34 | 17.64 |
| finest | sliding band | 59,520 | 1.5 % | 0.07 % | 1.2 % | 98.32 | 17.41 |
| reference | block, quadratic | 61,120 | | | | 98.34 | 17.25 |

The reference uses the block, so the rows for the finest bands are the independent check: their
mean torques differ from it by 0.0001 and 0.026 N m/m. Most of the error is the iron mesh, which all
methods share. The bands' `B_r` is constant along each element, which costs them accuracy in that
column.

**Mesh noise**, linear iron, cogging torque sampled every 0.05 degrees: amplitude of all torque
harmonics of order 240 and above, in N m/m, where the peak torque is 8.4.

| Mesh | Moving band | Sliding band | Block, orders = half the coarser node count | Block, 480 orders |
|---|---|---|---|---|
| coarse | 0.44 | 0.20 | 1.1e-8 | 0.077 |
| fine | 0.25 | 0.017 | 1.3e-7 | 0.0017 |
| coarse, no layer | 1.7 | 0.88 | 1.6e-9 | 5.9e-4 |
| fine, no layer | 0.94 | 0.61 | 7.7e-6 | 3.2e-5 |

Without the layer, half the node count is too few orders for the block, see below.

The block's torque is always smooth in the angle, but smooth is not the same as free of mesh
effects. With many orders it ripples at the mesh-passing order, because hat functions have
Fourier content beyond half their node count that belongs to the mesh and not to the field.

**Choosing the number of orders.** There are two bounds. Enough orders are needed to resolve
the field at the distance from the circle to the nearest corner, and more than half the node
count of the coarser circle brings in mesh ripple. A rule that met both here, on one machine and
two meshes: keep one layer of elements between the circles and the nearest
corner or magnet edge, and take half the node count of the coarser circle. The cogging
torque then differs from that with 480 orders by 1.4 % (coarse; the 480-order curve itself has
mesh ripple there) and 0.05 % (fine), well below the mesh error. Without that layer the corners lie on the circle, the field there has many more
harmonics, and the same choice is useless (38 % on the coarse mesh): take 3/4 of the node count.
Do not pick the number by the error against a reference: 40 orders looks better than 80 on the
coarse mesh only because two errors cancel.

**Time per rotor position**, in milliseconds, CPU with 4 threads, medians over 101 angles. The
machine was shared (load average about 15). Two runs of the same code differed by up to a factor
of 2; this is the second.

| Case | Mesh | Block | Moving band | Sliding band |
|---|---|---|---|---|
| saturating iron, under load | coarse | 14 | 15 | 10 |
| saturating iron, under load | fine | 108 | 36 | 37 |
| linear iron, full system | coarse | 7.6 | 6.1 | 6.4 |
| linear iron, full system | fine | 50 | 23 | 29 |
| linear iron, condensed to the circles | coarse | 1.3 | 0.9 | 1.0 |
| linear iron, condensed to the circles | fine | 6.4 | 7.7 | 4.2 |

On the coarse mesh the differences are within that noise. On the fine mesh with saturating iron the
block took 1.5 to 3 times as long as the bands in the two runs. Condensing linear iron to the
circles once saves about a factor of 3 to 8 per position with every method.

**Sparsity.** Can explicit modal unknowns replace the dense block? One factorisation of the fine
mesh with linear iron, full circle:

| System | Unknowns | Entries | Entries in factors | Cholesky or LDLᵀ, ms | Error |
|---|---|---|---|---|---|
| dense block, 80 or 160 orders | 15,680 | 773,920 | 922,250 | 36 to 42 | reference |
| fluxes `h` as unknowns, 80 orders | 16,001 | 391,033 | 649,422 | 58 | 2e-12 |
| fluxes `h` as unknowns, 160 orders | 16,321 | 647,979 | 959,374 | 141 | 2e-12 |
| `q` and `h` as unknowns, 160 orders, LU | 16,968 | 649,276 | 6,812,908 | 427 | 9e-5 |
| sliding band | 15,680 | 139,520 | 672,686 | 12 | |
| moving band | 15,680 | 134,080 | 592,302 | 11 | |

The factors are one triangle for Cholesky and LDLᵀ, and both triangles in the LU row.

No. The matrices `B` are dense too. Modal unknowns halve the entries if the orders are few compared
with the nodes, but did not make the factorisation faster than Cholesky of the dense block. FEMM's
criticism stands for a sparse direct solver. The iterative solver of De Gersem and Weiland, which
avoids the dense block, is not implemented here. Modal unknowns are useful for another reason:
the angle then enters only a few entries per order, as `cos(mα)` and `sin(mα)`.

## Hand-off: the block in a component-based model

For someone who rebuilds the machine in a system-modelling package. Whether such a host can
assemble a two-dimensional rotor and stator with saturating steel is not confirmed; the fixture in
`motor/` does that part itself and does not depend on the answer.

**Getting the arrays.** This runs on its own, without FFTW:

```julia
using ModesOnManifolds
S, n_r, n_s = 4, 40, 60                              # one antiperiodic pole of four
r1, r2 = 0.024 + 0.001 / 3, 0.025 - 0.001 / 3        # m
θr, θs = (2π / S) .* (0:(n_r - 1)) ./ n_r, (2π / S) .* (0:(n_s - 1)) ./ n_s
gap = AirGap(θr, θs, r1, r2; orders = 80, sectors = S, antiperiodic = true)
p = airgap_ports(gap)      # (; orders, B_rotor, B_stator, g_self, g_mutual, reluctivity, sectors, r1, r2)
```

If the host has its own shape functions, `circle_trace(θ, W, orders; sectors)` takes quadrature points
and weights, and `AirGap(B_rotor, B_stator, orders, r1, r2; sectors)` takes the result.

| Array | Size | Unit | Meaning |
|---|---|---|---|
| `orders` | `M` | | angular orders `m`; here 2, 6, ... 78 |
| `B_rotor`, `B_stator` | `2M x nodes` | 1 | cosine rows `1:M`, sine rows `M .+ (1:M)`; columns in the caller's node order |
| `g_self`, `g_mutual` | `M` | m/H | the gap matrix of each order, `[g_self g_mutual; g_mutual g_self]` |

**Equations.** The docstring of `airgap_ports` lists them, in real numbers, with the torque. The
block has no states and no events; the angle `α` in radians enters only through `cos(mα)` and
`sin(mα)`, so every derivative exists.

**What each side provides.** Rotor and stator each supply the nodal potentials `u` (Wb/m) on their
circle and add the nodal fluxes `f` (A) to their equations: `K_fe u + f = load`, with no other
condition on the circle. The space between the circles belongs to the block and must not be meshed.
The rotor works in its own frame and never sees the angle; its magnets do not turn. Slot currents
follow the stator frame. The mechanical side receives `torque` times the axial length and returns
`α`. The potential needs a fixed value somewhere, as the block does not see a constant (it does
if antiperiodic). At a sector's end the repeated node is left out, or its sign goes into `W`.

**Sizes**, one antiperiodic pole:

| Machine | Ports | Orders | Amplitudes per side | Dense block | Rank |
|---|---|---|---|---|---|
| this fixture, coarse | 40 + 60 | 20 | 40 | 100 x 100 | 80 |
| this fixture, fine | 80 + 120 | 40 | 80 | 200 x 200 | 160 |
| 8 poles, 48 slots, 80 mm radius, 1 mm gap | 96 + 120 | 48 | 96 | 216 x 216 | 192 |

The highest order in the last row is scaled from the fixture and was not checked on such a machine.

**Settings that mattered.**

- Orders: half the node count of the coarser circle, with one layer of elements between the
  circles and the nearest corner. See "Choosing the number of orders".
- Unknowns: the dense block with Cholesky was fastest here. The fluxes `h` alone, with the inverse
  relation in the docstring, give a symmetric system. LU and unpivoted LDLᵀ both solved it to
  1e-12 on our four matrices. LDLᵀ is only certain to work if rotor and stator are each
  nonsingular without the gap, by a fixed potential or by antiperiodicity.
- If the host generates both `q` and `h` as unknowns, the equations are still exact: eliminating
  them returns the dense block to 1e-16. The matrix is badly scaled, however, with entries from 1
  to about 1e8, and a sparse LU gave errors of 1e-8 at 80 orders (coarse) and 9e-5 at 160 (fine).
  In a separate check at 160 orders, scaling `h` by the largest `g_self` gave 4e-8 and one step of
  iterative refinement 3.5e-9. Eliminating `q = B u` avoids the problem.
- Newton: the block is linear in `u`. For saturating iron we used the consistent tangent, step
  halving and the previous angle's solution as the start: about 2 iterations per angle.
- Linear parts can be condensed to their circle once, which leaves only the ports.

**Reference solutions to test against.**

1. Prescribed potentials. `u_r = a cos(m θr)` and `u_s = b cos(m θs - δ)` have the exact torque
   `π ν m² a b sin(δ - mα) / sinh(m ln(r2/r1))` on the whole machine. For the arrays above with
   `a = 0.01`, `b = 0.012`, `m = 2`, `δ = 0.3`, `α = 0.1` this is 4402.0425 N m/m. The block gives
   4398.775 (7e-4 lower, the error of linear elements), with `f_rotor[1] = -4450.1855` and
   `f_stator[1] = 2556.3001`. A host that uses the arrays correctly must reproduce the block's
   numbers to round-off, not the exact ones.
2. Two current sheets `K_r cos(pθ)` and `K_s cos(pθ - δ)` on the circles in empty space, torque
   `π/2 μ0 K_r K_s r2² (r1/r2)^(p+1) sin(δ - pα)`. This also tests the two sides
   (`lib/ModesOnManifoldsCore/test/test_annulus.jl`, error 1.0e-5 with 180 and 210 nodes).
3. The slotless machine (`motor/check_slotless.jl`), then the slotted one: with saturating iron and
   under load the reference has a mean torque of 98.342 and a ripple of 17.25 N m/m.

## Limits

- Two dimensions, concentric circles: no eccentricity, skew or end effects.
- The gap has no currents. A conducting sleeve or a sheet in the gap needs `AnnulusDomain`, which
  has sources and the eigenvalues for diffusion, but no ports for finite element nodes yet.
- The motor study is static. Eddy currents and motion in time were not run.
- With linear elements the two boundaries are polygons and the gap is an exact annulus. The
  mismatch is second order: about 5 µm on the coarse mesh, where the circles are 333 µm apart.
- `AnnulusDomain` has no `gradient` or `divergence`.
- Batches were tested on `JLArray`, a stand-in for GPU arrays. No GPU was used and no batch
  speed-up was measured.
- The comparison covers first-order bands only. Second-order bands and mortar methods were not
  compared, and the sliding band is our implementation, not FEMM.
- One antiperiodic pole was tested against the full circle for the block alone
  (`lib/ModesOnManifoldsCore/test/test_annulus.jl`). The slotted machine was always run as a full circle.
- The B-H curve is invented (Marrocco's formula). The shaft circle is a free boundary, so the
  shaft acts as ideal iron.
