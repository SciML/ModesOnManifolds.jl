# CAD surfaces and solids: method, prior art and measured limits

Goal: a closed triangle mesh exported from a CAD tool becomes a `ParametricSurface` (PDEs on the
surface) or a `MappedBall` (PDEs in the solid). References marked [read] were read in the part cited,
[abstract] only as an abstract or search summary, [not read] are cited from memory.

```julia
(; surface, report) = surface_from_mesh("part.stl")          # PDEs on the surface
(; solid, report) = solid_from_mesh("part.stl"; boundary = :neumann)
```

Code: `lib/ModesOnManifoldsCore/src/meshio.jl` (files, repair), `lib/ModesOnManifoldsCore/src/progressive.jl` and `lib/ModesOnManifoldsCore/src/parameterize.jl` (sphere points, fit),
`lib/ModesOnManifoldsCore/src/cad.jl` (entry point, report), `lib/ModesOnManifoldsCore/src/solidmap.jl` (interior). Tests: `lib/ModesOnManifoldsCore/test/test_cad.jl`.

## What it can do

**Accepted**: STL (ASCII, binary) or OBJ files with one closed shell without holes. Duplicate vertices,
flipped facets, zero-area facets and T-junctions along flat facets are repaired.

**Rejected, with the reason in the error**: through-holes (a drilled part is genus 1), several shells
(assemblies, internal voids), gaps, edges with more than two facets, other file formats. `solid_from_mesh` also
refuses a part whose interior map folds. Of 31 files found on one computer, 18 were rejected.

| Part | What to expect |
|---|---|
| Smooth, compact or straight and elongated | Error falls faster than any fixed power of the mesh width. A few thousand vertices give 1e-7 at the default `tol`, less with a smaller one |
| Smooth, bent or with limbs | The same but slower: 1e-6 to 1e-5 for moderate bends, 0.2% to 0.4% in the geometry for strong ones and long thin limbs |
| A few sharp edges | Algebraic. About three digits: eigenvalue errors of 0.005% to 0.2% for cube and cylinder, 0.04% to 2% for the simplest real files |
| Thin plates | About 1% in the geometry at a thickness of 1/40 of the diameter, and more iterations. A feature of width t needs a degree of order 1/t |
| Detailed real parts | A surface, but not a usable answer: eigenvalues off by 3% to 45%. The solid may be refused |

**`report.geometry_error` is too optimistic to be read as the error of a solution.** It is a root-mean-square
distance, relative to the part's size. Eigenvalues were off by up to 6 times that number on detailed real parts and
up to 8 times on a capped cylinder, so 0.5% can mean 4%. Above 0.5% the pipeline warns and advises finite elements.

Limits that no setting removes: a smooth map of the sphere has no edges, so sharp ones are rounded at a width of
about 1/L; and the mesh is all that is known of the shape. Its vertices lie on the CAD surface (to STL's single
precision), its facets are off by h²/8R.

## Method

| Item | Method | Known from |
|---|---|---|
| Import | Own reader: STL (ASCII, binary), OBJ. Weld exact duplicates, then by tolerance; drop zero-area facets; orient by flood fill and signed volume; genus from the Euler characteristic | Format folklore. MeshIO.jl (MIT) exists but brings GeometryBasics and FileIO for about 60 lines of parsing |
| Elongation | **Whitening**: map the shape affinely so that its second volume moments are those of a ball, parameterise that, keep the sphere points for the original vertices. An ellipsoid of any aspect ratio becomes a degree-1 embedding | Same purpose as ellipsoidal target domains: Choi, arXiv:2311.01788, who starts from a bounding-box ellipsoid [read: §4.4]; Lyu, Choi & Lui, arXiv:2410.12331 [abstract]. I have not seen the volume-moment version published; it is simple enough that it probably is |
| Sphere map | Of the whitened shape. Radial projection if it is star-shaped (closed form). Otherwise, or if that fits badly, a **progressive** map and the existing conformal one; each start is improved as below and the best fit is kept, or the least stretched of those within 20% of it. Progressive: collapse the mesh to a tetrahedron, put the vertices back one by one inside their ring, minimising stretch. It cannot fold, up to rounding | Progressive: Praun & Hoppe, ACM Trans. Graph. 22 (2003) [not read; own energy and Newton steps]. Conformal, `lib/ModesOnManifoldsCore/src/meshmap.jl`: Choi, Lam & Lui 2015; Kazhdan-style Möbius centring. The conformal map crushes limbs exponentially and folded on real CAD files |
| Bent or limbed shapes | **Reparameterise to shorten the spectrum**: slide the sphere points along the surface to reduce Σ (l-1)⁴ \|X_l\|², by damped Gauss-Newton over smooth tangent fields, refusing steps that flip a triangle; tried with and without a penalty on uneven area, keeping the better fit. Then **parameter correction**: move each sphere point to the foot of its vertex on the fit, which removes the jitter of the discrete conformal map | Energy: Veerapaneni, Rahimian, Biros & Zorin, J. Comput. Phys. 230 (2011) §6 [read]. Their projected gradient descent, tried first, lowered the energy but not the high-degree tail here. Parameter correction: Hoschek 1988 [not read] |
| Smooth embedding | **Least-squares harmonic fit to the vertices**, not to the facets, because vertices lie on the surface. If they do not suffice, long facets are bisected first; those points carry the chordal error. The degree is chosen by leave-one-out error | SPHARM shape description: Brechbühler, Gerig & Kübler 1995 [not read] |
| Solver | Existing `ParametricSurface` with a general metric | `lib/ModesOnManifoldsCore/src/conformal.jl` |
| Solid | Harmonic extension of the wall plus polynomials that vanish there, chosen to minimise a distortion energy that undoes folds. The harmonic extension alone folded on 5 of 12 generated solids. Retried with a higher degree and more sample points if a fold is found | Untangling: Garanzha et al., ACM Trans. Graph. 40 (2021), arXiv:2102.03069 [read: §2]. Radó's theorem is two-dimensional, as X. Li's note on star-shaped domains also says [read]; that note's own claim concerns maps *from* the solid *to* the ball, not our direction |

Considered and not used: area-preserving maps (spherical density-equalising maps, arXiv:2401.11795
[abstract]; authalic energy, arXiv:2412.19011 [abstract]). Equal area is
not what the solver needs. It needs an embedding with a short harmonic spectrum and a bounded
stretch ratio; the abstract of arXiv:2410.12331 itself notes that area-preserving sphere maps of
elongated surfaces have extreme angle distortion.

## How the map is judged

By the leave-one-out error of the fit, not by triangle statistics. That alone is not safe: every
vertex of a capped cylinder also lies on an ellipsoid, which fits them to 5e-8 and is wrong by 36% in
the lowest eigenvalue. So the fit is also compared with the facets at edge midpoints. The distance is
about one sagitta for smooth meshes (0.7 to 1.2 on 22 of them) and more than 70 for parts whose vertices do not
describe them; above 5 the facets are used too.

The only fold check for a solid is the sign of the Jacobian determinant on a grid finer than the
solver's. That is evidence, not a proof.

## Measured

Surface Poisson, relative L² error at L = 64 against a closed form from the level set, which does not
depend on the map. "Before" is `sphere_map` with facet resampling and band limit 32. Mesh levels 3, 4,
5 have 642, 2562, 10242 vertices.

| Shape | before (3 / 4 / 5) | now (3 / 4 / 5) | area contrast before, now (level 4) |
|---|---|---|---|
| spheroid 1:1:1.5 | 1.6e-4 / 3.8e-5 / 1.3e-5 | 8e-15 at each level | 3, 1.5 |
| spheroid 1:1:3 | 9.5e-2 / 9.6e-2 / 9.6e-2 | 1e-14 at each level | 126, 2.8 |
| spheroid 1:1:6 | folds / 7.5e-1 / 6.3e-1 | 4e-14 at each level | 8e5, 4.7 |
| spheroid 1:1:10 | folds at each level | 6e-12 at each level | none, 6.1 |
| bent bar 1:1:3 | 1.1e-1 at each level | 9.3e-6 / 4.2e-8 / 5.0e-8 | 386, 4.4 |
| bent bar 1:1:6 | folds / 6.8e-1 / 6.9e-1 | 8.1e-5 / 1.5e-6 / 4.2e-7 | 2e7, 9.6 |

Spheroids are the *easy* family: whitening makes them exact, and these meshes are affine images of an
icosphere. A latitude-longitude mesh of 482 vertices through a single-precision STL file gives 5e-9 to
3e-8. The bent bars are star-shaped, and images of the ball under a quadratic map.

**Geometry ceiling.** Two smooth shapes without a polynomial map of low degree: x⁴ + y⁴ + z⁴ = 1, and a waisted
Cassini surface. Their level sets give the true distance of the fit as well as the exact solution.

| Shape, vertices | estimated geometry error | true | surface Poisson, L = 48 | with `sphere_map` |
|---|---|---|---|---|
| rounded cube, 162 | 2.8e-4 | 1.9e-4 | 1.5e-4 | |
| 642 | 2.0e-5 | 1.1e-5 | 8.0e-6 | 2.8e-3 |
| 2562 | 5.9e-8 | 2.4e-8 | 1.8e-8 | 7.8e-4 |
| 10242 | 9.3e-8 | 6.3e-8 | 4.6e-8 | 2.6e-4 |
| waisted, 162 | 2.2e-2 | 3.5e-2 | 4.1e-2 | |
| 642 | 3.4e-5 | 1.8e-5 | 1.8e-5 | 1.1e-2 |
| 2562 | 1.7e-7 | 9.2e-8 | 8.9e-8 | 2.6e-3 |
| 10242 | 6.4e-8 | 3.8e-8 | 3.8e-8 | 1.1e-3 |

The solution error follows the geometry error. `sphere_map` gains a factor 2.4 to 4 per refinement, the fit
20 to 2000 until it reaches the default `tol` of 1e-7, where it stops on purpose. With too few vertices the
estimate can be low (waisted, 162).

**Order in the mesh width.** With `tol = 1e-12` and L = 64 nothing stops the fit early. Surface Poisson error, and
the order from one level to the next (h halves):

| Vertices | rounded cube | order | waisted | order |
|---|---|---|---|---|
| 162 | 1.5e-4 | | 4.1e-2 | |
| 642 | 8.0e-6 | 4.3 | 1.8e-5 | 11 |
| 2562 | 9.0e-10 | 13 | 8.9e-8 | 7.6 |
| 10242 | 8.8e-13 | 10 | 1.1e-10 | 9.6 |

There is no fixed order, as expected of a fit whose degree grows with the number of vertices. Sampling the flat
facets, as `sphere_map` does, is of order 2 at best.

**Not star-shaped.** Bars along a cubic S, from 2562 vertices, `maxdegree` 32. For length 4 and offset
1 (radius 1), checked to have no kernel point before and after whitening: true geometry error 3.1e-6, surface
Poisson 1.7e-5 (L = 48), solid Poisson 4.5e-5 (L = 24). With twice the offset it is estimated at 0.4%, for length 6
and offset 2 at 0.3%. The solids do not fold.

Solid Poisson with u = 0 on the true wall, L = 16 / 24 / 32: spheroid 1:1:3 3e-12 / 1e-12 / 2e-13, 1:1:10
1.0e-4 / 4.2e-10 / 1.6e-13; bent bar (level 4) at L = 24, 1:1:3 5.6e-7, 1:1:6 3.5e-6.

Sharp edges, largest relative error of the lowest 4 Dirichlet eigenvalues of the solid (closed form, L = 24)
and of the lowest 8 of the surface (cube: extrapolated P1 finite elements; cylinder: Bessel matching
condition; L = 48), as the degree allowed for the geometry grows:

| `maxdegree` | 6 | 8 | 12 | 16 | 24 | 32 | 48 |
|---|---|---|---|---|---|---|---|
| cube, solid | 2.4e-2 | 3.8e-3 | 4.5e-4 | 3.2e-4 | 4.5e-5 | 5.2e-5 | 9.2e-5 |
| cube, surface | 8.7e-2 | 1.2e-2 | 4.2e-3 | 4.4e-3 | 2.0e-3 | 2.0e-3 | 7.5e-4 |
| capped cylinder, solid | 1.5e-2 | 1.6e-3 | 1.4e-4 | 2.3e-4 | 8.8e-5 | 8.8e-5 | 8.2e-5 |
| capped cylinder, surface | 1.3e-1 | 1.1e-2 | 4.0e-3 | 5.0e-3 | 1.6e-3 | 1.6e-3 | 8.6e-4 |

Convergence is algebraic, irregular, and slow after degree 12: expect three digits from such parts, two to
three on the surface. A stepped shaft and an L-bracket map without folding, with geometry errors of 0.8% and
1.2% of the size at `maxdegree` 24 and volumes off by 0.4% and 0.2%.
`lib/ModesOnManifoldsCore/test/test_cad.jl` pins these: the shaft has moved between 0.8% and 1.4% as the choice of map changed.

A trap when testing: prescribing exact values on the *fitted* wall hides the geometry error. It gave the
cube 4e-9.

**Real files.** 31 STL files that came with other software (OpenCASCADE samples, a slicer's models, plotting
assets; not in this repository). 18 are rejected: 8 for holes, 7 for gaps or edges with more than two facets,
3 for several shells. The other 13 all give a surface; before the progressive map, 5 did. The table compares the
lowest 4 eigenvalues of the surface with P1 finite elements on the facets themselves (edges below 0.05 of the
part's size), which share nothing with the map. The reference is the faceted part, not the CAD surface behind
it; it changed by 0.02% to 0.3% on the last refinement.

| Part | geometry error, `maxdegree` 24 / 48 | largest eigenvalue error, 24 (L = 40) / 48 (L = 64) | solid stretch, 24 / 48 |
|---|---|---|---|
| cone | 0.1% / 0.1% | 0.1% / 0.05% | 84 / 80 |
| rounded plate | 0.6% / 0.6% | 0.2% / 0.04% | 30 / 34 |
| two-pointed cylinder | 0.3% / 0.1% | 0.3% / 0.1% | 17 / 64 |
| disc | 0.2% / 0.1% | 0.4% / 0.3% | 269 / 371 |
| teardrop | 0.7% / 0.3% | 2.2% / 1.2% | 6 / 6 |
| bracket-like part (`shape`) | 3.0% / 2.1% | 5% / 3% | 1087 / refused |
| toy figure's arms | 2.3% / 1.0% | 8% / 4% | 591, 148 / refused, 465 |
| toy figure's hands | 4.1% / 1.8% | 9% / 5% | 93, refused / 94, 386 |
| machined part (`sh2`) | 3.7% / 1.4% | 17% / 6% | refused / 995 |
| propeller | 7.9% / 4.3% | 40% / 21% | refused / refused |
| thin belt | 7.2% / 3.5% | 45% / 18% | refused / refused |

These are errors of the geometry: for the arm and the belt they are the same to two digits at L = 40, 64 and 88,
and those of the cube's solid at L = 24, 32 and 40.

As solids 9 of the 13 map without folding at either degree, but not the same 9, and moving or scaling a part can
change the outcome (`shape` had a stretch of 238 in another run). Above a few hundred the conjugate gradient solver is not
practical. No equation was solved in any of these solids.

**Cost** on a loaded desktop (2 to 4 threads, load 4 to 15). Surfaces: about a second for a spheroid of 2562
vertices, 8 to 27 s for the bent bars, 8 to 50 s for the real parts at `maxdegree` 24 and 25 to 200 s at the default 48,
up to 6 min for a capped cylinder. Solids add a second, or 1 to 3 min when the first interior map folds.
`optimise = false` skips most of the surface cost.

**Origin of the 31 files.** They were read in place from three installed packages. No file came from a personal
documents folder, and none is in this repository or was copied elsewhere with it. The licences are those the packages
declare as a whole; none of the packages states one for its models, so do not assume that they may be redistributed.

| Package and path | Licence of the package | Files |
|---|---|---|
| OpenCASCADE 7.9.3, `/usr/share/opencascade/data/stl/` | LGPL-2.1-or-later with the OCCT exception | `TR12J_OCC`, `TR12J_OCC64K`, `bearing`, `head`, `motor`, `propeller`, `sh1`, `sh2`, `shape`, `video_part` |
| Bambu Studio 02.09.02.65, `/opt/bambustudio-bin/resources/model/` | AGPL-3.0-only | `3DBenchy` (its owner released it as CC0 in 2025, according to press reports), `Bambu_Cube`, `Bambu_Cube_V2`, `Disc`, `TearDrop`, `cone`, `double_tear_romboid_cylinder`, `ksr_FDMTest`, `rounded_rectangle`, `torus` |
| Makie.jl 0.21.18, `~/.julia/packages/Makie/Y3ABD/assets/` | MIT | `brain`, and `lego_figure_` with `arm_left`, `arm_right`, `belt`, `eyes_mouth`, `hand_left`, `hand_right`, `head`, `leg_left`, `leg_right`, `torso` |

**Limbs and plates**, estimated geometry error only, `maxdegree` 32: six smooth limbs reaching four times the
core radius, 4e-9; three thin limbs reaching five times, 2e-3; disc plates of thickness 0.1 and 0.025 of
the diameter, 0.4% and 1.2%; a T-shaped bar, 1.0%. The solids do not fold.

**Reproducing this**: `bench/cad/accuracy.jl` for the generated shapes, `bench/cad/files.jl` for STL files (its header
has the paths used), `lib/ModesOnManifoldsCore/test/test_cad.jl` for the ceiling (`CAD_SWEEP=true` for all of it), S-bar and heat.
The comparison of band limits (L = 40, 64, 88 and 24, 32, 40) was a one-off and has no script.

Not tested: GPU arrays (the output works on `JLArray`; the mapping itself is CPU code).

## STEP, IGES and B-rep input

Out of scope. Export STL from the CAD tool with a fine angular tolerance, or OBJ, which keeps double
precision. OpenCASCADE, the usual kernel, is LGPL. Permissive alternatives found by search, none
tried: foxtrot (Rust, MIT/Apache, described as experimental) and step-io (parsing only, early alpha).

## Holes (genus 1)

`ParametricSurface` already accepts a torus grid. Missing: two independent closed loops on the mesh, a
harmonic one-form for each, the lattice from their periods, and a Fourier fit in place of the harmonic
one. Not started.
