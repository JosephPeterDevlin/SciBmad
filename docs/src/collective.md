---
jupytext:
  text_representation:
    extension: .md
    format_name: myst
    format_version: 0.13
kernelspec:
  display_name: Julia
  language: julia
  name: julia
---

(collective)=
# Collective Effects

```{code-cell} julia
:tags: [remove-cell]
using SciBmad
ENV["COLUMNS"] = 100
ENV["LINES"] = 30
```

```{code-cell} python
:tags: [remove-cell]
import numpy as np
import scibmad as sb
sb.options.display_width = 100
sb.options.display_height = 30
```
All collective effects in SciBmad act at each element slice when specified. Gaussian intra-beam scattering is currently implemented and GPU-parallelized. Work is currently ongoing to implement space charge (Gaussian and particle-in-cell), coherent synchrotron radiation (particle-in-cell), and wakefields (short and long range) into SciBmad.

## Intra-Beam Scattering

The particles in a bunch scatter off of each other, which moves momentum from one plane to
another. In most rings this slowly increases the energy spread and the emittances (the areas the
bunch fills in phase space) of the bunch, and it is especially important for dense bunches at low energy.

SciBmad computes intra-beam scattering (IBS) from the bunch itself: at the start of each
element (or slice), it computes the mean and the spread (the covariance matrix) of the particle
coordinates, and applies the IBS of a Gaussian bunch with that spread over the length of the element (or
slice). This is made of a damping part and random kicks; the model is described in
J. P. Devlin et al., ["Simulation of intrabeam scattering with nonlinear damping and diffusion
in SciBmad"](https://doi.org/10.18429/JACoW-IPAC2026-THP5301), Proc. IPAC'26, THP5301. IBS is
turned on per element with the `ibs_model` parameter (see [IBSParams](#ibs.params)):

- `IBSModel.None`: no IBS (the default)
- `IBSModel.Gaussian`: both the damping and the random kicks
- `IBSModel.GaussianDampingOnly`: only the damping
- `IBSModel.GaussianFluctuationsOnly`: only the random kicks

How strong IBS is depends on how many particles are in the bunch. Usually far fewer particles
are tracked than in the real bunch, so each tracked particle (a "macroparticle") stands for
many real ones, which is set with the `weight` of the macroparticles. For example, tracking
1000 macroparticles for a bunch of $10^{10}$ electrons:

```{code-cell} julia
using Statistics # For std

@elements begin
  qf = Quadrupole(Kn1=0.36, L=0.5)
  d = Drift(L=1.2)
  b = SBend(L=1.2, angle=pi/132)
  qd = Quadrupole(Kn1=-0.36, L=0.5)
end

fodo = Beamline([qf, b, d, qd, b, d],
        species_ref=Species("electron"), pc_ref=100e6)

# Turn on IBS in every element:
for ele in fodo
  ele.ibs_model = IBSModel.Gaussian
end

n_particles = 1000
v0 = randn(n_particles, 6) .* [1e-4 1e-5 1e-5 1e-6 1e-3 1e-4]
res = track(fodo, v0=v0, weight=1e10/n_particles, n_turns=100)

println("Energy spread before: ", std(res.pz[turn=0]))
println("Energy spread after:  ", std(res.pz[turn=100]))
```

```{code-cell} python
with sb.elements():
    qf = sb.Quadrupole(Kn1=0.36, L=0.5)
    d = sb.Drift(L=1.2)
    b = sb.SBend(L=1.2, angle=np.pi/132)
    qd = sb.Quadrupole(Kn1=-0.36, L=0.5)

fodo = sb.Beamline([qf, b, d, qd, b, d],
                   species_ref=sb.Species("electron"), pc_ref=100e6)

# Turn on IBS in every element:
for ele in fodo:
    ele.ibs_model = sb.IBSModel.Gaussian

n_particles = 1000
v0 = np.random.randn(n_particles, 6) * [1e-4, 1e-5, 1e-5, 1e-6, 1e-3, 1e-4]
res = sb.track(fodo, v0=v0, weight=1e10/n_particles, n_turns=100)

print("Energy spread before:", np.std(res.pz(turn=0), ddof=1))
print("Energy spread after: ", np.std(res.pz(turn=100), ddof=1))
```

With $10^6$ electrons instead (`weight=1e6/n_particles`), the energy spread would hardly
change. The weights can also differ per macroparticle, given as a vector; the number of real
particles in the bunch is then the sum of the weights. Particles that are lost do not count.

IBS is computed once per slice of an element (see [Integration Steps and Slices](#track.steps)), 
from the bunch at the start of the slice. By default an element is one slice. If the bunch changes a lot within an element, for example in a long element where the beam size changes, increase `n_slices`.

(beambeam)=
## Beam-Beam Interaction

At the interaction point of a collider, each beam is kicked by the field of the other. SciBmad
can track the weak-strong interaction: the opposing ("strong") bunch is an ultrarelativistic
Gaussian bunch, which is not changed by the tracked particles. It is defined by the
[BeamBeamParams](#beambeam.params) of a `BeamBeam` element, a thin element (`L = 0`) at the
interaction point. For example, for protons colliding with an electron bunch:

```{code-cell} julia
sigma_x, beta_x = 95e-6, 0.55
sigma_y, beta_y = 8.5e-6, 0.056
cov = [sigma_x^2  0                    0          0;
       0          (sigma_x/beta_x)^2   0          0;
       0          0                    sigma_y^2  0;
       0          0                    0          (sigma_y/beta_y)^2]
ip = BeamBeam(species_strong=Species("electron"), n_particles_strong=1.7e11,
              sigma_z_strong=0.7e-2, covariance_strong=cov)
ir = Beamline([Drift(L=1.0), ip, Drift(L=1.0)], species_ref=Species("proton"), E_ref=275e9)
track(ir, v0=[50e-6 0 5e-6 0 0 0]).v[turn=1, particle=1]
```

```{code-cell} python
sigma_x, beta_x = 95e-6, 0.55
sigma_y, beta_y = 8.5e-6, 0.056
cov = np.diag([sigma_x**2, (sigma_x/beta_x)**2, sigma_y**2, (sigma_y/beta_y)**2])
ip = sb.BeamBeam(species_strong=sb.Species("electron"), n_particles_strong=1.7e11,
                 sigma_z_strong=0.7e-2, covariance_strong=cov)
ir = sb.Beamline([sb.Drift(L=1.0), ip, sb.Drift(L=1.0)], species_ref=sb.Species("proton"), E_ref=275e9)
sb.track(ir, v0=[[50e-6, 0, 5e-6, 0, 0, 0]]).v(turn=1, particle=1)
```

The transverse distribution of the strong beam is given by `covariance_strong`, the 4x4 covariance
matrix of its `(x, dx/ds, y, dy/ds)` at the interaction point. Here the strong beam has a waist
there, so the matrix is diagonal.

These are the strong beam's own coordinates. Its `s` is along its own motion and its `y` is that of
the element, so its `x` is opposite to that of the tracked beam. This only matters if the strong
beam has transverse coupling.

The [tracking method](#track.beambeam) `BeamBeamKick` includes the length of both bunches, the
change of the strong beam's size along it (the hourglass effect), the energy change, and the
rotation of the spin. Increase its `order` or `n_steps` until the results don't change.

- Away from a waist, each plane has the 2x2 block `ε*[β -α; -α (1 + α^2)/β]`, with the emittance
  `ε` and the Twiss parameters `β` and `α` of the strong beam.
- With transverse coupling, the other two 2x2 blocks are not zero. The strong beam can then be
  tilted, by an angle that changes along it.
- A crossing angle, an offset, or a tilt of the strong beam is that of the element, e.g. `y_rot`,
  `x_offset`, or `tilt` (see [AlignmentParams](#alignment.params)). `y_rot` is the full angle
  between the beams. If it is positive, the strong beam moves towards negative `x`.
- If the interaction point is inside of a detector solenoid, set the `Ksol` (or `Bsol`) of the
  `BeamBeam` element too. The motion and the spin rotation in the solenoid are then included
  exactly. Also set the energy `E_strong` of the strong beam to include how the solenoid focuses and
  rotates it (by default it is infinite, and there is no such effect). The solenoids on both sides must not have fringe
  fields at the interaction point: set `fringe_at=Fringe.EntranceEnd` for the one before, and
  `Fringe.ExitEnd` for the one after it.
- The solenoid field in the `BeamBeam` element is always along the axis of the strong beam. With a
  crossing angle this is an approximation if the real solenoid is along the tracked beam, because
  the field then also has a component across the strong beam. In examples with a 2 T solenoid and
  the full crossing angle, it changed the kick by 3e-5 (275 GeV protons, 25 mrad), 3e-3 (10 GeV
  electrons, 25 mrad), and 7e-4 (45.6 GeV electrons, 30 mrad) of its size. See
  [below](#beambeam.crossing) how to follow the axis of the real solenoid.
- With `rad_damping = true`, the average energy loss by radiation in the field of the strong
  beam (beamstrahlung) is included, and that in the solenoid along the path changed by the strong
  beam (set `rad_damping` of the solenoids on both sides too).
- With `rad_fluctuations = true`, the fluctuations of the energy loss in the field of the strong
  beam are included, as Gaussian random kicks with the right variance. In a collision a particle
  often emits only about one photon, so the rare large energy losses (the tails, which can limit
  the beam lifetime) are not described.

(beambeam.crossing)=
### Crossing Angle in a Solenoid

If the detector solenoid is not along the tracked beam, rotate the coordinates onto its axis with a
`Patch` before it, and back after it. For example, with the solenoid along the strong beam and a
crossing angle of 25 mrad:

```{code-cell} julia
theta = 25e-3 # full crossing angle
L = 2.0       # from each patch to the interaction point
Ksol = 2e-3
ip = BeamBeam(species_strong=Species("electron"), n_particles_strong=1.7e11,
              sigma_z_strong=0.7e-2, covariance_strong=cov, Ksol=Ksol)
ir = Beamline([Patch(dx=-L*sin(theta), dz=L*(1 - cos(theta)), dy_rot=theta),
               Solenoid(L=L, Ksol=Ksol, fringe_at=Fringe.EntranceEnd),
               ip,
               Solenoid(L=L, Ksol=Ksol, fringe_at=Fringe.ExitEnd),
               Patch(dx=-L*sin(theta), dz=-L*(1 - cos(theta)), dy_rot=-theta)],
              species_ref=Species("proton"), E_ref=275e9)
track(ir, v0=[50e-6 0 5e-6 0 0 0]).v[turn=1, particle=1]
```

```{code-cell} python
theta = 25e-3 # full crossing angle
L = 2.0       # from each patch to the interaction point
Ksol = 2e-3
ip = sb.BeamBeam(species_strong=sb.Species("electron"), n_particles_strong=1.7e11,
                 sigma_z_strong=0.7e-2, covariance_strong=cov, Ksol=Ksol)
ir = sb.Beamline([sb.Patch(dx=-L*np.sin(theta), dz=L*(1 - np.cos(theta)), dy_rot=theta),
                  sb.Solenoid(L=L, Ksol=Ksol, fringe_at=sb.Fringe.EntranceEnd),
                  ip,
                  sb.Solenoid(L=L, Ksol=Ksol, fringe_at=sb.Fringe.ExitEnd),
                  sb.Patch(dx=-L*np.sin(theta), dz=-L*(1 - np.cos(theta)), dy_rot=-theta)],
                 species_ref=sb.Species("proton"), E_ref=275e9)
sb.track(ir, v0=[[50e-6, 0, 5e-6, 0, 0, 0]]).v(turn=1, particle=1)
```

A patch rotates about its own position, so it also needs the offsets `dx` and `dz` for the rotated
axis to go through the interaction point. The angle of the patches is that of the solenoid, and
`y_rot` of the `BeamBeam` element is the rest of the crossing angle:

| Axis of the solenoid | Angle in the patches | `y_rot` of `BeamBeam` |
|---|---|---|
| Along the strong beam | `theta` | 0 |
| Halfway between the beams | `theta/2` | `theta/2` |
| Along the tracked beam | no patches | `theta` |

In the last two cases, the field in the `BeamBeam` element is still along the strong beam, which is
the approximation described above.
