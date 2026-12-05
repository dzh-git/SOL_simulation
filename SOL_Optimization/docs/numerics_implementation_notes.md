# Periodic propagation and power numerics

These modules contain independently tested numerical operations. No COMSOL
solve, local-response-library validity, real-device focus, or 160 um full-wave
validation is implied by their tests.

## Coordinates and propagation API

`PeriodicPropagator(E, H, period_m, wavelength_m, substrate_index)` accepts
physical Cartesian complex fields with shape `(3, Ny, Nx)`. The frame is
right-handed, air lies at positive laboratory z, and positive depth is `d=-z`.
The grid centers are `(i+.5)*L/N-L/2`; unequal Nx and Ny are supported while the
physical period L is the same in x and y. All units are SI.

Time dependence is `exp(+i omega t)`. Passive index is `n-i*kappa`; permeability
is vacuum permeability. Physical Fourier wavevectors are
`q=-2*pi*fftfreq(N, L/N)`, opposite NumPy's positive synthesis exponents.
The raw FFT coefficients reference the first cell center, which is explicitly
accounted for in arbitrary-grid evaluation. This matters for both odd and even
sample counts.

For `beta=sqrt(k^2-qx^2-qy^2)`, choose nonnegative real and nonpositive imaginary
parts. The outgoing downward branch has wavevector `(qx,qy,-beta)` and factor
`exp(-i*beta*extra_depth)`. Total tangential E and H separate the two directions;
longitudinal E and H are reconstructed from transversality and
`H=kvec cross E/(omega*mu)`. Longitudinal mismatches in the original exports are
reported, rather than silently considered valid Maxwell fields.

`fields(depth_m)` returns `(E,H)` on the source grid. `depth_m` is the additional
distance below the extraction plane: the caller must pass
`target_depth-extraction_depth`, not the depth from the relief surface twice.
Negative or nonfinite distances are rejected. This version returns only the
outgoing downward solution; it does not propagate incoming/upward waves.

`fields(depth_m, x_m, y_m)` accepts increasing uniform axes, including one-point
axes, and evaluates the Fourier series through separable 2D unit-circle CZTs.
It creates no source-pixel by target-pixel matrix. Native-grid evaluation uses
IFFT. No spatial zero padding, taper, aperture mask, or field normalization is
applied; these would change the physical periodic illumination problem.

Diagnostics report upward propagating tangential-E squared-norm fraction,
discarded grazing tangential-E squared-norm fraction, grazing-point count, and
original longitudinal E/H relative residuals. These E2 fractions are not power
fractions. Orders with `abs(beta/k)<1e-8` are explicitly removed. For lossy
media the propagation diagnostic classification uses the real-n light cone,
while actual propagation uses the full complex beta.

## Power API and integration meaning

`downward_poynting(E,H)` is
`-.5*Re(Ex*conj(Hy)-Ey*conj(Hx))`, in W/m2. It preserves local backflow.
`periodic_plane_power(E,H,L)` integrates a full square unit cell using full
pixel areas `L^2/(Nx*Ny)`.

`disk_weights(x_m,y_m,radius_m)` returns read-only cached pixel overlap areas,
in m2, for a circle centered at zero. Axes specify uniform pixel centers. Fully
inside/outside pixels are classified geometrically; boundary pixels use adaptive
one-dimensional quadrature of the clipped circle height. The cache holds at
most 32 axis/radius combinations. Weights represent exact geometric overlap
to quadrature accuracy, but the physical flux is still treated as piecewise
constant per pixel: target-grid convergence is required for nonuniform fields.

`disk_powers(E,H,x,y,radii,incident_power_W)` requires the complete disks to fit
inside the target pixel extent and returns a JSON-serializable dictionary:
`radii_m`, `powers_W`, and `eta` are lists in requested-radius order;
`incident_power_W` is the positive fixed denominator supplied by the caller.
For eta500 and eta1000, request radii 250 nm and 500 nm. Negative net local
power is never clipped, and no candidate-dependent transmitted power is used
as the denominator. These functions alone do not provide reflection, periodic
side-face flux, or a closed-box audit.

## Starting pattern

`fresnel_pattern(L, dr, lambda0, n, f, phase_offset=0, threshold=0)` returns
`ceil((L/sqrt(2))/dr)` bits, using each radial interval's actual midpoint,
including the truncated last cell. A bit is one when
`cos(+real(k)*(sqrt(r^2+f^2)-f)+phase_offset)>=threshold`. The path difference
uses a cancellation-resistant form. A nonzero phase offset is used in the
sign test because cosine at zero offset is even. A binary cosine seed is a
heuristic, not the actual GaN relief transmission phase or a focus prediction.

## Observed test execution

Commands below were run from `SOL_Optimization`, using the installed Python
environment. Test logs are retained beside this document.

1. `python -X utf8 -m pytest -q tests/test_periodic.py tests/test_power.py tests/test_fresnel.py --tb=short -p no:cacheprovider`
   first failed 25 tests because implementation symbols were absent
   (`numerics_tdd_red.log`), then passed 25 in 1.25 s
   (`numerics_tdd_green_01.log`).
2. `python -X utf8 -m pytest -q --tb=short -p no:cacheprovider`
   at the first integration snapshot gave 31 passed and 2 failed because
   parallel backend work had not yet created `solopt.comsol_backend`
   (`numerics_full_suite_01.log`). This was not reported as a green suite.
3. `python -X utf8 -m pytest -q tests/test_periodic.py::test_inconsistent_exported_longitudinal_e_and_h_are_reported --tb=short -p no:cacheprovider`
   failed as expected for the missing H-longitudinal diagnostic
   (`numerics_tdd_red_02.log`).
4. The three-file command from item 1 then passed all 26 tests in 1.55 s
   (`numerics_tdd_green_02.log`).
5. Repeating the full command from item 2 after the additional diagnostic gave
   32 passed and the same 2 in-progress backend failures in 1.56 s
   (`numerics_full_suite_02.log`). Integration must be rerun after that backend
   is available; this numerical-module delivery does not claim the whole
   concurrently developed project passed.

Coverage includes oblique integer TE/TM orders, odd/even rectangular source
grids, complex coherent upward/downward separation, passive loss, outgoing
evanescent decay, direct analytic sum/CZT/native FFT consistency, fixed-depth
positive spectral phase compensation, grazing deletion, inconsistent exported
longitudinal fields, exact disk areas, uniform-interface Fresnel transmission,
fixed incident-power efficiency, and preservation of negative energy flow.
