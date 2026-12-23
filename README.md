# Reduced-Order Homogenization (ROH) for Composite Curing and Bending

## Requirements and execution

- 64-bit Ubuntu Linux; Abaqus/Standard 2022 and Abaqus/CAE.
- Abaqus-compatible C++ compiler and user-subroutine environment, including `omi_for_c.h` and `SMAAspUserSubroutines.h` (Intel Fortran Classic 2021.10 was used for linking).
- CppAD 2024.x: configure its include and library paths in the Abaqus environment, linking `cppad_lib` if required.
- Shared-memory threading: set `CPPAD_MAX_NUM_THREADS` to at least the requested thread count. The decoy output buffer is not shared across MPI ranks.

Run the supplied INP and CPP from the same directory:

```bash
abaqus job=bending_with_cure_full user=Yuan_ROH_UEL_full.cpp cpus=32 mp_mode=threads interactive
```

## Reference and benchmark

Yuan, Z., Aitharaju, V., & Fish, J. (2020). *A coupled thermo-chemo-mechanical reduced-order multiscale model for predicting process-induced distortions, residual stresses, and strength.* International Journal for Numerical Methods in Engineering, 121, 1440–1455. [DOI: 10.1002/nme.6274](https://doi.org/10.1002/nme.6274).

The implementation targets the manufacturing-inclusive three-point bending test in Section 4.1.1 (Figures 7–15): a 1.8 mm thick, eight-ply `[0/45/-45/90]s` carbon-fibre/epoxy laminate with 50% fibre volume fraction, cured at 130 °C, cooled to room temperature and subsequently loaded. The reference study investigates manufacturing-induced residual stresses and initial damage and their effects on flexural stiffness and strength.

The model uses small-strain ROH, transversely isotropic fibres, isotropic resin, cure-dependent resin stiffness, thermal expansion, chemical shrinkage, rate-independent resin plasticity, strain-driven continuum damage, and damage-dependent resin conductivity (Eqs. 1–20). Cure kinetics follow Eqs. (2)–(4), integrated by RK4; resin flow and viscoelasticity are neglected. Fibre strength and axial/transverse moduli are 1.9, 190 and 14 GPa, respectively; resin strength, fully cured modulus and Poisson's ratio are 83 MPa, 3.9 GPa and 0.37.

## Implemented modules

- C++ Abaqus UEL, UMAT, UMATHT and UEXTERNALDB.
- RVE–FEM-based mechanical and thermal ROH with precomputed influence tensors.
- Coupled thermo-chemo-mechanical FE formulation and integration-point RK4 cure update.
- J2 elastoplasticity, scalar continuum damage and fracture-energy-based softening.
- Local Newton–Raphson solver with backtracking line search, CppAD automatic differentiation and per-thread tapes.
- Multiscale consistent tangents by implicit differentiation and coupled element Jacobian assembly.
- C3D20T decoy elements for ODB visualization.

## ODB output

Select **SDV** on the DECOY elements, not conventional stress output `S`. Each UEL has 20 nodes, DOFs 1/2/3/11, 27 Gauss points and 54 internal state variables per point (1458 SVARS). Decoys share the UEL nodes; their element numbers are UEL numbers +640. The 43 displayed SDVs are:

| SDV | Quantity | Unit / basis |
|---|---|---|
| 1–6 | Macroscopic stress | MPa, global |
| 7–9 | Macroscopic heat flux | N/(mm·s), global x/y/z |
| 10 | Degree of cure | — |
| 11 | Fibre damage | — |
| 12 | Matrix damage | — |
| 13 | Accumulated equivalent plastic strain | — |
| 14–19 | Fibre-phase stress | MPa, local |
| 20–25 | Matrix-phase stress | MPa, local |
| 26–31 | Matrix plastic strain | —, local |
| 32 | Temperature | °C |
| 33 | Volumetric cure heat-generation rate | N/(mm²·s) |
| 34–39 | Matrix-phase total strain | —, local |
| 40 | Maximum fibre damage-driving strain | — |
| 41 | Maximum matrix elastic volumetric strain | — |
| 42–43 | Source step and increment numbers | — |

Tensor components follow 11, 22, 33, 12, 13, 23; strain shear components are engineering strains. Local axis 1 is the fibre direction. Inspect integration-point values for damage bounds; nodal extrapolation may exceed them. The decoy buffer contains the latest successful trial output. Output is saved at every increment; `LOADING_LINE` U3 and RF3 provide the flexural response (Eq. 21).

## UEL properties

Base units: N, mm, MPa, s, °C. Thermal mass properties are entered in SI units and converted internally.

| Order | Parameter | Unit | INP value |
|---:|---|---|---:|
| 1 | Ply orientation angle | ° | 0 / 45 / −45 / 90 |
| 2 | Reference temperature | °C | 20 |
| 3 | Initial degree of cure | — | 0 |
| 4 | Fibre density | kg/m³ | 1750 |
| 5 | Resin density | kg/m³ | 1200 |
| 6 | Fibre specific heat | J/(kg·K) | 800 |
| 7 | Resin specific heat | J/(kg·K) | 1250 |
| 8 | Total resin reaction heat | J/kg | 350000 |
| 9 | Reference effective yield stress | MPa | 70 |
| 10 | Isotropic hardening modulus | MPa | 500 |
| 11 | Fibre compression damage factor | — | 0.5 |
| 12 | Fibre fracture energy | N/mm | 12.57 |
| 13 | Matrix fracture energy | N/mm | 0.27 |
| 14 | Maximum RK4 substep | s | 5 |
| 15 | Air thermal conductivity | W/(m·K) | 0.026 |
| 16 | Fibre damage viscosity | s | 0.025 |
| 17 | Matrix damage viscosity | s | 0.005 |

## Reproduction assumptions and limitations

This is an independent, approximate reproduction, not the original authors' implementation. Unreported or non-identical settings are:

- **RVE and discretization:** independently computed periodic square cross-section with a continuous circular fibre (84×84 bilinear FE mesh); 640 quadratic solid UELs (20×4×8) and 640 overlapping visualization elements. The elastic and thermal ROH reference tensors are embedded in the CPP.
- **Geometry and fixtures:** assumed length × width × thickness of 36 × 12.7 × 1.8 mm, with a 28.8 mm span (16:1 span/thickness). During manufacture, three pins remove rigid-body motion. Bending uses idealized support lines at x = 3.6 and 32.4 mm (vertical displacement fixed; longitudinal displacement fixed on the left, lateral displacement pinned at one node). No explicit mould, rollers or contact.
- **Thermal cycle and loading:** prescribed temperatures on external surface nodes. CURE: 20–130 °C in 300 s, then hold for 5700 s. COOL: 130–20 °C in 600 s. SUPPORT: introduce bending supports over 1 s at 20 °C. BEND: prescribe −2 mm vertical displacement at the top midspan loading line over 1 s, with the surface at 20 °C.
- **Thermal and constitutive parameters:** assumed reference conductivities of diag(7, 1.4, 1.4) for fibre and 0.24 for resin, in W/(m·K); density, heat capacity, reaction enthalpy, air conductivity, yield/hardening, compression factor and fracture energies as listed above are independent parameter choices rather than a calibrated reproduction of the original data. Constant thermal expansion coefficients follow the paper; volumetric cure shrinkage is −0.0138 (Eq. 5; Table 2 lists −0.0139).
- **Damage and plasticity:** standard effective-stress J2 radial return; fibre axial and matrix elastic volumetric damage drivers with thresholds estimated from the reported strengths. Linear stress softening is regularized using the cube root of element volume, assumed fracture energies, a minimum terminal strain of 1.05 times onset strain, damage cap 0.9999 and optional viscous regularization (zero viscosity recovers rate-independent damage).
- **Numerical scheme:** twelve mechanical generalized eigenstrain unknowns rather than the seven stated in the paper; fully coupled Abaqus Newton solution rather than the original staggered algorithm. Temperature is interpolated linearly within each increment for RK4 substepping.
- **Scope of validation:** the supplied run completed on 32 threads. Flexural modulus and strength are 58.71 GPa and 719.82 MPa, compared with 60.4 GPa and 895 MPa in Table 3. No manufacturing-induced damage developed in this run; a stress-free mechanical-only control is not supplied. Large localized post-failure strains limit quantitative interpretation of the small-strain model.
