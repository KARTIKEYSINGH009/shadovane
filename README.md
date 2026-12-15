# Shadovane

Inverse generative car designer.

Most car design tools go forward: give geometry, predict drag.
Shadovane goes backward: give a target drag coefficient, generate
car geometries that hit it.

## How it works

- A conditional variational autoencoder (VAE) learns the space of
  car geometry parameters from DrivAerNet++ designs.
- The frozen AeroSurrogate model (pooled Ridge-splines + SVR +
  LightGBM ensemble, test R² 0.9168, MAE 0.0052) acts as the loss:
  generated designs are scored by predicted Cd, and the generator
  is pushed toward the target.
- Output is a set of candidate geometries near the target Cd,
  ready for CFD verification.

## Status

Phase 1 built. Public repo created 15 Dec 2026.
Code upload in progress.

## Related

- AeroSurrogate: physics-informed ML surrogate for car drag
  https://aerosurrogate.vercel.app
