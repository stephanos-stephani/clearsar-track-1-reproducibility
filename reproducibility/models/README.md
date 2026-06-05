# Constituent Models

This directory organizes the six contributor models used by the final
ClearSAR ensemble. Each subdirectory has a README describing:

- the saved prediction file consumed by the final ensemble;
- the checkpoint artifact provided as a release asset;
- source/config files included in this repository;
- files provided as release assets or mounted runtime data because they are
  large data, checkpoints, generated predictions, or logs.

The final submitted file is not produced by choosing one model. It is produced
by running weighted boxes fusion over all six contributor prediction JSONs,
then applying integer XYXY endpoint rounding. See
../METHODOLOGY.md for the exact ensemble definition.
