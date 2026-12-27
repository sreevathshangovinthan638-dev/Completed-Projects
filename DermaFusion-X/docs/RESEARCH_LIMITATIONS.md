# Limitations

- The PAD test set includes five MEL photographs. The selected head detected three. It detected nine of forty SCC photographs. An aggregate score hides these errors.
- Source ID matching cannot prove pixel provenance. Patient grouping is possible only where IDs exist. Perceptual hash equality can over-exclude unrelated images and miss altered copies.
- Clinical and dermoscopic photographs differ. Binary local folders have unverified provenance. The common-label test includes only one benign diagnosis and three malignant diagnoses.
- Test results across seeds share the same patients. Seed variation is separate from patient sampling error. No prospective evaluation, independent hospital trial or clinical calibration study was performed.
- Missing fields in real care may follow a different pattern from simulated removal. The training-only median and missing mask are approximations.
- Quality scoring uses thresholds without expert ground truth. Heatmaps can be unstable. A warning does not reliably identify an unknown disease.
- Frozen-feature experiments constrain adaptation. Fine-tuning checks cannot establish accuracy gains. All reported results depend on the local manifests and checkpoint versions.
