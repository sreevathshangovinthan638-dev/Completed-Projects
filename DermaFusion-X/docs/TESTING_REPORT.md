# Verification

Twelve unittest cases passed in 43.47 seconds, zero failed and zero skipped. Earlier development runs caught a shadowed test method, an import error and an incorrect temporary-directory location in the interruption test. These were fixed and the suite was rerun. The first nine cases cover the manifest, deliberate leakage, metadata and mapping, image shape, missing branch and stochastic output, calibration, prediction and PDF text, CLI help and evaluation, and execution of the 44-section master notebook.

The notebook ran with training, downloads and interactive example generation disabled. A separate local prediction produced the rendered PDF inspected with Poppler. Three more checks reproduced the exact manifest bytes, interrupted and resumed a two-epoch clinical training run, and invoked the actual notebook button callback to generate a PDF. The updated master notebook passed an additional execution check. Widget rendering in a graphical notebook client was not separately inspected. CNN attribution and ViT input gradients were executed. The two last-block tuning checks each used four examples per split. An augmented smoke test trained and evaluated. All 29 comparison and five extended checkpoints reloaded. Ruff checks for undefined names, import order and syntax passed on the new modules.

The Windows Jupyter kernel emitted event-loop and local transport warnings. Use a trusted local session. Network access can affect first-run weight downloads. Actual hardware power loss, GPU execution and a fresh-machine reproduction remain unverified.

## Reliability extension

See the [patient-wise study](RELIABILITY.md) for six-fold evaluation, split conformal sets, paired statistics and explanation sanity checks. The additional conformal fit is separate from dashboard inference. Grad-CAM++ showed weak sensitivity to classifier randomization.

The expanded local suite passed 20 tests, including the 12 original checks. Public CI runs eight tests using mathematical fixtures and notebook structure, plus syntax and release-file checks. It does not need restricted datasets. Running the study twice produced identical scores and different resource usage.
