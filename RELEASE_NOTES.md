# Circadian Workbench 0.8.3

This release provides the Windows installer and portable ZIP for users who do
not have Python installed.

Highlights:

- Fixed desktop startup when Windows provides no console streams.
- Includes the scientific plotting dependency required by the packaged desktop
  application.
- Excludes lab-specific presets and data paths from the external desktop build.

Validation:

- Full Python test suite passed before packaging.
- Frozen application self-test passed.
- Installer install, launch self-test, and uninstall smoke checks passed.

The Windows installer is unsigned. Verify `SHA256SUMS` before running it.
