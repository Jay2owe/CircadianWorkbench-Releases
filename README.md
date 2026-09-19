# Circadian Workbench

Circadian Workbench is a Windows desktop application for reproducible circadian
activity analysis. The download is self-contained: users do not need Python.

## Install

1. Open the [latest release](https://github.com/Jay2owe/CircadianWorkbench-Releases/releases/latest).
2. Download `CircadianWorkbench-<version>-Setup.exe`.
3. Run the installer and launch **Circadian Workbench** from the Start menu.

The application stores its working data in the user's local application-data
folder. The source recordings are never modified; choose an output location in
the application when exporting results.

## Portable option

Download `CircadianWorkbench-<version>-Windows.zip`, extract it to a writable
folder, and run `CircadianWorkbench.exe`. The portable folder can be moved or
removed without an uninstall step.

Windows 10 or 11 is required. The Microsoft Edge WebView2 runtime must be
available; it is normally already installed. If Windows SmartScreen warns about
the installer, select **More info** and verify the filename and checksum before
continuing. The current installer is unsigned.

## Verify a download

Download `SHA256SUMS` from the same release and compare the checksum before
running the installer.

## Support

Include the application version, Windows version, and the exact error message
when reporting a problem. Do not send source recordings unless they are needed
for a reproducible analysis issue.
