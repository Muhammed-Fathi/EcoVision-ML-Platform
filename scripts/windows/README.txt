EcoVision - Portable Windows Setup Kit
======================================
Official public repository:
https://github.com/Muhammed-Fathi/EcoVision-ML-Platform

FIRST TIME
1. Install Git for Windows, Python 3.11.x (3.11.9 recommended), and
   Node.js 20 or newer with npm 10 or newer. Add them to PATH.
   VS Code is optional. Reopen Command Prompt after installation.
2. For a first-time clone, download 01_Get_EcoVision.bat alone from
   this repository (GitHub file page > Download raw file) to a writable
   parent folder without ! in its path, e.g. D:\Projects. Double-click it.
   It clones official main into EcoVision-ML-Platform beside the file.
   Alternatively run:
     git clone https://github.com/Muhammed-Fathi/EcoVision-ML-Platform.git
3. After cloning, navigate to EcoVision-ML-Platform\scripts\windows.
   Run the remaining scripts from that folder. For an existing clean
   main checkout, 01 updates only by fast-forward after confirmation.
4. Double-click 02_Setup_EcoVision.bat. This uses the repository's
   official setup, creates/reuses .venv, installs pinned Python and
   Node packages, builds React, runs pip check and validates the three
   legacy artifacts. Internet is required for installation.
5. Choose ONE of these launch workflows:
   A. Normal demo: 03_Run_Full.bat, then open
      http://127.0.0.1:8000/ once Uvicorn has started.
   B. Development: run 04_Run_Backend.bat, keep that window open,
      then run 05_Run_Frontend.bat in another window.
      Open http://127.0.0.1:5173/ for the Vite dev UI.
      Swagger API docs: http://127.0.0.1:8000/docs
   Do not run 03 and 04 at the same time (both use port 8000).
   Stop each server using Ctrl+C.
6. Optional: 06_Open_Dev_Shell.bat opens a CMD with .venv active.
   You can type code . for VS Code (if installed in PATH),
   python -m pip check, or python -m jupyterlab.

EXISTING CLONE
Default: project folder next to the scripts, named EcoVision-ML-Platform.
The in-repository scripts\windows folder and project-root copies
are detected automatically.
If your clone is elsewhere, open CMD in this kit directory:
  set "ECOVISION_PROJECT_DIR=D:\Your Projects\EcoVision-ML-Platform"
  02_Setup_EcoVision.bat
Set the same variable again in each separate CMD window when needed,
or keep the kit next to the named checkout. No hard-coded personal path.
Updating: rerun 01, then 02 before launching. Non-ignored local changes,
a different remote, a non-main branch or diverged history cause refusal.
No script resets, deletes, stashes, pushes or overwrites tracked edits.

DATA AND A6 NEURAL KNOWLEDGE
The three original prediction modes use approved model files already in
the public repo. Raw datasets are not needed for ordinary inference.
Local dataset browsing and notebook reproduction may need the original,
verified datasets. This kit does not download them or train models.
The A6 Neural Knowledge UI/code and reports are included in public main,
but the trained neural checkpoint and case index are not distributed
through that repository. Neural mode is OFF by default.
For an authorized local setup only, read the repository's
docs/A6_CP07_LOCAL_IMPORT_RUNBOOK.md. Obtain the appropriately approved
external artifacts separately; do not copy the original owner's private
reviewed policy. Install optional dependencies explicitly from CMD:
  02_Setup_EcoVision.bat --neural
Then configure the artifact paths and any authorized policy per the
runbook in that same CMD and run:
  03_Run_Full.bat --neural
An unreviewed/disabled policy still withholds diagnostics. The scripts
never change policy status. Separate backend/frontend launch defaults to
neural OFF; to develop the neural UI use an explicitly configured
03_Run_Full.bat --neural as the backend (instead of 04) and then 05.
No GPU is required for the normal app. No retraining happens on launch.

VERIFICATION SCOPE
Launchers are based on the approved public A6 release 09dd2299f63db3b56be06f8ef3126582e698f7d3.
The kit delegates setup and full launch to the version in the checkout.
Windows execution itself has not been tested in the preparation environment.
If errors occur, copy the complete terminal message to the maintainer.
