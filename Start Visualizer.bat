@echo off
setlocal
cd /d "%~dp0"
if not exist "node_modules\electron\dist\electron.exe" (
  echo Dependencies are missing. Install Node.js, then run: npm install
  pause
  exit /b 1
)
"%~dp0node_modules\electron\dist\electron.exe" "%~dp0"
