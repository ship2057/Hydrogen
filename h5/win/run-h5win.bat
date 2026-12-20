@echo off
setlocal
set "HERE=%~dp0"
set "H5WIN_HOME=%HERE:~0,-1%"
if not exist "%HERE%runtime\jre\bin\java.exe" (
  echo H5Win: bundled Java 8 runtime not found: runtime\jre\bin\java.exe
  exit /b 1
)
chcp 65001 >nul
"%HERE%runtime\jre\bin\java.exe" -Dfile.encoding=UTF-8 -Dsun.stdout.encoding=UTF-8 -Dsun.stderr.encoding=UTF-8 -Dh5win.home="%H5WIN_HOME%" -jar "%HERE%app\h5win.jar" %*
exit /b %ERRORLEVEL%
