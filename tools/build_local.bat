@echo off
REM RayPort: fallback build for machines where CMake cannot find a matching
REM Visual Studio generator (the RVCE laptop has VS 18; CMake only knows VS 17).
REM Set VS_ROOT and RAYPORT_ARCH before running to override these defaults.
setlocal
if not defined VS_ROOT set "VS_ROOT=C:\Program Files\Microsoft Visual Studio\18\Community"
if not defined RAYPORT_ARCH set "RAYPORT_ARCH=sm_86"
set "VCVARS=%VS_ROOT%\VC\Auxiliary\Build\vcvars64.bat"

if not exist "%VCVARS%" (
  echo ERROR: vcvars64.bat not found at "%VCVARS%"
  echo Set VS_ROOT to the Visual Studio installation directory and retry.
  exit /b 1
)

call "%VCVARS%" >nul
if errorlevel 1 exit /b 1
if not exist build mkdir build

echo [1/3] CPU reference
cl /nologo /std:c++17 /O2 /EHsc /W3 /D_CRT_SECURE_NO_WARNINGS kernels\cpu\raycast_cpu.cpp /Fo:build\ /Fe:build\raycast_cpu.exe
if errorlevel 1 goto :fail

echo [2/3] CUDA backend (%RAYPORT_ARCH%)
nvcc -std=c++17 -O2 -arch=%RAYPORT_ARCH% -Xcompiler "/EHsc /W3 /D_CRT_SECURE_NO_WARNINGS" kernels\cuda\raycast_cuda.cu -o build\raycast_cuda.exe
if errorlevel 1 goto :fail

echo [3/3] SIMD backend (AVX2)
cl /nologo /std:c++17 /O2 /EHsc /W3 /D_CRT_SECURE_NO_WARNINGS /arch:AVX2 kernels\simd\raycast_simd.cpp /Fo:build\ /Fe:build\raycast_simd.exe
if errorlevel 1 goto :fail

echo.
echo BUILD OK
exit /b 0

:fail
echo.
echo BUILD FAILED
exit /b 1
