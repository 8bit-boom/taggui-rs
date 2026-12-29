@echo off
setlocal EnableDelayedExpansion
title TagGUI-rs installer

echo.
echo ============================================
echo   TagGUI-rs installer
echo ============================================
echo.
echo This installs everything needed to build and run TagGUI-rs:
echo   1. Git (optional, needed for updates)
echo   2. The Rust toolchain (rustup + cargo)
echo   3. CMake and LLVM/libclang (needed to build the local-model engine)
echo   4. Microsoft C++ build tools (only if the build needs them)
echo   5. GPU support: CUDA (NVIDIA) or Vulkan (AMD/Intel) when a GPU is
echo      found - this is what makes local captioning fast (llama.cpp's
echo      GPU kernels replace the Python app's SageAttention/FlashAttention)
echo   6. TagGUI-rs itself, built with GPU features when possible
echo The first build downloads dependencies and can take 5-15 minutes
echo (longer with the CUDA build).
echo.

cd /d "%~dp0"

rem ---------------------------------------------------------------------------
rem 1. Git (only needed for update.bat; a ZIP download works without it).
rem ---------------------------------------------------------------------------
where git >nul 2>nul
if %errorlevel% neq 0 (
    echo [git] Git was not found. It is only needed for automatic updates
    echo        ^(update.bat^). You can install it later from
    echo        https://git-scm.com/downloads - continuing without it.
) else (
    echo [git] Found.
)

rem ---------------------------------------------------------------------------
rem 2. Rust toolchain.
rem ---------------------------------------------------------------------------
set "CARGO_BIN=%USERPROFILE%\.cargo\bin"
set "PATH=%CARGO_BIN%;%PATH%"

where cargo >nul 2>nul
if %errorlevel% equ 0 (
    echo [rust] Found.
    goto :build
)

echo [rust] Rust was not found. Installing the Rust toolchain...
where winget >nul 2>nul
if %errorlevel% equ 0 (
    echo [rust] Installing rustup via winget...
    winget install --id Rustlang.Rustup -e --accept-source-agreements --accept-package-agreements
) else (
    echo [rust] winget not available; downloading rustup-init.exe...
    curl -L --fail -o "%TEMP%\rustup-init.exe" https://win.rustup.rs/x86_64
    if !errorlevel! neq 0 (
        echo [rust] ERROR: could not download rustup-init.exe.
        echo        Download it manually from https://rustup.rs and run:
        echo            rustup-init.exe -y
        goto :fail
    )
    "%TEMP%\rustup-init.exe" -y --default-toolchain stable-x86_64-pc-windows-msvc
)

rem rustup installs into %USERPROFILE%\.cargo\bin - pick it up in this
rem session without restarting the terminal.
if exist "%CARGO_BIN%\cargo.exe" (
    echo [rust] Installed.
) else (
    echo [rust] ERROR: cargo was not installed. Open a NEW terminal window
    echo        and run install.bat again. If that fails, install Rust
    echo        manually from https://rustup.rs
    goto :fail
)

:build
rem ---------------------------------------------------------------------------
rem 2b. CMake and LLVM/libclang - the local GGUF captioning engine
rem     (llama.cpp) is built from C sources at compile time and its
rem     bindings are generated with libclang.
rem ---------------------------------------------------------------------------
where cmake >nul 2>nul
if %errorlevel% neq 0 (
    echo [cmake] CMake was not found. Installing via winget...
    where winget >nul 2>nul
    if %errorlevel% equ 0 (
        winget install --id Kitware.CMake -e --accept-source-agreements --accept-package-agreements
        echo [cmake] If the build below still cannot find CMake, open a NEW
        echo        terminal and run install.bat again.
    ) else (
        echo [cmake] WARNING: winget not available - install CMake manually
        echo        from https://cmake.org/download/ and re-run install.bat.
    )
) else (
    echo [cmake] Found.
)
if exist "C:\Program Files\LLVM\bin\libclang.dll" (
    echo [llvm] Found libclang.
    set "LIBCLANG_PATH=C:\Program Files\LLVM\bin"
) else (
    echo [llvm] LLVM/libclang not found. Installing via winget...
    where winget >nul 2>nul
    if %errorlevel% equ 0 (
        winget install --id LLVM.LLVM -e --accept-source-agreements --accept-package-agreements
        if exist "C:\Program Files\LLVM\bin\libclang.dll" (
            set "LIBCLANG_PATH=C:\Program Files\LLVM\bin"
            rem Persist for future terminals too.
            setx LIBCLANG_PATH "C:\Program Files\LLVM\bin" >nul
        ) else (
            echo [llvm] WARNING: libclang still missing - the local-model
            echo        engine will not build. Install LLVM from
            echo        https://releases.llvm.org and re-run install.bat.
        )
    ) else (
        echo [llvm] WARNING: winget not available - install LLVM manually
        echo        from https://releases.llvm.org and set LIBCLANG_PATH.
    )
)

rem ---------------------------------------------------------------------------
rem 2c. GPU detection and acceleration setup. llama.cpp's CUDA/Vulkan
rem     kernels (with built-in flash attention) are the fast path; the
rem     toolchain is installed automatically when a GPU is found.
rem ---------------------------------------------------------------------------
set "BUILD_FEATURES="
nvidia-smi --query-gpu=name --format=csv,noheader >nul 2>nul
if %errorlevel% equ 0 (
    echo [gpu] NVIDIA GPU detected:
    nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
    call :find_nvcc
    if defined NVCC_PATH (
        echo [gpu] CUDA toolkit found - building with CUDA support.
        set "BUILD_FEATURES=--features tg-caption/cuda"
        rem Compile the CUDA kernels only for the installed GPU(s) instead of
        rem every architecture: this is what makes the llama.cpp step take
        rem minutes instead of an hour. An existing CMAKE_CUDA_ARCHITECTURES
        rem value wins. ^(compute_cap "8.9" -^> "89"^)
        if not defined CMAKE_CUDA_ARCHITECTURES (
            set "CUDA_ARCHS="
            for /f "tokens=1,2 delims=." %%A in ('nvidia-smi --query-gpu=compute_cap "--format=csv,noheader" 2^>nul') do (
                set "CAP_OK="
                echo %%A%%B| findstr /r /x "[0-9][0-9]*" >nul 2>&1 && set "CAP_OK=1"
                if defined CAP_OK if not "%%B"=="" (
                    if defined CUDA_ARCHS (
                        set "CUDA_ARCHS=!CUDA_ARCHS!;%%A%%B"
                    ) else (
                        set "CUDA_ARCHS=%%A%%B"
                    )
                )
            )
            if defined CUDA_ARCHS (
                set "CMAKE_CUDA_ARCHITECTURES=!CUDA_ARCHS!"
                echo [gpu] Compiling CUDA kernels only for this GPU ^(architecture !CUDA_ARCHS!^) - much faster.
            )
        )
        goto :gpu_done
    )
    echo [gpu] CUDA toolkit not installed. It enables GPU-accelerated local
    echo        captioning ^(the fast path^). It is a large download
    echo        ^(3-4 GB^) and takes several minutes to install.
    where winget >nul 2>nul
    if %errorlevel% equ 0 (
        choice /C YN /M "Install the CUDA toolkit now"
        if !errorlevel! equ 1 (
            echo [gpu] Installing the CUDA toolkit via winget...
            winget install --id Nvidia.CUDA -e --accept-source-agreements --accept-package-agreements
            call :find_nvcc
            if defined NVCC_PATH (
                rem CUDA_PATH/session wiring happened in :find_nvcc.
                setx CUDA_PATH "!CUDA_DIR!" >nul
                set "BUILD_FEATURES=--features tg-caption/cuda"
                echo [gpu] CUDA installed - building with CUDA support.
                goto :gpu_done
            )
            echo [gpu] CUDA was installed but nvcc is not visible to this
            echo        session yet. Open a NEW terminal and run install.bat
            echo        again to get a CUDA build; continuing CPU-only.
        ) else (
            echo [gpu] Skipping CUDA - building CPU-only.
        )
    ) else (
        echo [gpu] winget not available - install the CUDA toolkit from
        echo        https://developer.nvidia.com/cuda-downloads and re-run
        echo        install.bat for a GPU build. Continuing CPU-only.
    )
    goto :gpu_done
)

rem No NVIDIA GPU: check for other display adapters (AMD/Intel) and offer
rem Vulkan - llama.cpp's other GPU backend.
powershell -NoProfile -Command "if (Get-CimInstance Win32_VideoController | Where-Object { $_.Name -notmatch 'NVIDIA|Basic|Hyper-V' }) { exit 0 } else { exit 1 }" >nul 2>nul
if %errorlevel% equ 0 (
    echo [gpu] Non-NVIDIA GPU detected ^(AMD/Intel^). Vulkan gives GPU
    echo        acceleration for local captioning on these cards.
    call :find_vulkan
    if defined BUILD_FEATURES (
        echo [gpu] Vulkan SDK found - building with Vulkan support.
        goto :gpu_done
    )
    where winget >nul 2>nul
    if %errorlevel% equ 0 (
        choice /C YN /M "Install the Vulkan SDK now"
        if !errorlevel! equ 1 (
            echo [gpu] Installing the Vulkan SDK via winget...
            winget install --id KhronosGroup.VulkanSDK -e --accept-source-agreements --accept-package-agreements
            call :find_vulkan
            if defined BUILD_FEATURES (
                echo [gpu] Vulkan SDK installed - building with Vulkan support.
                goto :gpu_done
            )
            echo [gpu] The Vulkan SDK is not visible to this session. Open a
            echo        NEW terminal and run install.bat again to get a
            echo        Vulkan build; continuing CPU-only.
        )
    ) else (
        echo [gpu] winget not available - install the Vulkan SDK from
        echo        https://vulkan.lunarg.com/sdk/home and re-run
        echo        install.bat for a GPU build.
    )
) else (
    echo [gpu] No GPU detected - local captioning will run on CPU.
    echo        The remote API backend is unaffected.
)

:gpu_done

rem A previously interrupted GPU build can leave a partial CMake cache
rem ^(CMakeCache.txt without the generated project^); the cmake crate then
rem skips reconfiguration and every build dies with MSB1009. Remove any
rem such broken build tree before building.
call :purge_broken_cmake
call :purge_cuda_mismatch

rem ---------------------------------------------------------------------------
rem 3. Build TagGUI-rs with the chosen features.
rem ---------------------------------------------------------------------------
echo.
echo [build] Building TagGUI-rs !BUILD_FEATURES! ...
cargo build --release -p tg-gui !BUILD_FEATURES!
if %errorlevel% neq 0 (
    echo [build] The build failed once. A just-updated rustup can lock its
    echo          launcher for a few seconds - waiting and retrying...
    timeout /t 5 /nobreak >nul
    cargo build --release -p tg-gui !BUILD_FEATURES!
)
if %errorlevel% equ 0 goto :build_ok

echo.
echo [build] The build failed. On a fresh Windows machine this is almost
echo         always a missing Microsoft C++ linker ^(MSVC^). Installing the
echo         Visual Studio Build Tools now ^(about 2-7 GB; this takes a
echo         while^)...
where winget >nul 2>nul
if %errorlevel% equ 0 (
    winget install --id Microsoft.VisualStudio.2022.BuildTools -e ^
        --accept-source-agreements --accept-package-agreements ^
        --override "--quiet --wait --norestart --add Microsoft.VisualStudio.Workload.VCTools --includeRecommended"
) else (
    echo [build] winget not available; downloading the Visual Studio Build
    echo         Tools installer directly...
    curl -L --fail -o "%TEMP%\vs_BuildTools.exe" https://aka.ms/vs/17/release/vs_BuildTools.exe
    if !errorlevel! neq 0 (
        echo [build] ERROR: could not download the Build Tools installer.
        goto :fail
    )
    "%TEMP%\vs_BuildTools.exe" --quiet --wait --norestart ^
        --add Microsoft.VisualStudio.Workload.VCTools --includeRecommended
)

echo.
echo [build] Retrying the build (a NEW terminal window may be needed if
echo         this still fails - reopen one and run install.bat again)...
cargo build --release -p tg-gui !BUILD_FEATURES!
if %errorlevel% neq 0 (
    echo [build] The build failed again. If the GPU feature is the
    echo         problem, retrying CPU-only so you still get a working
    echo         app...
    cargo build --release -p tg-gui
    if %errorlevel% equ 0 goto :build_ok_cpu
    echo [build] ERROR: the CPU-only build also fails. Try these, in order:
    echo         1. Close this window, open a NEW terminal, run install.bat
    echo            again (installations above may not be visible yet).
    echo         2. rustup update
    echo         3. If nothing helps, open an issue with the full output.
    goto :fail
)

:build_ok_cpu
echo.
echo [done] Build succeeded (CPU-only fallback).
goto :finish

:build_ok
echo.
echo [done] Build succeeded.
:finish
if not exist "target\release\tag-gui.exe" (
    echo [done] ERROR: expected binary is missing - target\release\tag-gui.exe
    goto :fail
)

rem ---------------------------------------------------------------------------
rem 3b. Copy the CUDA runtime DLLs next to the exe (cudart/cublas), so the
rem     app runs without the toolkit on PATH - and on machines that only
rem     got the binary.
rem ---------------------------------------------------------------------------
if defined CUDA_DIR (
    call :copy_cuda_dlls "!CUDA_DIR!"
)

rem ---------------------------------------------------------------------------
rem 4. Launcher.
rem ---------------------------------------------------------------------------
echo [done] Double-click start.bat to start the app.
echo        Use update.bat to pull new versions and rebuild.
echo.
choice /C YN /M "Launch TagGUI-rs now"
if !errorlevel! equ 1 start "" "%~dp0target\release\tag-gui.exe"
exit /b 0

:find_nvcc
rem Locate nvcc: PATH first, then the standard CUDA install directories.
rem Sets NVCC_PATH and CUDA_DIR (toolkit root) and wires CUDA_PATH into
rem this session (MSBuild's CUDA targets need it - the installer's
rem machine-level value is not visible to a running parent shell).
set "NVCC_PATH="
set "CUDA_DIR="
rem Several toolkits side by side (e.g. 13.2 + 13.5) break the build: CMake
rem takes headers from one while MSBuild's CUDA integration uses another
rem ("CUDA compiler and CUDA toolkit headers are incompatible"). Pin ONE:
rem the newest standard install (last in name order), else nvcc on PATH.
for /d %%D in ("C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v*") do (
    if exist "%%D\bin\nvcc.exe" (
        set "NVCC_PATH=%%D\bin\nvcc.exe"
        set "CUDA_DIR=%%D"
    )
)
if not defined CUDA_DIR (
    where nvcc >nul 2>nul
    if !errorlevel! equ 0 (
        for /f "delims=" %%P in ('where nvcc') do (
            if not defined NVCC_PATH (
                set "NVCC_PATH=%%P"
                for %%D in ("%%P\..\..") do set "CUDA_DIR=%%~fD"
            )
        )
    )
)
:find_nvcc_done
if defined CUDA_DIR (
    set "CUDA_PATH=!CUDA_DIR!"
    for %%V in ("!CUDA_DIR!") do set "CUDA_FOLDER=%%~nxV"
    set "CUDA_VER=!CUDA_FOLDER:v=V!"
    set "CUDA_VER=!CUDA_VER:.=_!"
    set "CUDA_PATH_!CUDA_VER!=!CUDA_DIR!"
    set "PATH=!CUDA_DIR!\bin;%PATH%"
    set "CUDAToolkit_ROOT=!CUDA_DIR!"
    rem NOTE: do not set CMAKE_GENERATOR_TOOLSET - the cmake crate already passes
    rem -Thost=x64 and the two conflict. CUDA_PATH + CUDAToolkit_ROOT suffice.
    set "CMAKE_GENERATOR_TOOLSET="
    rem Some winget CUDA installs leave the registry InstallDir value out,
    rem which makes MSBuild's CUDA integration resolve CudaToolkitDir to
    rem empty. Repair it when missing (best-effort; needs admin - the
    rem version-specific env var above covers the non-admin case).
    reg query "HKLM\SOFTWARE\NVIDIA Corporation\GPU Computing Toolkit\CUDA\!CUDA_FOLDER!" /v InstallDir >nul 2>nul
    if !errorlevel! neq 0 (
        reg add "HKLM\SOFTWARE\NVIDIA Corporation\GPU Computing Toolkit\CUDA\!CUDA_FOLDER!" /v InstallDir /t REG_SZ /d "!CUDA_DIR!" /f >nul 2>&1
        echo [gpu] Repaired the CUDA registry InstallDir entry.
    )
)
exit /b 0

:find_vulkan
rem Use the Vulkan SDK from VULKAN_SDK when it is complete, else the newest
rem one (last in name order) under C:\VulkanSDK - a session started before
rem the SDK was installed has no VULKAN_SDK. When found, sets VULKAN_SDK,
rem adds its Bin folder (glslc) to PATH and selects the Vulkan feature.
set "VULKAN_DIR="
if defined VULKAN_SDK if exist "%VULKAN_SDK%\Lib\vulkan-1.lib" set "VULKAN_DIR=%VULKAN_SDK%"
if defined VULKAN_DIR goto :find_vulkan_found
for /d %%D in ("C:\VulkanSDK\*") do (
    if exist "%%D\Lib\vulkan-1.lib" set "VULKAN_DIR=%%D"
)
if not defined VULKAN_DIR exit /b 0
:find_vulkan_found
set "VULKAN_SDK=!VULKAN_DIR!"
set "PATH=!VULKAN_DIR!\Bin;!PATH!"
set "BUILD_FEATURES=--features tg-caption/vulkan"
exit /b 0

:purge_broken_cmake
rem Remove llama.cpp cmake build trees that were configured but never
rem finished (CMakeCache.txt present, generated project missing) - they
rem make every subsequent build fail with MSB1009.
for /d %%F in ("target\release\build\llama-cpp-sys-2-*") do (
    if exist "%%F\out\build\CMakeCache.txt" (
        if not exist "%%F\out\build\INSTALL.vcxproj" (
            echo [build] Removing a stale partial cmake build tree...
            rd /s /q "%%F\out\build"
        )
    )
)
exit /b 0

:copy_cuda_dlls
rem %1 = the CUDA toolkit root; copies the runtime DLLs the local-model
rem engine links against next to tag-gui.exe. CUDA 12 keeps them in
rem `bin`, CUDA 13 in `bin\x64` - check both. The file lists must come
rem from `dir /b`: a plain `for %%F in (glob)` expands against the
rem current directory, which has no matches.
set "CUDA_BIN=%~1\bin"
if not exist "target\release" exit /b 0
set "COPIED="
for %%S in ("%CUDA_BIN%" "%CUDA_BIN%\x64") do (
    for /f "delims=" %%F in ('dir /b "%%~S\cudart64_*.dll" 2^>nul') do (
        copy /y "%%~S\%%F" "target\release\%%F" >nul
        set "COPIED=1"
    )
    for /f "delims=" %%F in ('dir /b "%%~S\cublas64_*.dll" 2^>nul') do (
        copy /y "%%~S\%%F" "target\release\%%F" >nul
        set "COPIED=1"
    )
    for /f "delims=" %%F in ('dir /b "%%~S\cublasLt64_*.dll" 2^>nul') do (
        copy /y "%%~S\%%F" "target\release\%%F" >nul
        set "COPIED=1"
    )
)
if defined COPIED (
    echo [done] CUDA runtime DLLs copied next to the app.
) else (
    echo [gpu] WARNING: CUDA runtime DLLs not found in the toolkit -
    echo        the app may fail to start. Re-run install.bat.
)
exit /b 0

:fail
echo.
echo Installation did not complete. Fix the issue above and run
echo install.bat again - it is safe to re-run at any time.
echo.
pause
exit /b 1

:purge_cuda_mismatch
rem CMake caches the toolkit it found at configure time and the cargo build
rem script then skips re-configuring. If the chosen toolkit changed since
rem that configure, drop the cached llama.cpp build so it is redone.
if not defined CUDA_DIR exit /b 0
set "CUDA_MARK=target\cuda_toolkit.txt"
set "CUDA_OLD="
if exist "!CUDA_MARK!" set /p CUDA_OLD=<"!CUDA_MARK!"
set "CUDA_NEW=!CUDA_DIR!|cfg2"
if /i not "!CUDA_OLD!"=="!CUDA_NEW!" (
    for /d %%F in ("target\release\build\llama-cpp-sys-2-*") do (
        if exist "%%F\out\build" (
            echo [build] CUDA toolkit changed - discarding the cached llama.cpp build...
            rd /s /q "%%F\out\build"
        )
    )
    if not exist target mkdir target
    >"!CUDA_MARK!" echo !CUDA_NEW!
)
exit /b 0
