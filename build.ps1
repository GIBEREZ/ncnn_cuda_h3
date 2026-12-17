# Build an x64 Release executable from a normal PowerShell prompt.
# Examples: .\build.ps1
#           .\build.ps1 -Arch 89 -Jobs 8 -MediaPrefix D:\libs\h3-codecs
[CmdletBinding()]
param(
    [Alias('CudaArchitectures')]
    [ValidatePattern('^(native|[0-9]+(;[0-9]+)*)$')]
    [string] $Arch = 'native',
    [string] $MediaPrefix,
    [string] $BuildDir = (Join-Path $PSScriptRoot 'build'),
    [ValidateRange(1, 256)]
    [int] $Jobs = 8
)

$ErrorActionPreference = 'Stop'
$saved = @{}
function Set-H3BuildEnvironment([string] $Name, [string] $Value) {
    $current = [Environment]::GetEnvironmentVariable($Name)
    if ($current -ceq $Value) { return }
    if (!$saved.ContainsKey($Name)) { $saved[$Name] = $current }
    [Environment]::SetEnvironmentVariable($Name, $Value)
}

function Find-H3BuildTool([string] $Name, [string] $Fallback) {
    $tool = Get-Command $Name -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($tool) { return $tool.Source }
    if ($Fallback -and (Test-Path -LiteralPath $Fallback -PathType Leaf)) { return $Fallback }
    throw "Cannot find $Name. Install the tool or add it to PATH."
}

try {
    $BuildDir = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($BuildDir)
    $tmp = New-Item -ItemType Directory -Path (Join-Path $BuildDir 'tmp') -Force
    # NVCC's device-link step can misparse special characters in system temp paths.
    Set-H3BuildEnvironment 'TEMP' $tmp.FullName
    Set-H3BuildEnvironment 'TMP' $tmp.FullName

    $vs = $env:VSINSTALLDIR
    if (!$vs -or !(Test-Path -LiteralPath "$vs\VC\Auxiliary\Build\vcvars64.bat")) {
        $vswhere = Find-H3BuildTool 'vswhere.exe' "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
        $vs = & $vswhere -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
    }
    if (!$vs -or !(Test-Path -LiteralPath "$vs\VC\Auxiliary\Build\vcvars64.bat")) {
        throw 'Install the Visual Studio x64 C++ build tools and Windows SDK.'
    }
    $vsTools = "$vs\Common7\IDE\CommonExtensions\Microsoft\CMake"
    $cmake = Find-H3BuildTool 'cmake.exe' "$vsTools\CMake\bin\cmake.exe"
    $ninja = Find-H3BuildTool 'ninja.exe' "$vsTools\Ninja\ninja.exe"

    # Import the compiler's environment for this script only.
    Set-H3BuildEnvironment 'H3_VCVARS' "$vs\VC\Auxiliary\Build\vcvars64.bat"
    $vcenv = & $env:ComSpec /d /c 'call "%H3_VCVARS%" >nul && set'
    if ($LASTEXITCODE) { throw "vcvars64.bat failed ($LASTEXITCODE)." }
    foreach ($line in $vcenv) {
        if ($line -match '^([^=]+)=(.*)$') { Set-H3BuildEnvironment $Matches[1] $Matches[2] }
    }
    $cuda = $env:CUDA_PATH
    if (!$cuda -or !(Test-Path -LiteralPath "$cuda\bin\nvcc.exe")) {
        $cuda = Split-Path -Parent (Split-Path -Parent (Find-H3BuildTool 'nvcc.exe'))
    }
    Set-H3BuildEnvironment 'CUDA_PATH' $cuda
    Set-H3BuildEnvironment 'PATH' "$cuda\bin\x64;$cuda\bin;$(Split-Path -Parent $ninja);$env:PATH"

    if (!$MediaPrefix -and (Test-Path -LiteralPath "$BuildDir\h3-codecs\lib\vpx.lib")) {
        $MediaPrefix = "$BuildDir\h3-codecs"
    }
    if ($MediaPrefix) { $MediaPrefix = (Resolve-Path -LiteralPath $MediaPrefix).Path }

    $configure = @(
        '-S', $PSScriptRoot, '-B', $BuildDir, '-G', 'Ninja',
        "-DCMAKE_MAKE_PROGRAM:FILEPATH=$ninja",
        "-DCMAKE_CUDA_COMPILER:FILEPATH=$cuda\bin\nvcc.exe",
        '-DCMAKE_BUILD_TYPE=Release', '-DCMAKE_TRY_COMPILE_CONFIGURATION=Release',
        "-DCMAKE_CUDA_ARCHITECTURES=$Arch", "-DH3_CUDA_ARCHITECTURES=$Arch",
        '-DNCNN_RUNTIME_CPU=OFF', '-DNCNN_AVX512=OFF',
        "-DH3_MEDIA_PREFIX:PATH=$MediaPrefix"
    )
    & $cmake @configure
    if ($LASTEXITCODE) { throw "CMake configuration failed ($LASTEXITCODE)." }
    & $cmake --build $BuildDir --parallel $Jobs
    if ($LASTEXITCODE) { throw "Release build failed ($LASTEXITCODE)." }
}
finally {
    foreach ($key in $saved.Keys) {
        [Environment]::SetEnvironmentVariable($key, $saved[$key])
    }
}
