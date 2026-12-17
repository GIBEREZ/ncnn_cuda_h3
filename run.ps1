# Run from the project directory. Resolve paths supplied by the caller against their working directory.
$exe = Join-Path $PSScriptRoot 'build\src\ncnn_cuda_h3.exe'
if (!(Test-Path -LiteralPath $exe)) { throw 'Build the executable with .\build.ps1 first.' }
$savedPath = $env:PATH
try {
    $cuda = $env:CUDA_PATH
    if (!$cuda) {
        $nvcc = Get-Command nvcc.exe -ErrorAction SilentlyContinue
        if ($nvcc) { $cuda = Split-Path -Parent (Split-Path -Parent $nvcc.Source) }
    }
    if ($cuda) { $env:PATH = "$cuda\bin\x64;$cuda\bin;$env:PATH" }
    & $exe @args
    $result = $LASTEXITCODE
}
finally {
    $env:PATH = $savedPath
}
exit $result
