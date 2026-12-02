param(
    [string]$Python = 'python',
    [ValidateRange(1, 65535)][int]$Port = 7860,
    [switch]$CheckOnly
)

$ErrorActionPreference = 'Stop'
Push-Location $PSScriptRoot
try {
    foreach ($ragThreadName in @('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS')) {
        if (-not [Environment]::GetEnvironmentVariable($ragThreadName, 'Process')) {
            [Environment]::SetEnvironmentVariable($ragThreadName, '1', 'Process')
        }
    }
    $env:PYTHONIOENCODING = 'utf-8'
    & $Python -X utf8 'project/scripts/check_environment.py' --check-ollama
    if ($LASTEXITCODE -ne 0) {
        throw '运行前检查未通过，请按提示处理；没有启动网页服务。'
    }
    if (-not $CheckOnly) {
        $env:GRADIO_SERVER_NAME = '127.0.0.1'
        $env:GRADIO_SERVER_PORT = [string]$Port
        Write-Host "正在启动产品手册助手：http://127.0.0.1:$Port"
        & $Python -X utf8 'project/app.py'
        if ($LASTEXITCODE -ne 0) {
            throw '应用退出时报告错误，请查看上方异常。'
        }
    }
} finally {
    Pop-Location
}
