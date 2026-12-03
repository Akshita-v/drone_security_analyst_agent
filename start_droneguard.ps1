$ErrorActionPreference = "Stop"

$projectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$port = 8000
if ($env:DRONEGUARD_PORT) {
    $parsedPort = 0
    if (-not [int]::TryParse($env:DRONEGUARD_PORT, [ref]$parsedPort) -or $parsedPort -lt 1 -or $parsedPort -gt 65535) {
        throw "DRONEGUARD_PORT must be an integer between 1 and 65535."
    }
    $port = $parsedPort
}

$url = "http://127.0.0.1:$port"
$healthUrl = "$url/health"
try {
    $existingHealth = Invoke-RestMethod -Uri $healthUrl -TimeoutSec 2
    if ($existingHealth.status -eq "ok") {
        Start-Process $url
        Write-Output "DroneGuard is already running at $url"
        Write-Output "Persistent session data: $(Join-Path $projectRoot 'outputs')"
        exit 0
    }
} catch {
}

$python = Get-Command python -ErrorAction SilentlyContinue
if (-not $python) {
    throw "Python was not found on PATH. Install Python 3.10+ and the project dependencies first."
}

$outputsPath = Join-Path $projectRoot "outputs"
New-Item -ItemType Directory -Force -Path $outputsPath | Out-Null
$stdoutPath = Join-Path $outputsPath "server.stdout.log"
$stderrPath = Join-Path $outputsPath "server.stderr.log"
$server = Start-Process `
    -FilePath $python.Source `
    -ArgumentList @(".\main.py", "--serve") `
    -WorkingDirectory $projectRoot `
    -RedirectStandardOutput $stdoutPath `
    -RedirectStandardError $stderrPath `
    -PassThru `
    -WindowStyle Hidden

$ready = $false
for ($attempt = 0; $attempt -lt 45; $attempt++) {
    if ($server.HasExited) {
        $stderrTail = if (Test-Path $stderrPath) { Get-Content $stderrPath -Tail 30 } else { "No server log was written." }
        throw "DroneGuard exited during startup. Server log: $stderrTail"
    }
    try {
        $health = Invoke-RestMethod -Uri $healthUrl -TimeoutSec 2
        if ($health.status -eq "ok") {
            $ready = $true
            break
        }
    } catch {
    }
    Start-Sleep -Seconds 1
}

if (-not $ready) {
    Stop-Process -Id $server.Id -ErrorAction SilentlyContinue
    throw "DroneGuard did not become ready at $healthUrl. See $stderrPath"
}

Start-Process $url
Write-Output "DroneGuard is ready at $url"
Write-Output "Persistent session data: $outputsPath"
Write-Output "Server logs: $stdoutPath and $stderrPath"
