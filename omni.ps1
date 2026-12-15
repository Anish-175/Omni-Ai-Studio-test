<#
.SYNOPSIS
  One-line Windows PowerShell entrypoint for Omni-AI Studio (Standalone Config-Driven Agentic Edition).

.EXAMPLE
  .\omni.ps1 start
  .\omni.ps1 start --gpu A100 --prefetch-video
  .\omni.ps1 open
  .\omni.ps1 meter
  .\omni.ps1 meter --wipe
  .\omni.ps1 backup
  .\omni.ps1 refresh
  .\omni.ps1 stop
  .\omni.ps1 docs
#>
param(
    [Parameter(Position = 0)]
    [ValidateSet("start", "open", "meter", "backup", "refresh", "stop", "docs", "help")]
    [string]$Action = "help",

    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$ExtraArgs
)

$ErrorActionPreference = "Stop"

$RootDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$StateFile = Join-Path $RootDir ".omni_studio_state.json"
$WslDistro = "Ubuntu-24.04"

function Convert-ToWslPath {
    param([string]$WinPath)
    $full = [System.IO.Path]::GetFullPath($WinPath)
    if ($full -match "^([A-Za-z]):\\(.*)$") {
        $drive = $Matches[1].ToLower()
        $rest = ($Matches[2] -replace "\\", "/")
        return "/mnt/$drive/$rest"
    }
    return ($full -replace "\\", "/")
}

function Get-UiPort {
    $port = 8090
    if (Test-Path $StateFile) {
        try {
            $st = Get-Content $StateFile -Raw | ConvertFrom-Json
            if ($st.ui_port) { $port = [int]$st.ui_port }
        } catch {}
    }
    return $port
}

function Open-InBrowser {
    param([string]$Target)
    $chromePaths = @(
        "$env:ProgramFiles\Google\Chrome\Application\chrome.exe",
        "${env:ProgramFiles(x86)}\Google\Chrome\Application\chrome.exe",
        "$env:LocalAppData\Google\Chrome\Application\chrome.exe"
    )
    $chrome = $chromePaths | Where-Object { Test-Path $_ } | Select-Object -First 1
    if ($chrome) {
        Start-Process -FilePath $chrome -ArgumentList $Target
    } else {
        Start-Process $Target
    }
}

if ($Action -eq "help") {
    Write-Host "Omni-AI Studio — Standalone Control Plane" -ForegroundColor Cyan
    Write-Host ""
    Write-Host "  .\omni.ps1 start [--gpu L4|A100] [--prefetch-video] [--idle-min 30] [--reuse] [--stop-existing]"
    Write-Host "  .\omni.ps1 open                   Open Studio UI (http://127.0.0.1:8090) in Chrome"
    Write-Host "  .\omni.ps1 meter [--wipe]         Show live Colab CU balance & dollar burn (--wipe flushes VRAM/RAM)"
    Write-Host "  .\omni.ps1 backup                 Mirror L4 + Max quants & LoRAs into 5 TB Google Drive Vault"
    Write-Host "  .\omni.ps1 refresh                Rotate encrypted SSH tunnel ports if WSL2 forwarding stalls"
    Write-Host "  .\omni.ps1 stop                   Wipe remote RAM/cache, stop Colab GPU, verify Active assignments: 0"
    Write-Host "  .\omni.ps1 docs                   Rebuild and open docs\Omni-AI-Owners-Manual.pdf"
    exit 0
}

if ($Action -eq "open") {
    $port = Get-UiPort
    $url = "http://127.0.0.1:$port"
    Write-Host "[open] Launching Omni-AI Studio at $url" -ForegroundColor Cyan
    Open-InBrowser -Target $url
    exit 0
}

if ($Action -eq "docs") {
    $builder = Join-Path $RootDir "docs\build_manual.py"
    $pdfPath = Join-Path $RootDir "docs\Omni-AI-Owners-Manual.pdf"
    Write-Host "[docs] Rebuilding Owner's Manual PDF..." -ForegroundColor Cyan
    & python $builder
    if ($LASTEXITCODE -ne 0) {
        exit $LASTEXITCODE
    }
    if (Test-Path $pdfPath) {
        Write-Host "[docs] Opening $pdfPath" -ForegroundColor Green
        Start-Process $pdfPath
    }
    exit 0
}

# Forward HF_TOKEN in-memory into WSL2 if present (never written to disk)
if ($env:HF_TOKEN) {
    if ($env:WSLENV) {
        if ($env:WSLENV -notmatch "(^|:)HF_TOKEN(/u)?($|:)") {
            $env:WSLENV = "$($env:WSLENV):HF_TOKEN/u"
        }
    } else {
        $env:WSLENV = "HF_TOKEN/u"
    }
}

$WslRoot = Convert-ToWslPath -WinPath $RootDir
$WslScript = "$WslRoot/host/run_omni_studio.py"

# Run through a login bash wrapper with positional "$@" so WSL2 ~/.bashrc HF_TOKEN
# is inherited cleanly while preserving exact space-safe argument boundaries.
$wslArgs = @("-d", $WslDistro, "-e", "bash", "-lc", 'exec python3 "$@"', "_", $WslScript, $Action)
if ($ExtraArgs) {
    $wslArgs += $ExtraArgs
}

& wsl @wslArgs
exit $LASTEXITCODE
