# start-tunnel.ps1 — idempotent launcher.
#   1. Streamlit 8502 (skip if already running)
#   2. cloudflared quick tunnel (skip if already healthy, keep URL)
#   3. Sync KV current_url only if mismatched
#   4. Print fixed URL
#
# Default run after the first time = quick health check, no restart.
# Force a fresh tunnel:  .\start-tunnel.ps1 -Force

param(
    [switch]$Force
)

$ErrorActionPreference = "Stop"
$ProjectRoot = $PSScriptRoot

# ---------- load .env ----------
$envFile = Join-Path $ProjectRoot ".env"
if (-not (Test-Path $envFile)) { throw ".env not found at $envFile" }
$envVars = @{}
foreach ($line in Get-Content $envFile) {
    if ($line -match '^\s*([^#][^=]*)=(.*)$') {
        $envVars[$matches[1].Trim()] = $matches[2].Trim()
    }
}
$Token       = $envVars["CLOUDFLARE_API_TOKEN"]
$AccountId   = $envVars["CLOUDFLARE_ACCOUNT_ID"]
$NamespaceId = $envVars["TUNNEL_KV_NAMESPACE_ID"]
$ProjectName = $envVars["PAGES_PROJECT_NAME"]
if (-not ($Token -and $AccountId -and $NamespaceId -and $ProjectName)) {
    throw ".env missing one of CLOUDFLARE_API_TOKEN / CLOUDFLARE_ACCOUNT_ID / TUNNEL_KV_NAMESPACE_ID / PAGES_PROJECT_NAME"
}
$FixedUrl = "https://$ProjectName.pages.dev"

$cfLog = Join-Path $ProjectRoot "cloudflared_8502.log"

function Get-ExistingTunnelUrl {
    if (-not (Test-Path $cfLog)) { return $null }
    $content = Get-Content $cfLog -Raw -ErrorAction SilentlyContinue
    # cloudflared_8502.log persists across restarts, so take the LAST URL (current tunnel), not the first.
    $m = [regex]::Matches("$content", "https://[a-z0-9-]+\.trycloudflare\.com")
    if ($m.Count -gt 0) { return $m[$m.Count - 1].Value }
    return $null
}

# ---------- Streamlit ----------
Write-Host "[1/4] Streamlit 8502 ..." -ForegroundColor Cyan
$stConn = Get-NetTCPConnection -LocalPort 8502 -ErrorAction SilentlyContinue | Select-Object -First 1
if ($stConn) {
    Write-Host "  already running (pid=$($stConn.OwningProcess))" -ForegroundColor Green
} else {
    Write-Host "  launching..."
    $py  = "C:\path\to\miniconda3\envs\jerk5-service\python.exe"
    $app = Join-Path $ProjectRoot "app.py"
    $logOut = Join-Path $ProjectRoot "streamlit.log"
    $logErr = Join-Path $ProjectRoot "streamlit.err.log"
    Start-Process -FilePath $py `
        -ArgumentList "-m","streamlit","run",$app,
                      "--server.headless","true",
                      "--server.port","8502",
                      "--server.address","127.0.0.1" `
        -RedirectStandardOutput $logOut `
        -RedirectStandardError  $logErr `
        -WindowStyle Hidden | Out-Null
    for ($i = 0; $i -lt 30; $i++) {
        Start-Sleep -Seconds 2
        try {
            $r = Invoke-WebRequest -Uri "http://127.0.0.1:8502/_stcore/health" -TimeoutSec 3 -UseBasicParsing
            if ($r.StatusCode -eq 200) { break }
        } catch { }
    }
    Write-Host "  Streamlit ready" -ForegroundColor Green
}

# ---------- cloudflared ----------
Write-Host "[2/4] cloudflared ..." -ForegroundColor Cyan
$existing = Get-Process cloudflared -ErrorAction SilentlyContinue
$tunnelUrl = $null
$needNewTunnel = $false

if ($Force -and $existing) {
    Write-Host "  -Force given. Stopping existing (pid=$($existing.Id -join ','))" -ForegroundColor Yellow
    $existing | Stop-Process -Force
    Start-Sleep -Seconds 2
    $existing = $null
}

if ($existing) {
    $tunnelUrl = Get-ExistingTunnelUrl
    if ($tunnelUrl) {
        try {
            $hc = Invoke-WebRequest -Uri "$tunnelUrl/_stcore/health" -TimeoutSec 5 -UseBasicParsing
            if ($hc.StatusCode -eq 200) {
                Write-Host "  alive (pid=$($existing.Id -join ',')) -> $tunnelUrl" -ForegroundColor Green
            } else {
                Write-Host "  unhealthy ($($hc.StatusCode)) -> restarting" -ForegroundColor Yellow
                $needNewTunnel = $true
            }
        } catch {
            Write-Host "  process up but no response -> restarting" -ForegroundColor Yellow
            $needNewTunnel = $true
        }
    } else {
        Write-Host "  process up but URL parse failed -> restarting" -ForegroundColor Yellow
        $needNewTunnel = $true
    }
} else {
    Write-Host "  not running -> starting" -ForegroundColor Yellow
    $needNewTunnel = $true
}

if ($needNewTunnel) {
    if ($existing) { $existing | Stop-Process -Force; Start-Sleep -Seconds 2 }
    Remove-Item $cfLog -ErrorAction SilentlyContinue
    $cfExe = "C:\path\to\cloudflared.exe"
    Start-Process -FilePath $cfExe `
        -ArgumentList "tunnel","--no-autoupdate",
                      "--url","http://127.0.0.1:8502",
                      "--logfile",$cfLog `
        -WindowStyle Hidden | Out-Null
    Write-Host "  parsing new URL..."
    for ($i = 0; $i -lt 30; $i++) {
        Start-Sleep -Seconds 1
        $tunnelUrl = Get-ExistingTunnelUrl
        if ($tunnelUrl) { break }
    }
    if (-not $tunnelUrl) { throw "no trycloudflare URL within 30s. check cloudflared_8502.log" }
    Write-Host "  new tunnel -> $tunnelUrl" -ForegroundColor Green
}

# ---------- KV sync (only when mismatched) ----------
Write-Host "[3/4] KV current_url ..." -ForegroundColor Cyan
$kvUri = "https://api.cloudflare.com/client/v4/accounts/$AccountId/storage/kv/namespaces/$NamespaceId/values/current_url"
$headers = @{ "Authorization" = "Bearer $Token" }
$kvCurrent = $null
try {
    $kvCurrent = Invoke-RestMethod -Uri $kvUri -Method Get -Headers $headers
} catch {
    # key absent (first run) -> leave null, will PUT below
}
$kvCurrentStr = if ($kvCurrent) { "$kvCurrent".Trim() } else { "" }
if ($kvCurrentStr -eq $tunnelUrl) {
    Write-Host "  KV already up-to-date" -ForegroundColor Green
} else {
    Write-Host "  old=$kvCurrentStr  new=$tunnelUrl"
    $putHeaders = @{
        "Authorization" = "Bearer $Token"
        "Content-Type"  = "text/plain"
    }
    $resp = Invoke-RestMethod -Uri $kvUri -Method Put -Headers $putHeaders -Body $tunnelUrl
    if ($resp.success) {
        Write-Host "  KV updated (global propagation ~30-60s)" -ForegroundColor Green
    } else {
        throw "KV update failed: $($resp | ConvertTo-Json -Depth 4)"
    }
}

# ---------- fixed URL health ----------
Write-Host "[4/4] fixed URL probe ..." -ForegroundColor Cyan
try {
    $h = Invoke-WebRequest -Uri "$FixedUrl/_stcore/health" -TimeoutSec 10 -UseBasicParsing
    if ($h.StatusCode -eq 200) {
        Write-Host "  $FixedUrl/_stcore/health -> 200 ok" -ForegroundColor Green
    } else {
        Write-Host "  $($h.StatusCode) - KV may still be propagating. retry in ~1 min." -ForegroundColor Yellow
    }
} catch {
    Write-Host "  no response yet ($($_.Exception.Message)). wait 30-60s after a KV update." -ForegroundColor Yellow
}

Write-Host ""
Write-Host "-----------------------------------------------------" -ForegroundColor White
Write-Host "  Fixed URL     : $FixedUrl" -ForegroundColor White
Write-Host "  Internal tnl  : $tunnelUrl" -ForegroundColor DarkGray
Write-Host "-----------------------------------------------------" -ForegroundColor White
Write-Host ""
Write-Host "Re-run anytime as a health check. To force a fresh tunnel: .\start-tunnel.ps1 -Force"
