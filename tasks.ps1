<#
.SYNOPSIS
    Developer entry points for the readmission A/B test on Windows (mirror of the Makefile).

.DESCRIPTION
    Works with Windows PowerShell 5.1 and PowerShell 7. Everything runs in Docker; the only
    host requirement is Docker Desktop (Compose v2.24+).

    If scripts are blocked on your machine:
        powershell -ExecutionPolicy Bypass -File .\tasks.ps1 demo

.EXAMPLE
    .\tasks.ps1 demo -Fresh
    .\tasks.ps1 simulate --mode single --rate 200
    .\tasks.ps1 analyze --only peeking,bandit
#>
param(
    [string]$Task = 'help',
    # demo only: wipe the exposure log first (first exposure wins, so a replay needs a clean log).
    [switch]$Fresh,
    # Extra arguments forwarded to simulate / analyze / test.
    [Parameter(ValueFromRemainingArguments = $true)]
    [object[]]$Rest
)

$ErrorActionPreference = 'Stop'
Set-Location -Path $PSScriptRoot
if ($null -eq $Rest) { $Rest = @() }
# PowerShell parses an unquoted a,b as an array; join it back so that --only peeking,bandit
# reaches the container as one comma-separated argument.
$Rest = @($Rest | ForEach-Object { if ($_ -is [array]) { $_ -join ',' } else { "$_" } })

# Demo sizing: small enough to finish in about three minutes, paced so that one simulated
# day lasts DEMO_DAY_SECONDS on screen and the dashboard visibly moves.
$DemoUsers = if ($env:DEMO_N_USERS) { $env:DEMO_N_USERS } else { '60000' }
$DemoDays = if ($env:DEMO_DAYS) { $env:DEMO_DAYS } else { '28' }
$DemoDaySeconds = if ($env:DEMO_DAY_SECONDS) { $env:DEMO_DAY_SECONDS } else { '6' }
$AllProfiles = @('--profile', 'train', '--profile', 'sim', '--profile', 'tools')

# Recorded as a tag on the registered model versions so that a model can be traced to its code.
if (-not $env:GIT_COMMIT) {
    try {
        $commit = & git rev-parse --short HEAD 2>$null
        if ($LASTEXITCODE -eq 0 -and $commit) { $env:GIT_COMMIT = "$commit".Trim() }
    } catch {
        $env:GIT_COMMIT = ''
    }
}

function Invoke-Compose {
    # Runs `docker compose <args>` and stops the script on a non-zero exit code
    # (native commands do not raise PowerShell errors by themselves).
    & docker compose @args
    if ($LASTEXITCODE -ne 0) {
        throw "docker compose $($args -join ' ') failed with exit code $LASTEXITCODE"
    }
}

function Test-ModelRegistered {
    # True only when both registry aliases resolve. The excepthook keeps the "not trained
    # yet" case quiet: a missing alias is an expected answer here, not an error to print.
    $code = "import os, sys; sys.excepthook = lambda *exc: None; from mlflow import MlflowClient; " +
        "c = MlflowClient(); n = os.environ.get('MODEL_NAME', 'readmission'); " +
        "[c.get_model_version_by_alias(n, a) for a in ('champion', 'challenger')]"
    # Out-Host keeps the command's output out of the function's return value: anything left on
    # the pipeline would be returned together with the boolean and make the result always true.
    & docker compose run --rm -T trainer python -c $code | Out-Host
    return ($LASTEXITCODE -eq 0)
}

function Reset-ExposureState {
    Invoke-Compose rm -sf router analyzer
    & docker volume rm -f readmit-ab_state | Out-Null
    Invoke-Compose up -d router analyzer
}

function Show-Help {
    Write-Host 'Usage: .\tasks.ps1 <task> [arguments]'
    Write-Host ''
    Write-Host '  build        Build the single project image (readmit-ab)'
    Write-Host '  up           Start the core stack (MLflow, variants, router, analyzer, Prometheus, Grafana)'
    Write-Host '  train        Fit A and B, register them, set the champion / challenger aliases'
    Write-Host '  simulate     Replay the full pre-registered experiment through the router (extra flags are forwarded)'
    Write-Host '  demo         Live demo: stack up, train if needed, paced simulation (-Fresh to restart from zero)'
    Write-Host '  analyze      Run the offline studies and the analysis of the live exposure log'
    Write-Host '  promote      Move the champion alias to the challenger (refused unless decision.json says ship_b)'
    Write-Host '  rollback     Restore the champion alias to the version it had before the last promotion'
    Write-Host '  test         Run the unit tests inside the project image'
    Write-Host '  lint         Static checks: ruff lint + formatting on the whole repository (same as CI)'
    Write-Host '  format       Apply ruff fixes and formatting to the working tree'
    Write-Host '  reset-state  Delete the exposure log (state volume) and restart router + analyzer'
    Write-Host '  ps           Show the state and health of the services'
    Write-Host '  logs         Follow the logs of the core services'
    Write-Host '  config       Validate compose.yaml'
    Write-Host '  down         Stop the stack (volumes are kept)'
    Write-Host '  clean        Stop the stack and DELETE its volumes (MLflow registry, exposure log, metrics)'
}

switch ($Task.ToLowerInvariant()) {
    'help' { Show-Help }
    'build' { Invoke-Compose build mlflow }
    'up' {
        Invoke-Compose up -d
        Write-Host 'Grafana http://localhost:3000   MLflow http://localhost:5000   Prometheus http://localhost:9090   Router http://localhost:8080/docs'
    }
    'train' { Invoke-Compose run --rm trainer }
    'simulate' { Invoke-Compose run --rm simulator @Rest }
    'demo' {
        Invoke-Compose up -d --wait --wait-timeout 300 mlflow
        if ($Fresh) { Reset-ExposureState }
        Invoke-Compose up -d
        if (Test-ModelRegistered) {
            Write-Host 'Models already registered - skipping training.'
        } else {
            Write-Host 'No registered model yet - training.'
            Invoke-Compose run --rm trainer
        }
        # Restart the variants so their health probe starts a fresh grace period with the aliases in place.
        Invoke-Compose restart variant-a variant-b
        Invoke-Compose up -d --wait --wait-timeout 300
        Write-Host 'Open http://localhost:3000 - the dashboard refreshes every 5 s.'
        Invoke-Compose run --rm simulator --n-users $DemoUsers --days $DemoDays --day-seconds $DemoDaySeconds
    }
    'analyze' { Invoke-Compose run --rm tools python -m readmit_ab.analysis.run_all @Rest }
    'promote' { Invoke-Compose --profile tools run --rm tools python -m readmit_ab.promote }
    'rollback' { Invoke-Compose --profile tools run --rm tools python -m readmit_ab.promote --rollback }
    'test' { Invoke-Compose run --rm tools python -m pytest @Rest }
    # The whole repository is mounted read-only so that lint covers the same files as CI (ruff check .).
    'lint' { Invoke-Compose run --rm -v "${PSScriptRoot}:/repo:ro" -w /repo tools sh -c 'ruff check . && ruff format --check .' }
    'format' { Invoke-Compose run --rm -v "${PSScriptRoot}:/repo" -w /repo tools sh -c 'ruff check --fix . && ruff format .' }
    'reset-state' { Reset-ExposureState }
    'ps' { Invoke-Compose ps }
    'logs' { Invoke-Compose logs -f --tail 100 }
    'config' { Invoke-Compose @AllProfiles config -q }
    'down' { Invoke-Compose @AllProfiles down --remove-orphans }
    'clean' { Invoke-Compose @AllProfiles down --volumes --remove-orphans }
    default {
        Show-Help
        throw "Unknown task '$Task'"
    }
}
