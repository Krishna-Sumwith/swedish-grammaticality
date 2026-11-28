#Requires -Version 5.1
[CmdletBinding()]
param([switch]$Publish)

$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $false
$ModelId = 'Sumwith/swedish-grammaticality'
$DatasetId = 'Sumwith/swedish-grammaticality-data'
$GitHubRepo = 'Krishna-Sumwith/swedish-grammaticality'
$GitHubUrl = "https://github.com/$GitHubRepo"
$SourceFiles = @(
    '.gitignore', 'README.md', 'PUBLISH.md', 'release.ps1', 'requirements.txt',
    'prepare_data.py', 'train.py', 'predict.py', 'evaluate_local.py', 'evaluate_aggregation.py',
    'HF_MODEL_CARD.md', 'HF_DATASET_CARD.md', 'paper.md',
    'data/severity.jsonl', 'data/smoke.jsonl', 'output/pdf/swedish-grammaticality-scoring.pdf'
)
$DatasetFiles = @('train.jsonl', 'dev.jsonl', 'test.jsonl', 'train_sample_ids.txt')
$ModelFiles = @('config.json', 'model.safetensors', 'tokenizer_config.json', 'tokenizer.json', 'training.json', 'LICENSE')

function Test-Login {
    param([string]$Executable, [string[]]$Arguments)
    try {
        & $Executable @Arguments *> $null
        return $LASTEXITCODE -eq 0
    } catch {
        return $false
    }
}

function Invoke-Checked {
    param([string]$Executable)
    & $Executable @args
    if ($LASTEXITCODE -ne 0) { throw "$Executable exited with code $LASTEXITCODE." }
}

function Install-ReleaseEnvironment {
    if (!(Test-Path .venv/Scripts/python.exe)) { Invoke-Checked python -m venv .venv }
    Invoke-Checked .venv/Scripts/python.exe -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu --no-deps
    Invoke-Checked .venv/Scripts/python.exe -m pip install -r requirements.txt
    Invoke-Checked .venv/Scripts/python.exe -m pip check
}

Push-Location $PSScriptRoot
try {
    $required = $SourceFiles + @($DatasetFiles | ForEach-Object { "data/prepared/$_" }) +
        @($ModelFiles | ForEach-Object { "runs/submission/$_" })
    foreach ($file in $required) {
        if (!(Test-Path -LiteralPath $file -PathType Leaf) -or (Get-Item -LiteralPath $file).Length -eq 0) {
            throw "Required file is missing or empty: $file"
        }
    }
    Invoke-Checked python -c 'import sys; assert sys.version_info[:2] == (3, 12)'
    $training = Get-Content runs/submission/training.json -Raw | ConvertFrom-Json
    $dataHash = (Get-FileHash data/prepared/train.jsonl -Algorithm SHA256).Hash.ToLowerInvariant()
    if ($training.training_file_sha256 -ne $dataHash -or $training.arguments.target -ne 'binary') {
        throw 'The selected checkpoint and prepared training data do not match the audited release.'
    }
    Write-Host "Local artifacts verified. Targets: $DatasetId, $ModelId, $GitHubRepo"
    $gitAvailable = [bool](Get-Command git -ErrorAction SilentlyContinue)
    $Gh = (Get-Command gh.exe -ErrorAction SilentlyContinue).Source
    if (!$Gh) {
        $installedGh = Join-Path $env:ProgramFiles 'GitHub CLI/gh.exe'
        if (Test-Path -LiteralPath $installedGh -PathType Leaf) { $Gh = $installedGh }
    }
    if (!$gitAvailable) { Write-Warning 'Install Git before publishing.' }
    if (!$Gh) { Write-Warning 'Install GitHub CLI before publishing: winget install --id GitHub.cli -e' }
    if (!$Publish) { return }
    if (!$gitAvailable -or !$Gh) { throw 'Publishing requires Git and GitHub CLI.' }

    $env:HF_HUB_OFFLINE = '0'
    $env:TRANSFORMERS_OFFLINE = '0'
    Install-ReleaseEnvironment
    $ReleasePy = './.venv/Scripts/python.exe'
    $Hf = './.venv/Scripts/hf.exe'
    if (!(Test-Login -Executable $Hf -Arguments @('auth', 'whoami'))) { Invoke-Checked $Hf auth login }
    if (!(Test-Login -Executable $Gh -Arguments @('auth', 'status', '--hostname', 'github.com'))) {
        Invoke-Checked $Gh auth login --hostname github.com --git-protocol https
    }
    Invoke-Checked $Gh auth setup-git --hostname github.com

    if (!(Test-Path .git)) { Invoke-Checked git init -b main }
    $originExists = (Invoke-Checked git remote) -contains 'origin'
    if ($originExists) {
        $origin = (Invoke-Checked git remote get-url origin).Trim().TrimEnd('/')
        if ($origin -notin @($GitHubUrl, "$GitHubUrl.git", "git@github.com:$GitHubRepo.git")) {
            throw "Origin points to $origin. Expected $GitHubUrl."
        }
    }
    $tracked = @(Invoke-Checked git ls-files)
    $previousCards = @('hub/model-card.md', 'hub/dataset-card.md')
    $unexpected = @($tracked | Where-Object { $_ -notin $SourceFiles -and $_ -notin $previousCards })
    if ($unexpected.Count -gt 0) { throw "Review unexpected tracked files before publishing: $($unexpected -join ', ')" }
    if (!(Test-Login -Executable 'git' -Arguments @('config', '--get', 'user.name')) -or
        !(Test-Login -Executable 'git' -Arguments @('config', '--get', 'user.email'))) {
        throw 'Set Git user.name and user.email before publishing.'
    }

    Copy-Item HF_DATASET_CARD.md data/prepared/README.md
    Copy-Item HF_MODEL_CARD.md runs/submission/README.md
    $datasetIncludes = @((@('README.md') + $DatasetFiles) | ForEach-Object { '--include'; $_ })
    $modelIncludes = @((@('README.md') + $ModelFiles) | ForEach-Object { '--include'; $_ })
    Invoke-Checked $Hf upload $DatasetId data/prepared . --repo-type dataset --no-private @datasetIncludes
    Invoke-Checked $Hf upload $ModelId runs/submission . --repo-type model --no-private @modelIncludes
    $revision = (Invoke-Checked $ReleasePy -c 'import sys; from huggingface_hub import HfApi; api=HfApi(); api.dataset_info(sys.argv[1], token=False); print(api.model_info(sys.argv[2], token=False).sha)' $DatasetId $ModelId).Trim()
    if ($revision -notmatch '^[0-9a-f]{40}$') { throw "Expected a full model commit SHA. Got $revision" }
    $predictor = Get-Content predict.py -Raw -Encoding utf8
    foreach ($pair in @(@('MODEL_ID', $ModelId), @('REVISION', $revision))) {
        $pattern = "(?m)^$($pair[0]) = [^\r\n]*"
        if ([regex]::Matches($predictor, $pattern).Count -ne 1) { throw "Expected one $($pair[0]) assignment." }
        $predictor = [regex]::Replace($predictor, $pattern, "$($pair[0]) = '$($pair[1])'")
    }
    [IO.File]::WriteAllText((Resolve-Path predict.py).Path, $predictor)

    Invoke-Checked git add -- @SourceFiles
    foreach ($card in $previousCards) {
        if ($card -in $tracked -and !(Test-Path $card)) { Invoke-Checked git add -u -- $card }
    }
    if (Invoke-Checked git diff --cached --name-only) { Invoke-Checked git commit -m 'Prepare Swedish grammaticality scoring submission' }
    if (!(Test-Login -Executable $Gh -Arguments @('repo', 'view', $GitHubRepo))) {
        Invoke-Checked $Gh repo create $GitHubRepo --public
    }
    if ((Invoke-Checked $Gh repo view $GitHubRepo --json visibility --jq .visibility) -ne 'PUBLIC') {
        throw "The GitHub repository must be public: $GitHubUrl"
    }
    if (!$originExists) { Invoke-Checked git remote add origin "$GitHubUrl.git" }
    Invoke-Checked git push -u origin HEAD:main

    $CleanDir = Join-Path (Get-Location) ('.cache/release-check-' + [guid]::NewGuid().ToString('N'))
    New-Item -ItemType Directory -Force .cache | Out-Null
    Invoke-Checked git clone --branch main "$GitHubUrl.git" $CleanDir
    Push-Location $CleanDir
    try {
        Install-ReleaseEnvironment
        Remove-Item Env:SWEDISH_GRAMMAR_MODEL, Env:SWEDISH_GRAMMAR_REVISION -ErrorAction SilentlyContinue
        $env:HF_HOME = Join-Path $CleanDir 'hf-cache'
        $env:HF_HUB_CACHE = Join-Path $env:HF_HOME 'hub'
        $env:HF_HUB_DISABLE_IMPLICIT_TOKEN = '1'
        Invoke-Checked .venv/Scripts/python.exe predict.py --input data/smoke.jsonl --output scores.jsonl
        @'
import json
import math
from pathlib import Path

def read(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines()]

inputs, scores = read("data/smoke.jsonl"), read("scores.jsonl")
for row, result in zip(inputs, scores, strict=True):
    assert set(result) == {"id", "score"}
    assert result["id"] == row["id"]
    assert type(result["score"]) is float and math.isfinite(result["score"])
    assert 0 <= result["score"] <= 1
print(f"Verified {len(scores)} scores from the pinned public model.")
'@ | & .venv/Scripts/python.exe -
        if ($LASTEXITCODE -ne 0) { throw 'The clean-room score check failed.' }
    } finally {
        Pop-Location
    }
    Write-Host "GitHub: $GitHubUrl"
    Write-Host "Model: $ModelId @ $revision"
    Write-Host "Dataset: $DatasetId"
    Write-Host 'Attach output/pdf/swedish-grammaticality-scoring.pdf to your submission email.'
} finally {
    Pop-Location
}
