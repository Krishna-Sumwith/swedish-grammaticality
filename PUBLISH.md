# Publish and verify the submission

Run the local checks first. The second command publishes the public Hugging Face and GitHub repositories, pins the model commit, and verifies prediction from a fresh clone.

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\release.ps1
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\release.ps1 -Publish
```

The script supports Windows PowerShell 5.1 and PowerShell 7. If GitHub CLI is missing, install it with `winget install --id GitHub.cli -e`. The script can find a default installation before the terminal refreshes PATH. If prompted, sign in as `Sumwith` on Hugging Face with a write token and as `Krishna-Sumwith` on GitHub. Git also needs your `user.name` and `user.email`.

After the fresh-clone check passes, send the printed repository details and the two-page PDF to Niclas Hertzberg.

The published prediction command uses the source code's 512-token inference default. The upload blocks copy the current `HF_MODEL_CARD.md` to the staged model folder as `README.md`. For a browser upload, use the current root-level card as the Hub model's `README.md`.

## Manual alternative

The manual blocks below use PowerShell 7 with Python 3.12, Git, and GitHub CLI installed. The GitHub block assumes a new repository.

## 1. Upload the data and model

```powershell
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $true
$HfOwner = 'Sumwith'
$GitHubOwner = 'Krishna-Sumwith'
$ModelId = "$HfOwner/swedish-grammaticality"
$DatasetId = "$HfOwner/swedish-grammaticality-data"
$GitHubRepo = "$GitHubOwner/swedish-grammaticality"

python -m venv .venv
$ReleasePy = '.\.venv\Scripts\python.exe'
$Hf = '.\.venv\Scripts\hf.exe'
& $ReleasePy -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu --no-deps
& $ReleasePy -m pip install -r requirements.txt
& $ReleasePy -m pip check
& $Hf auth login

Copy-Item HF_DATASET_CARD.md data/prepared/README.md
Copy-Item HF_MODEL_CARD.md runs/submission/README.md
& $Hf upload $DatasetId data/prepared . --repo-type dataset
& $Hf upload $ModelId runs/submission . --repo-type model
```

Both Hub repositories should be public so the evaluator can access them. Check the files and the rendered cards after upload. [Hugging Face upload reference](https://huggingface.co/docs/huggingface_hub/en/guides/cli#hf-upload)

## 2. Pin the uploaded checkpoint and push GitHub

```powershell
$Revision = (& $ReleasePy -c 'import sys; from huggingface_hub import model_info; print(model_info(sys.argv[1], token=False).sha)' $ModelId).Trim()
if ($Revision -notmatch '^[0-9a-f]{40}$') { throw "Expected a full model commit SHA. Got $Revision" }
$env:RELEASE_HF_MODEL = $ModelId
$env:RELEASE_HF_REVISION = $Revision
@'
import os
from pathlib import Path
import re

path = Path("predict.py")
source = path.read_text(encoding="utf-8")
for field, value in (("MODEL_ID", os.environ["RELEASE_HF_MODEL"]),
                     ("REVISION", os.environ["RELEASE_HF_REVISION"])):
    source, count = re.subn(rf"^{field} = .*?$", f"{field} = {value!r}", source, flags=re.M)
    if count != 1:
        raise RuntimeError(f"Expected one {field} assignment")
path.write_text(source, encoding="utf-8", newline="\n")
'@ | & $ReleasePy -
Select-String -Path predict.py -Pattern '^(MODEL_ID|REVISION) ='

if (!(Test-Path .git)) { git init -b main }
git add -- .gitignore README.md PUBLISH.md release.ps1 requirements.txt prepare_data.py train.py predict.py evaluate_local.py evaluate_aggregation.py HF_MODEL_CARD.md HF_DATASET_CARD.md paper.md data/severity.jsonl data/smoke.jsonl output/pdf/swedish-grammaticality-scoring.pdf
if (git ls-files -- hub) { git add -u -- hub }
git diff --cached --stat
git commit -m 'Prepare Swedish grammaticality scoring submission'
gh auth login
gh repo create $GitHubRepo --public --source . --remote origin --push
```

If this checkout already uses the intended GitHub repository as `origin`, use `git push -u origin HEAD` in place of `gh repo create`. [GitHub CLI repository reference](https://cli.github.com/manual/gh_repo_create)

## 3. Verify from a fresh clone

This uses a new virtual environment and an empty Hugging Face cache. The prediction command uses the two arguments the evaluator supplies.

```powershell
$CleanDir = Join-Path ([IO.Path]::GetTempPath()) ("swedish-grammar-" + [guid]::NewGuid().ToString("N"))
git clone "https://github.com/$GitHubRepo.git" $CleanDir
Push-Location $CleanDir
python -m venv .venv
$CleanPy = '.\.venv\Scripts\python.exe'
& $CleanPy -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu --no-deps
& $CleanPy -m pip install -r requirements.txt
& $CleanPy -m pip check

Remove-Item Env:SWEDISH_GRAMMAR_MODEL, Env:SWEDISH_GRAMMAR_REVISION, Env:HF_HUB_OFFLINE, Env:TRANSFORMERS_OFFLINE -ErrorAction SilentlyContinue
$env:HF_HOME = Join-Path $CleanDir 'hf-cache'
$env:HF_HUB_CACHE = Join-Path $env:HF_HOME 'hub'
$env:HF_HUB_DISABLE_IMPLICIT_TOKEN = '1'
& $CleanPy predict.py --input data/smoke.jsonl --output scores.jsonl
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
    assert type(result["score"]) is float and math.isfinite(result["score"]) and 0 <= result["score"] <= 1
print(f"Verified {len(scores)} scores from the pinned public model.")
'@ | & $CleanPy -
Pop-Location
```
