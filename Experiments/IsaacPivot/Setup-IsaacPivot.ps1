param([string]$BasePython, [string]$ShortVenvPath)
$ErrorActionPreference = 'Stop'
$root = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
$venv = Join-Path $root 'UserSettings\IsaacPivot\venv'
$python = Join-Path $venv 'Scripts\python.exe'
if (!(Test-Path -LiteralPath $python)) {
    if ($BasePython) { & $BasePython -m venv $venv }
    elseif (Get-Command uv -ErrorAction SilentlyContinue) { & uv venv --python 3.11 --seed $venv }
    else { & py -3.11 -m venv $venv }
    if ($LASTEXITCODE -ne 0) { throw 'Creating the Python 3.11 environment failed.' }
}
$longPaths = Get-ItemPropertyValue 'HKLM:\SYSTEM\CurrentControlSet\Control\FileSystem' -Name LongPathsEnabled -ErrorAction SilentlyContinue
if (!$longPaths) {
    # The Kit wheel has filenames 200+ characters long. Use a stable short path
    # to this same environment so that pip's relative Scripts paths work too.
    if (!$ShortVenvPath) {
        $sha = [System.Security.Cryptography.SHA256]::Create()
        try { $digest = $sha.ComputeHash([Text.Encoding]::UTF8.GetBytes($root.ToLowerInvariant())) }
        finally { $sha.Dispose() }
        $tag = [BitConverter]::ToString($digest,0,3).Replace('-','')
        $ShortVenvPath = Join-Path (Split-Path $root -Parent) "ip-$tag"
    }
    $aliasDir = Get-Item -LiteralPath $ShortVenvPath -ErrorAction SilentlyContinue
    if (!$aliasDir) {
        $aliasDir = New-Item -ItemType Junction -Path $ShortVenvPath -Target $venv
    }
    if ($aliasDir.LinkType -ne 'Junction' -or [string]$aliasDir.Target -ne $venv) {
        throw "Short path already belongs to another directory: $ShortVenvPath. Use -ShortVenvPath to select another path."
    }
    $python = Join-Path $ShortVenvPath 'Scripts\python.exe'
}
function Invoke-SetupPython {
    & $python @args
    if ($LASTEXITCODE -ne 0) { throw "Python setup failed (exit $LASTEXITCODE)." }
}
Invoke-SetupPython -c "import sys; assert sys.version_info[:2] == (3, 11), sys.version"
Invoke-SetupPython -m pip install --index-url https://pypi.org/simple 'setuptools==80.9.0' 'wheel==0.45.1'
# The flatdict 4.0.1 source package imports pkg_resources during its build.
Invoke-SetupPython -m pip install --index-url https://pypi.org/simple --no-build-isolation 'flatdict==4.0.1'
Invoke-SetupPython -m pip install --index-url https://download.pytorch.org/whl/cu128 'torch==2.7.0' 'torchvision==0.22.0'
Invoke-SetupPython -m pip install --index-url https://pypi.org/simple --extra-index-url https://pypi.nvidia.com 'isaaclab[isaacsim]==2.3.2' 'isaacsim[all,extscache]==5.1.0' 'torch==2.7.0' 'torchvision==0.22.0'
Invoke-SetupPython -c "from importlib.metadata import version; import torch; print('Isaac Lab', version('isaaclab'), 'Isaac Sim', version('isaacsim'), 'CUDA',torch.cuda.is_available()); assert torch.cuda.is_available()"
[IO.File]::WriteAllText((Join-Path $root 'UserSettings\IsaacPivot\runtime-python.txt'), $python)
