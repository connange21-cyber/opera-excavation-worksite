[CmdletBinding()]
param(
    [ValidateSet('drive','pivot','move','scoop','dump')] [string]$Stage = 'drive',
    [ValidateRange(1, 2147483647)] [int]$Episodes = 10000,
    [ValidateRange(1, 64)] [int]$Workers = 4,
    [ValidateRange(1, 512)] [int]$BatchSize = 16,
    [ValidateRange(1, 3600)] [int]$EpisodeSeconds = 60,
    [ValidateRange(1, 100)] [int]$TimeScale = 100,
    [int]$Seed = 42,
    [ValidateRange(0, 1000000)] [int]$EvalEvery = 200,
    [ValidateSet(100)] [int]$EvalEpisodes = 100,
    [switch]$AutoAdvance,
    [string]$ResumeFrom, [string]$Drive, [string]$Pivot, [string]$Scoop,
    [switch]$BuildOnly, [switch]$Rebuild,
    [string]$UnityPath,
    [string]$PlayerPath,
    [ValidateRange(1, 6)] [int]$Phase,
    [switch]$Fee,
    [ValidateRange(1, 2147483647)] [int]$AdditionalEpisodes,
    [ValidateRange(1, 2147483647)] [int]$SaveEvery = 100,
    [string]$FeeSettings
)
$ErrorActionPreference = 'Stop'
# A notebook kernel can inherit the PowerShell 7 module search path while
# launching Windows PowerShell. Import this shell's built-in hashing cmdlet.
Import-Module (Join-Path $PSHOME 'Modules/Microsoft.PowerShell.Utility/Microsoft.PowerShell.Utility.psd1')
if ($Fee) {
    if (!$PSBoundParameters.ContainsKey('Stage')) { $Stage = 'scoop' }
    if (!$PSBoundParameters.ContainsKey('Phase')) { $Phase = if ($Stage -eq 'dump') { 1 } else { 5 } }
    if (!$PSBoundParameters.ContainsKey('EvalEvery')) { $EvalEvery = 0 }
    $supported = ($Stage -eq 'scoop' -and $Phase -in 5,6) -or ($Stage -eq 'dump' -and $Phase -eq 1)
    if (!$supported -or $AutoAdvance) {
        throw 'Unity FEE training is available for scoop 4A-5 and 4A-6, and dump 4B-1.'
    }
    if (!$BuildOnly) {
        if (!$AdditionalEpisodes -or $PSBoundParameters.ContainsKey('Episodes')) { throw 'Use -AdditionalEpisodes <count> for Unity FEE training.' }
        if ($Stage -eq 'scoop' -and !$ResumeFrom) { throw 'Specify -ResumeFrom <FEE scoop policy.bin>.' }
        if ($Stage -eq 'dump' -and !$ResumeFrom -and !$Scoop) { throw 'For a new 4B-1 policy, specify -Scoop <FEE scoop policy.bin>.' }
    }
} elseif (!$EvalEvery -or $AdditionalEpisodes -or $FeeSettings -or $PSBoundParameters.ContainsKey('SaveEvery')) {
    throw 'AdditionalEpisodes, FeeSettings, SaveEvery and EvalEvery=0 require -Fee.'
}
$stagePhases = @{ drive=2; pivot=3; move=1; scoop=5; dump=2 }
if ($Fee -and $Stage -eq 'scoop') { $stagePhases.scoop = 6 }
if ($Phase -gt $stagePhases[$Stage]) { throw "Stage $Stage has $($stagePhases[$Stage]) phases." }
if ($Phase -and $AutoAdvance) { throw 'Use -Phase to train one numbered step, or -AutoAdvance to follow the curriculum.' }
$customPlayer = [bool]$PlayerPath
if (!$PlayerPath) {
    $buildFolder = if ($Fee -and $Phase -eq 6) { 'Builds/WorksiteFEE/scoop-deliver' }
        elseif ($Fee) { 'Builds/WorksiteFEE/vt-6-11' }
        else { 'Builds/WorksitePPO' }
    $PlayerPath = Join-Path (Join-Path $PSScriptRoot $buildFolder) 'WorksitePpoPlayer.exe'
}
if ([Console]::IsOutputRedirected) { [Console]::OutputEncoding = [Text.UTF8Encoding]::new($false) }

function Resolve-Checkpoint([string]$Path) {
    if (!$Path) { return '' }
    if (!(Test-Path -LiteralPath $Path -PathType Leaf)) { throw "Checkpoint missing: $Path" }
    return (Get-Item -LiteralPath $Path).FullName
}

function Confirm-FeeCheckpoint([string]$Path, [string]$Skill) {
    # Check the format before the Unity build. The player validates the full model.
    $magic = @{ scoop = 0x46574543; dump = 0x46574544 }[$Skill]
    $stream = [IO.File]::Open($Path, 'Open', 'Read', ([IO.FileShare]::ReadWrite -bor [IO.FileShare]::Delete))
    $reader = [IO.BinaryReader]::new($stream)
    try {
        if ($stream.Length -lt 24 -or $reader.ReadInt32() -ne $magic -or $reader.ReadInt32() -ne 165) {
            throw "Expected a ver5 FEE $Skill policy with 165 observations and 29 actions. $Path"
        }
        $stream.Position = 20
        if ($reader.ReadInt32() -ne 29) { throw "Expected 29 actions in the FEE $Skill policy. $Path" }
    } finally { $reader.Dispose() }
}

if ($Fee -and !$BuildOnly) {
    $ResumeFrom = Resolve-Checkpoint $ResumeFrom
    $Scoop = Resolve-Checkpoint $Scoop
    if ($ResumeFrom) { Confirm-FeeCheckpoint $ResumeFrom $Stage }
    if ($Scoop) { Confirm-FeeCheckpoint $Scoop 'scoop' }
    if ($FeeSettings) {
        $FeeSettings = (Get-Item -LiteralPath $FeeSettings -ErrorAction Stop).FullName
        if (!(Test-Path -LiteralPath $FeeSettings -PathType Leaf)) { throw "Expected a FEE settings JSON file: $FeeSettings" }
    }
}

# Unity writes to its log even on Windows builds with no console.
function Run-Unity([string]$Exe, [string[]]$Arguments, [string]$Log) {
    $quoted = foreach ($argument in ($Arguments + @('-logFile', $Log))) { '"' + $argument + '"' }
    $start = [Diagnostics.ProcessStartInfo]::new($Exe, ($quoted -join ' '))
    $start.WorkingDirectory = $PSScriptRoot
    $start.UseShellExecute = $false
    $start.CreateNoWindow = $true
    $process = [Diagnostics.Process]::Start($start)
    $reader = $null
    $pending = ''
    try {
        do {
            $exited = $process.WaitForExit(400)
            if (!$reader -and (Test-Path -LiteralPath $Log)) {
                $stream = [IO.File]::Open($Log, 'Open', 'Read', ([IO.FileShare]::ReadWrite -bor [IO.FileShare]::Delete))
                $reader = [IO.StreamReader]::new($stream)
            }
            if ($reader) {
                $lines = ($pending + $reader.ReadToEnd()) -split "`n"
                $pending = $lines[-1]
                for ($i = 0; $i -lt $lines.Length - 1; $i++) {
                    if ($lines[$i] -match '^WORKSITE\b') { Write-Host $lines[$i].TrimEnd() }
                }
            }
        } until ($exited)
        if ($process.ExitCode -ne 0) {
            if (Test-Path -LiteralPath $Log) { Get-Content -LiteralPath $Log -Tail 35 | Out-Host }
            throw "Exit code $($process.ExitCode). See $Log"
        }
    } finally {
        if ($reader) { $reader.Dispose() }
        if (!$process.HasExited) { $process.Kill() }
        $process.Dispose()
    }
}

$logs = [IO.Directory]::CreateDirectory((Join-Path $PSScriptRoot 'Logs')).FullName
$id = [Guid]::NewGuid().ToString('N')
$PlayerPath = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($PlayerPath)
# Workers use the machine, soil defaults and rewards embedded in the player.
$machineHash = (Get-FileHash -LiteralPath (Join-Path $PSScriptRoot 'Assets/Prefab/zx120.prefab')).Hash
$scoopHash = (Get-FileHash -LiteralPath (Join-Path $PSScriptRoot 'Assets/Scripts/Worksite/scoop/ScoopRewards.cs')).Hash
$buildId = if ($Fee) {
    $soilHash = (Get-FileHash -LiteralPath (Join-Path $PSScriptRoot 'Assets/Resources/WorksiteFEE/settings.json')).Hash
    # A cached player must use the same material sampler, worker and episode recorder as the project.
    $materialScripts = @('Worksite/WorksiteFeeSoil', 'Worksite/WorksiteFeeTerrain', 'ExcavationWorksite', 'BucketPivotArea', 'DigFillTrainingMap',
                         'WorksiteStageEpisode', 'WorksitePpoWorker', 'WorksiteRollout', 'WorksiteTrainer',
                         'Worksite/dump/DumpRewards', 'DigOnlyPpoPolicy')
    $materialHashes = foreach ($script in $materialScripts) {
        (Get-FileHash -LiteralPath (Join-Path $PSScriptRoot "Assets/Scripts/$script.cs")).Hash
    }
    "worksite-fee-165x29-4a5-4a6-4b1-$machineHash-$soilHash-$($materialHashes -join '-')-$scoopHash"
} else {
    "worksite-v4-158x27-200ms-drive-park-axis-r10-$machineHash-$scoopHash"
}
$stamp = "$PlayerPath.worksite-version"
$playerExists = Test-Path -LiteralPath $PlayerPath -PathType Leaf
$currentPlayer = $playerExists -and (Test-Path -LiteralPath $stamp -PathType Leaf) -and
    ([IO.File]::ReadAllText($stamp).Trim() -eq $buildId)
if ($customPlayer -and $playerExists -and !$currentPlayer -and !$Rebuild -and !$BuildOnly) {
    throw "Cannot verify this custom player for the current curriculum. Use -Rebuild or copy its matching .worksite-version file. $PlayerPath"
}
if ($Rebuild -or $BuildOnly -or !$currentPlayer) {
    if (!$UnityPath) {
        $version = (Select-String -LiteralPath (Join-Path $PSScriptRoot 'ProjectSettings/ProjectVersion.txt') -Pattern '^m_EditorVersion: (\S+)').Matches[0].Groups[1].Value
        $UnityPath = Join-Path $env:ProgramFiles "Unity/Hub/Editor/$version/Editor/Unity.exe"
    }
    if (!(Test-Path -LiteralPath $UnityPath -PathType Leaf)) { throw "Unity editor missing: $UnityPath" }
    $log = Join-Path $logs "worksite-build-$id.log"
    Write-Host "Building the Unity player in a private project copy. Log: $log"
    $buildLock = [IO.File]::Open((Join-Path $logs 'worksite-build.lock'), 'OpenOrCreate', 'Write', 'None')
    try {
        $buildProject = & (Join-Path $PSScriptRoot 'Prepare-WorksiteBuild.ps1')
        Run-Unity $UnityPath @('-batchmode','-nographics','-quit','-projectPath',$buildProject,'-executeMethod','WorksitePpoWorkerBuild.Build','-worksitePlayer',$PlayerPath) $log
        if (!(Test-Path -LiteralPath $PlayerPath -PathType Leaf)) { throw "Build did not produce $PlayerPath. See $log" }
        [IO.File]::WriteAllText($stamp, $buildId)
    } finally { $buildLock.Dispose() }
}
if ($BuildOnly) { Write-Host "Player: $PlayerPath"; return }

$config = [ordered]@{
    project = $PSScriptRoot; stage = $Stage.ToLowerInvariant(); phase = $Phase; episodes = $Episodes
    workers = $Workers; batchSize = $BatchSize; seconds = $EpisodeSeconds; timeScale = $TimeScale
    seed = $Seed; evalEvery = $EvalEvery; evalEpisodes = $EvalEpisodes; autoAdvance = $AutoAdvance.IsPresent
    resumeFrom = (Resolve-Checkpoint $ResumeFrom); drive = (Resolve-Checkpoint $Drive)
    pivot = (Resolve-Checkpoint $Pivot); scoop = (Resolve-Checkpoint $Scoop)
}
if ($Fee) {
    $config.fee = $true
    $config.additionalEpisodes = $AdditionalEpisodes
    $config.saveEvery = $SaveEvery
    $config.feeSettings = $FeeSettings
}
$configPath = Join-Path $logs "worksite-config-$id.json"
[IO.File]::WriteAllText($configPath, ($config | ConvertTo-Json), [Text.UTF8Encoding]::new($false))
$trainLog = Join-Path $logs "worksite-train-$id.log"
$selection = if ($Phase) { "step $(@{drive='1';pivot='2';move='3';scoop='4A';dump='4B'}[$Stage])-$Phase" } else { 'curriculum' }
if ($Fee) {
    Write-Host "Worksite FEE | Unity $selection | $AdditionalEpisodes additional training episodes | workers $Workers | batch $BatchSize | time scale $TimeScale"
    if ($ResumeFrom) { Write-Host "Source: $ResumeFrom" }
    if ($Scoop) { Write-Host "Frozen scoop: $Scoop" }
} else {
    Write-Host "Worksite v3 | Stage $Stage | $selection | per-policy target $Episodes | workers $Workers | batch $BatchSize | time scale $TimeScale | auto advance $($AutoAdvance.IsPresent)"
}
Write-Host "Log: $trainLog"
Run-Unity $PlayerPath @('-batchmode','-nographics','-worksiteTrain',$configPath) $trainLog
