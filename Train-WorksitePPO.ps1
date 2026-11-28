[CmdletBinding()]
param(
    [ValidateSet('drive','pivot','move','scoop','dump')] [string]$Stage = 'drive',
    [ValidateRange(1, 2147483647)] [int]$Episodes = 10000,
    [ValidateRange(1, 64)] [int]$Workers = 4,
    [ValidateRange(1, 512)] [int]$BatchSize = 16,
    [ValidateRange(1, 3600)] [int]$EpisodeSeconds = 60,
    [ValidateRange(1, 100)] [int]$TimeScale = 100,
    [int]$Seed = 42,
    [ValidateRange(1, 1000000)] [int]$EvalEvery = 200,
    [ValidateSet(100)] [int]$EvalEpisodes = 100,
    [switch]$AutoAdvance,
    [string]$ResumeFrom, [string]$Drive, [string]$Pivot, [string]$Scoop,
    [switch]$BuildOnly, [switch]$Rebuild,
    [string]$UnityPath,
    [string]$PlayerPath,
    [ValidateRange(1, 5)] [int]$Phase
)
$ErrorActionPreference = 'Stop'
$stagePhases = @{ drive=2; pivot=3; move=1; scoop=5; dump=2 }
if ($Phase -gt $stagePhases[$Stage]) { throw "Stage $Stage has $($stagePhases[$Stage]) phases." }
if ($Phase -and $AutoAdvance) { throw 'Use -Phase to train one numbered step, or -AutoAdvance to follow the curriculum.' }
$customPlayer = [bool]$PlayerPath
if (!$PlayerPath) { $PlayerPath = Join-Path $PSScriptRoot 'Builds/WorksitePPO/WorksitePpoPlayer.exe' }
if ([Console]::IsOutputRedirected) { [Console]::OutputEncoding = [Text.UTF8Encoding]::new($false) }

function Resolve-Checkpoint([string]$Path) {
    if (!$Path) { return '' }
    if (!(Test-Path -LiteralPath $Path -PathType Leaf)) { throw "Checkpoint missing: $Path" }
    return (Get-Item -LiteralPath $Path).FullName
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
# An older player would train with different map, observation and action semantics.
$buildId = 'worksite-v3-158x27-200ms-pivot-rear-contact-turn-v2-scoop-r6'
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
$configPath = Join-Path $logs "worksite-config-$id.json"
[IO.File]::WriteAllText($configPath, ($config | ConvertTo-Json), [Text.UTF8Encoding]::new($false))
$trainLog = Join-Path $logs "worksite-train-$id.log"
$selection = if ($Phase) { "step $(@{drive='1';pivot='2';move='3';scoop='4A';dump='4B'}[$Stage])-$Phase" } else { 'curriculum' }
Write-Host "Worksite v3 | Stage $Stage | $selection | per-policy target $Episodes | workers $Workers | batch $BatchSize | time scale $TimeScale | auto advance $($AutoAdvance.IsPresent)"
Write-Host "Log: $trainLog"
Run-Unity $PlayerPath @('-batchmode','-nographics','-worksiteTrain',$configPath) $trainLog
