# The locked UnitySensors package includes an editor assembly in player builds.
# Keep the adjustment and Unity's import cache in a dedicated build project.
[CmdletBinding()]
param([switch]$A3CTest)
$ErrorActionPreference = 'Stop'
$cache = if ($A3CTest) { 'Library/WorksiteA3CTestProject' } else { 'Library/WorksitePlayerProject' }
$root = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot $cache))
$marker = Join-Path $root '.worksite-build-cache'
if (Test-Path -LiteralPath $root) {
    if (!(Test-Path -LiteralPath $marker -PathType Leaf)) { throw "Unexpected build cache at $root" }
} else {
    [void][IO.Directory]::CreateDirectory($root)
    [IO.File]::WriteAllText($marker, 'Worksite PPO private build project')
}
function Sync-Inputs([string]$Source, [string]$Destination) {
    $dest = [IO.Path]::GetFullPath($Destination)
    if (!$dest.StartsWith($root + [IO.Path]::DirectorySeparatorChar, [StringComparison]::OrdinalIgnoreCase)) {
        throw "Invalid build destination: $dest"
    }
    [void][IO.Directory]::CreateDirectory($dest)
    # Only regular files inside this generated copy can be stale after a rename.
    $known = [Collections.Generic.HashSet[string]]::new([StringComparer]::OrdinalIgnoreCase)
    $sourceDir = (Get-Item -LiteralPath $Source).FullName
    foreach ($file in [IO.Directory]::EnumerateFiles($sourceDir, '*', [IO.SearchOption]::AllDirectories)) {
        $rel = $file.Substring($sourceDir.Length + 1)
        [void]$known.Add($rel)
        $target = Join-Path $dest $rel
        $before = [IO.FileInfo]::new($file)
        $after = [IO.FileInfo]::new($target)
        if (!$after.Exists -or $after.Length -ne $before.Length -or $after.LastWriteTimeUtc -ne $before.LastWriteTimeUtc) {
            [void][IO.Directory]::CreateDirectory($after.DirectoryName)
            if ($after.Exists -and $after.IsReadOnly) { $after.IsReadOnly = $false }
            [IO.File]::Copy($file, $target, $true)
        }
    }
    foreach ($file in [IO.Directory]::EnumerateFiles($dest, '*', [IO.SearchOption]::AllDirectories)) {
        if (!$known.Contains($file.Substring($dest.Length + 1))) { Remove-Item -LiteralPath $file -Force }
    }
}
$resolution = Join-Path $PSScriptRoot 'Library/PackageManager/projectResolution.json'
if (!(Test-Path -LiteralPath $resolution)) { throw 'Open the project in Unity once to resolve the project packages before building.' }
$packages = (Get-Content -LiteralPath $resolution -Raw -Encoding UTF8 | ConvertFrom-Json).outputs.PSObject.Properties.Value
$privatePackages = Join-Path $root 'Packages'
[void][IO.Directory]::CreateDirectory($privatePackages)
$manifest = Get-Content -LiteralPath (Join-Path $PSScriptRoot 'Packages/manifest.json') -Raw -Encoding UTF8 | ConvertFrom-Json
$sensor = $packages | Where-Object name -eq 'com.frj.unity-sensors' | Select-Object -First 1
if (!$sensor) { throw 'The resolved UnitySensors package is missing. Open this project in Unity to import it.' }
$privateSensor = Join-Path $privatePackages $sensor.name
Sync-Inputs $sensor.resolvedPath $privateSensor
$asmdef = Join-Path $privateSensor 'Editor/UnitySensorsEditor.asmdef'
$definition = Get-Content -LiteralPath $asmdef -Raw -Encoding UTF8 | ConvertFrom-Json
$definition.includePlatforms = @('Editor')
[IO.File]::SetAttributes($asmdef, [IO.FileAttributes]::Normal)
[IO.File]::WriteAllText($asmdef, ($definition | ConvertTo-Json -Depth 10), [Text.UTF8Encoding]::new($false))
# Use the exact dependency copies resolved by the main project, including transitive git packages.
foreach ($pkg in $packages) {
    if ($pkg.name -eq $sensor.name) {
        $manifest.dependencies.PSObject.Properties.Remove($sensor.name)
    } elseif ($pkg.name -notlike 'com.unity.modules.*' -and $pkg.resolvedPath) {
        $path = $pkg.resolvedPath.Replace('\','/')
        if (!(Test-Path -LiteralPath (Join-Path $path 'package.json'))) { throw "Resolved package missing: $path" }
        $manifest.dependencies | Add-Member -NotePropertyName $pkg.name -NotePropertyValue ("file:" + $path) -Force
    }
}
[IO.File]::WriteAllText((Join-Path $privatePackages 'manifest.json'), ($manifest | ConvertTo-Json -Depth 15), [Text.UTF8Encoding]::new($false))
Sync-Inputs (Join-Path $PSScriptRoot 'Assets') (Join-Path $root 'Assets')
Sync-Inputs (Join-Path $PSScriptRoot 'ProjectSettings') (Join-Path $root 'ProjectSettings')
Write-Output $root
