# Export every slide of the deck to PNG with PowerPoint (for checking the layout).
# Usage: powershell -File render.ps1 <output folder> [slide numbers, comma separated]
param([string]$Out, [string]$Only = "")
$src = if ($env:DECK_OUT) { $env:DECK_OUT } else { Join-Path $PSScriptRoot "anime_face_generation_presentation.pptx" }
New-Item -ItemType Directory -Force $Out | Out-Null
$want = @(); if ($Only) { $want = $Only.Split(",") | ForEach-Object { [int]$_ } }
$app = New-Object -ComObject PowerPoint.Application
$p = $app.Presentations.Open($src, $true, $false, $false)
foreach ($s in $p.Slides) {
    if ($want.Count -eq 0 -or $want -contains $s.SlideIndex) {
        $s.Export((Join-Path $Out ("s{0:D2}.png" -f $s.SlideIndex)), "PNG", 1600, 900)
    }
}
$p.Close()
# only quit PowerPoint if nothing else is open in it (do not close the user's own windows)
if ($app.Presentations.Count -eq 0) { $app.Quit() }
