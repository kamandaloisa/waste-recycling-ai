param(
    [int]$PerClass = 50,
    [int]$DelayMilliseconds = 200
)

$ErrorActionPreference = "Continue"
$DatasetDir = Join-Path $PSScriptRoot "dataset"
$CommonsApi = "https://commons.wikimedia.org/w/api.php"
$Extensions = @(".jpg", ".jpeg", ".png", ".webp")
$BadWords = @("diagram", "icon", "logo", "map", "chart", "svg", "symbol")

$Classes = [ordered]@{
    "Plastik" = @(
        "plastic bottle waste",
        "plastic bag waste",
        "plastic cup trash",
        "plastic packaging waste",
        "discarded plastic bottle"
    )
    "Kertas" = @(
        "waste paper",
        "old newspaper",
        "paper recycling",
        "discarded paper",
        "paper trash"
    )
    "Kardus" = @(
        "cardboard waste",
        "cardboard box recycling",
        "discarded cardboard",
        "corrugated cardboard waste",
        "cardboard trash"
    )
    "Kaleng_Logam" = @(
        "aluminium can waste",
        "tin can waste",
        "metal cans recycling",
        "discarded cans",
        "scrap metal waste"
    )
    "Kaca" = @(
        "glass bottle waste",
        "glass recycling",
        "discarded glass bottle",
        "broken glass waste",
        "glass jar waste"
    )
    "Organik" = @(
        "food waste",
        "fruit peel waste",
        "vegetable waste",
        "organic waste",
        "compost food scraps"
    )
}

function Get-Slug {
    param([string]$Text)
    $slug = $Text.ToLowerInvariant() -replace "[^a-z0-9]+", "_"
    return $slug.Trim("_")
}

function Get-ImageCount {
    param([string]$Folder)
    if (-not (Test-Path -LiteralPath $Folder)) {
        return 0
    }
    return @(Get-ChildItem -LiteralPath $Folder -File | Where-Object {
        $Extensions -contains $_.Extension.ToLowerInvariant()
    }).Count
}

function Test-UsablePage {
    param($Page)
    $title = [System.Uri]::UnescapeDataString([string]$Page.title).ToLowerInvariant()
    foreach ($word in $BadWords) {
        if ($title.Contains($word)) {
            return $false
        }
    }

    $info = @($Page.imageinfo)[0]
    if (-not $info) {
        return $false
    }

    $mime = [string]$info.mime
    $width = [int]$info.width
    $height = [int]$info.height
    return $mime.StartsWith("image/") -and $width -ge 250 -and $height -ge 250
}

function Search-Commons {
    param([string]$Query)
    $encoded = [System.Uri]::EscapeDataString("filetype:bitmap $Query")
    $url = $CommonsApi + "?action=query&format=json&generator=search&gsrsearch=" + $encoded + "&gsrnamespace=6&gsrlimit=50&prop=imageinfo&iiprop=url%7Cmime%7Csize&iiurlwidth=900&origin=*"
    $response = Invoke-RestMethod -Uri $url -Headers @{ "User-Agent" = "Codex waste recycling student project" } -TimeoutSec 30
    if ($response.query.pages) {
        return @($response.query.pages.PSObject.Properties.Value)
    }
    return @()
}

New-Item -ItemType Directory -Force -Path $DatasetDir | Out-Null
$Report = [ordered]@{}

foreach ($className in $Classes.Keys) {
    $folder = Join-Path $DatasetDir $className
    New-Item -ItemType Directory -Force -Path $folder | Out-Null
    $saved = Get-ImageCount -Folder $folder
    $seen = @{}
    $prefix = Get-Slug -Text $className

    Write-Host ""
    Write-Host "[$className] existing=$saved, target=$PerClass"

    foreach ($query in $Classes[$className]) {
        if ($saved -ge $PerClass) {
            break
        }

        Write-Host "  search: $query"
        try {
            $pages = Search-Commons -Query $query
        }
        catch {
            Write-Host "  search failed: $($_.Exception.Message)"
            continue
        }

        foreach ($page in $pages) {
            if ($saved -ge $PerClass) {
                break
            }
            if ($seen.ContainsKey($page.title)) {
                continue
            }
            if (-not (Test-UsablePage -Page $page)) {
                continue
            }

            $seen[$page.title] = $true
            $info = @($page.imageinfo)[0]
            $imageUrl = if ($info.thumburl) { $info.thumburl } else { $info.url }
            $extension = [System.IO.Path]::GetExtension([string]$page.title).ToLowerInvariant()
            if (-not ($Extensions -contains $extension)) {
                $extension = ".jpg"
            }
            $hashText = "$($page.title)|$imageUrl"
            $sha = [System.Security.Cryptography.SHA1]::Create()
            $hashBytes = $sha.ComputeHash([System.Text.Encoding]::UTF8.GetBytes($hashText))
            $hash = -join ($hashBytes[0..4] | ForEach-Object { $_.ToString("x2") })
            $target = Join-Path $folder ("{0}_{1:000}_{2}{3}" -f $prefix, ($saved + 1), $hash, $extension)

            try {
                Invoke-WebRequest -Uri $imageUrl -OutFile $target -UseBasicParsing -Headers @{ "User-Agent" = "Codex waste recycling student project" } -TimeoutSec 45
                if ((Get-Item -LiteralPath $target).Length -lt 10000) {
                    Remove-Item -LiteralPath $target -Force
                    continue
                }
                $saved += 1
                Write-Host "    saved $(Split-Path -Leaf $target)"
                Start-Sleep -Milliseconds $DelayMilliseconds
            }
            catch {
                Write-Host "    skip $($page.title): $($_.Exception.Message)"
                if (Test-Path -LiteralPath $target) {
                    Remove-Item -LiteralPath $target -Force
                }
            }
        }
    }

    $Report[$className] = [ordered]@{
        target = $PerClass
        count = Get-ImageCount -Folder $folder
        queries = $Classes[$className]
    }
}

$ReportPath = Join-Path $DatasetDir "download_report.json"
$Report | ConvertTo-Json -Depth 5 | Set-Content -LiteralPath $ReportPath -Encoding UTF8
Write-Host ""
Write-Host "Report: $ReportPath"
