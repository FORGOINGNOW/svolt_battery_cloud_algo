param([Parameter(Mandatory)][string]$Bin)
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
$dir = "$env:LOCALAPPDATA\BatteryCloudAlgo"
New-Item -ItemType Directory -Force $dir | Out-Null
$config = "$dir\server.cnf"
$data = "$PSScriptRoot\.local\mysql"
if (Get-NetTCPConnection -LocalPort 13306 -State Listen -ErrorAction SilentlyContinue) {
    throw "Port 13306 is already in use. Check the running instance."
}
if (!(Test-Path $config)) {
    if (Test-Path $data) { throw "Existing data found. Restore server configuration first." }
    New-Item -ItemType Directory -Path $data -Force | Out-Null
    New-Item -ItemType Junction -Path "$dir\storage" -Target $data | Out-Null
}
if (!(Test-Path "$dir\storage") -or (Get-Item "$dir\storage").Target -ne $data) {
    throw "Storage junction does not point to this project. Check drive and project path."
}
if (!(Test-Path $config)) {
    $secret = [guid]::NewGuid().ToString('N')
    Set-Content "$dir\password" $secret -Encoding ascii
    Set-Content "$dir\init.sql" "ALTER USER 'root'@'localhost' IDENTIFIED BY '$secret';" -Encoding ascii
    @"
[mysqld]
datadir=$($dir.Replace('\','/'))/storage
port=13306
bind-address=127.0.0.1
mysqlx=OFF
skip-log-bin
local-infile=1
innodb-buffer-pool-size=768M
innodb-log-file-size=512M
"@ | Set-Content $config -Encoding utf8NoBOM
}
$exe = Join-Path $Bin mysqld.exe
$argsList = @("--defaults-file=`"$config`"")
if (!(Test-Path "$dir\storage\mysql")) {
    & $exe "--defaults-file=$config" --initialize-insecure --console
    if ($LASTEXITCODE) { throw "MySQL initialization failed" }
}
if (Test-Path "$dir\init.sql") { $argsList += "--init-file=`"$dir\init.sql`"" }
Start-Process $exe -ArgumentList $argsList -WindowStyle Hidden
