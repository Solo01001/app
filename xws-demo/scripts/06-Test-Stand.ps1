<#
.SYNOPSIS
  Перевірка готовності. Нічого не змінює. Код виходу 1, якщо є помилки.
#>
#Requires -Version 5.1
[CmdletBinding()]
param([Parameter(Mandatory)][ValidateSet('DC', 'XWS')][string]$Role)
$ErrorActionPreference = 'Stop'
$cfg = Import-PowerShellDataFile "$PSScriptRoot/../config/stand.psd1"
$script:failed = 0
function Test-Condition([string]$Name, [scriptblock]$Check) {
    try { $ok = [bool](& $Check); $why = '' } catch { $ok = $false; $why = " ($($_.Exception.Message))" }
    if (-not $ok) { $script:failed++ }
    Write-Host ('[{0}] {1}{2}' -f $(if ($ok) { ' OK ' } else { 'FAIL' }), $Name, $why)
}
function Test-Port([string]$Server, [int]$Port) {
    (Test-NetConnection $Server -Port $Port -WarningAction SilentlyContinue).TcpTestSucceeded
}
$dcFqdn = "$($cfg.DC.Name).$($cfg.DomainName)"

if ($Role -eq 'DC') {
    Import-Module ActiveDirectory
    $users = @(Import-Csv "$PSScriptRoot/../config/users.csv" -Encoding UTF8)
    $rootDn = "OU=$($cfg.RootOU),$((Get-ADDomain).DistinguishedName)"
    foreach ($s in 'NTDS', 'DNS', 'Netlogon', 'Kdc') { Test-Condition "Служба $s" { (Get-Service $s).Status -eq 'Running' } }
    Test-Condition 'SRV-запис домену' { Resolve-DnsName "_ldap._tcp.dc._msdcs.$($cfg.DomainName)" -Type SRV }
    Test-Condition 'Зовнішні імена через forwarder' { Resolve-DnsName 'www.xerox.com' }
    foreach ($d in $cfg.Departments) {
        $want = @($users | Where-Object OU -eq $d.OU).Count
        $dn = "OU=$($d.OU),$rootDn"
        Test-Condition "$($d.OU): $want активних користувачів із mail, PIN, department" {
            @(Get-ADUser -Filter 'Enabled -eq $true' -SearchBase $dn -Properties mail, employeeID, department |
                Where-Object { $_.mail -and $_.employeeID -and $_.department }).Count -eq $want
        }
        Test-Condition "$($d.Group): $want учасників" { @(Get-ADGroupMember $d.Group).Count -eq $want }
    }
    Test-Condition "Обліковий запис $($cfg.LdapAccount)" { (Get-ADUser $cfg.LdapAccount).Enabled }
} else {
    Test-Condition 'Довіра з доменом' { Test-ComputerSecureChannel }
    foreach ($p in 53, 88, 389) { Test-Condition "${dcFqdn}:$p" { Test-Port $dcFqdn $p } }
    Test-Condition "DNS-псевдонім $($cfg.XWS.Alias)" { Resolve-DnsName "$($cfg.XWS.Alias).$($cfg.DomainName)" }
    Test-Condition 'Сервер ліцензій Xerox (потрібен лише для онлайн-активації)' { Test-Port 'gateway.websrvs.xerox.com' 8443 }
    Test-Condition 'Диспетчер друку' { (Get-Service Spooler).Status -eq 'Running' }
    $svc = @(Get-Service | Where-Object { $_.DisplayName -match 'Xerox' -and $_.StartType -eq 'Automatic' })
    Test-Condition "Служби Xerox працюють ($($svc.Count))" { $svc.Count -and -not ($svc | Where-Object Status -ne 'Running') }
    Test-Condition 'Вебпортал XWS, порт 443' { Test-Port "$($cfg.XWS.Name).$($cfg.DomainName)" 443 }
}
if ($cfg.Printer.IP) {
    foreach ($p in 443, 9100) { Test-Condition "Принтер $($cfg.Printer.IP):$p" { Test-Port $cfg.Printer.IP $p } }
} else { Write-Host '[ -- ] Принтер ще не вказано в config/stand.psd1' }
if ($script:failed) { Write-Host "Помилок: $script:failed"; exit 1 }
Write-Host 'Усі перевірки пройдено.'
