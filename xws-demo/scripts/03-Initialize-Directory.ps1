<#
.SYNOPSIS
  DNS-зони та записи, OU, групи, користувачі й обліковий запис для LDAP-імпорту.
.DESCRIPTION
  Приводить каталог до стану з config/. Повторний запуск безпечний: наявні об'єкти
  повертаються у вихідні OU та групи, паролі наявних користувачів не змінюються.
#>
#Requires -Version 5.1
#Requires -RunAsAdministrator
[CmdletBinding()]
param([SecureString]$UserPassword, [SecureString]$LdapPassword)
$ErrorActionPreference = 'Stop'
Import-Module ActiveDirectory, DnsServer
$cfg   = Import-PowerShellDataFile "$PSScriptRoot/../config/stand.psd1"
$users = @(Import-Csv "$PSScriptRoot/../config/users.csv" -Encoding UTF8)

# --- Перевірка вхідних даних до будь-яких змін
if ($users.Count -gt 20) { throw "У users.csv $($users.Count) користувачів, ліміт стенду 20." }
foreach ($field in 'Sam', 'Pin') {
    $dup = $users | Group-Object $field | Where-Object Count -gt 1
    if ($dup) { throw "Повтори в полі ${field}: $($dup.Name -join ', ')" }
}
$badOu = $users | Where-Object { $_.OU -notin $cfg.Departments.OU }
if ($badOu) { throw "Невідома OU у користувачів: $($badOu.Sam -join ', ')" }

$domainDn = (Get-ADDomain).DistinguishedName
if ((Get-ADDomain).DNSRoot -ne $cfg.DomainName) { throw "Очікувався домен $($cfg.DomainName)." }
$rootDn = "OU=$($cfg.RootOU),$domainDn"

# --- Час і DNS
w32tm /config /manualpeerlist:"$($cfg.NtpServer),0x8" /syncfromflags:manual /reliable:yes /update | Out-Null
Get-NetAdapter -Physical | Where-Object Status -eq 'Up' |
    Set-DnsClientServerAddress -ServerAddresses $cfg.DC.IP
Set-DnsServerForwarder -IPAddress $cfg.DnsForwarders

$o = $cfg.Subnet.Split('/')[0].Split('.')
$reverseZone = "$($o[2]).$($o[1]).$($o[0]).in-addr.arpa"
if ($cfg.PrefixLength -ne 24) {
    Write-Warning 'Зворотна зона створюється лише для маски /24, пропускаю.'
} elseif (-not (Get-DnsServerZone -Name $reverseZone -ErrorAction SilentlyContinue)) {
    Add-DnsServerPrimaryZone -NetworkId $cfg.Subnet -ReplicationScope Domain -DynamicUpdate Secure
}
function Set-HostRecord([string]$Name, [string]$IP) {
    $old = Get-DnsServerResourceRecord -ZoneName $cfg.DomainName -Name $Name -RRType A -ErrorAction SilentlyContinue
    if ($old -and "$($old.RecordData.IPv4Address)" -eq $IP) { return }
    if ($old) { Remove-DnsServerResourceRecord -ZoneName $cfg.DomainName -Name $Name -RRType A -Force }
    Add-DnsServerResourceRecordA -ZoneName $cfg.DomainName -Name $Name -IPv4Address $IP
}
if ($cfg.Printer.IP) { Set-HostRecord $cfg.Printer.Name $cfg.Printer.IP }
if (-not (Get-DnsServerResourceRecord -ZoneName $cfg.DomainName -Name $cfg.XWS.Alias -RRType CName -ErrorAction SilentlyContinue)) {
    Add-DnsServerResourceRecordCName -ZoneName $cfg.DomainName -Name $cfg.XWS.Alias `
        -HostNameAlias "$($cfg.XWS.Name).$($cfg.DomainName)."
}

# --- OU та групи
function Confirm-OU([string]$Name, [string]$Path, [string]$Description) {
    if (-not (Get-ADOrganizationalUnit -Filter "Name -eq '$Name'" -SearchBase $Path -SearchScope OneLevel)) {
        New-ADOrganizationalUnit -Name $Name -Path $Path -Description $Description -ProtectedFromAccidentalDeletion $false
    }
}
Confirm-OU $cfg.RootOU $domainDn 'Демонстраційний банк'
Confirm-OU 'Service' $rootDn 'Службові облікові записи (не імпортується в XWS)'
Confirm-OU 'Servers' $rootDn 'Сервери стенду'
foreach ($d in $cfg.Departments) {
    $ouDn = "OU=$($d.OU),$rootDn"
    Confirm-OU $d.OU $rootDn $d.Name
    if (-not (Get-ADGroup -Filter "SamAccountName -eq '$($d.Group)'")) {
        New-ADGroup -Name $d.Group -SamAccountName $d.Group -GroupScope Global -GroupCategory Security `
            -Path $ouDn -Description $d.Name
    }
}

# --- Обліковий запис для LDAP-імпорту: звичайний користувач домену, без додаткових прав
if (-not (Get-ADUser -Filter "SamAccountName -eq '$($cfg.LdapAccount)'")) {
    if (-not $LdapPassword) { $LdapPassword = Read-Host "Пароль для $($cfg.LdapAccount)" -AsSecureString }
    New-ADUser -Name $cfg.LdapAccount -SamAccountName $cfg.LdapAccount `
        -UserPrincipalName "$($cfg.LdapAccount)@$($cfg.DomainName)" -Path "OU=Service,$rootDn" `
        -AccountPassword $LdapPassword -Enabled $true -PasswordNeverExpires $true -CannotChangePassword $true `
        -Description 'Читання AD для Xerox Workplace Suite'
}

# --- Користувачі
foreach ($u in $users) {
    $dept = $cfg.Departments | Where-Object { $_.OU -eq $u.OU }
    $ouDn = "OU=$($u.OU),$rootDn"
    $attr = @{
        GivenName    = $u.First
        Surname      = $u.Last
        DisplayName  = "$($u.Last) $($u.First)"
        EmailAddress = "$($u.Sam)@$($cfg.DomainName)"
        EmployeeID   = $u.Pin
        Department   = $dept.Name
        Title        = $u.Title
        Company      = 'Демобанк'
    }
    $ad = Get-ADUser -Filter "SamAccountName -eq '$($u.Sam)'"
    if ($ad) {
        Set-ADUser -Identity $u.Sam -Enabled $true @attr
        if ($ad.DistinguishedName -notlike "*,$ouDn") { Move-ADObject -Identity $ad.DistinguishedName -TargetPath $ouDn }
    } else {
        if (-not $UserPassword) { $UserPassword = Read-Host 'Спільний пароль демо-користувачів' -AsSecureString }
        New-ADUser -Name $u.Sam -SamAccountName $u.Sam -UserPrincipalName "$($u.Sam)@$($cfg.DomainName)" `
            -Path $ouDn -AccountPassword $UserPassword -Enabled $true -PasswordNeverExpires $true @attr
    }
}

# --- Членство: у групі департаменту мають бути лише його користувачі
foreach ($d in $cfg.Departments) {
    $want = @(($users | Where-Object OU -eq $d.OU).Sam)
    $have = @((Get-ADGroupMember -Identity $d.Group).SamAccountName)
    $add  = @($want | Where-Object { $_ -notin $have })
    $del  = @($have | Where-Object { $_ -and $_ -notin $want })
    if ($add) { Add-ADGroupMember -Identity $d.Group -Members $add }
    if ($del) { Remove-ADGroupMember -Identity $d.Group -Members $del -Confirm:$false }
}
Write-Host "Каталог готовий: $($cfg.Departments.Count) OU/групи, $($users.Count) користувачів."
Write-Host 'Контейнери для імпорту в XWS:'
$cfg.Departments | ForEach-Object { Write-Host "  OU=$($_.OU),$rootDn" }
