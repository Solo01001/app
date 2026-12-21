<#
.SYNOPSIS
  Зміни в AD для показу синхронізації. Після кожної запустіть LDAP Import у XWS. Запускати на DC01.
.EXAMPLE
  .\Set-DemoEmployee.ps1 Hire                          # новий співробітник
  .\Set-DemoEmployee.ps1 Transfer t.savchuk Operations # перехід в інший департамент
  .\Set-DemoEmployee.ps1 Dismiss y.moroz               # звільнення (вимкнення запису)
  .\Set-DemoEmployee.ps1 Reset                         # повернути вихідний стан
#>
#Requires -Version 5.1
#Requires -RunAsAdministrator
[CmdletBinding()]
param(
    [Parameter(Mandatory, Position = 0)][ValidateSet('Hire', 'Transfer', 'Dismiss', 'Reset')][string]$Action,
    [Parameter(Position = 1)][string]$Sam,
    [Parameter(Position = 2)][string]$ToOU,
    [SecureString]$Password
)
$ErrorActionPreference = 'Stop'
Import-Module ActiveDirectory
$cfg    = Import-PowerShellDataFile "$PSScriptRoot/../config/stand.psd1"
$rootDn = "OU=$($cfg.RootOU),$((Get-ADDomain).DistinguishedName)"

if ($Action -in 'Transfer', 'Dismiss') {
    # Лише демо-користувачі: щоб помилка в імені не зачепила інші записи домену
    $demo = @((Import-Csv "$PSScriptRoot/../config/users.csv" -Encoding UTF8).Sam) + $cfg.NewHire.Sam
    if ($Sam -notin $demo) { throw "'$Sam' не є демо-користувачем з users.csv." }
    $user = Get-ADUser $Sam
}
switch ($Action) {
    'Hire' {
        $h = $cfg.NewHire
        $d = $cfg.Departments | Where-Object { $_.OU -eq $h.OU }
        if (-not $Password) { $Password = Read-Host "Пароль для $($h.Sam)" -AsSecureString }
        New-ADUser -Name $h.Sam -SamAccountName $h.Sam -UserPrincipalName "$($h.Sam)@$($cfg.DomainName)" `
            -Path "OU=$($h.OU),$rootDn" -GivenName $h.First -Surname $h.Last -DisplayName "$($h.Last) $($h.First)" `
            -EmailAddress "$($h.Sam)@$($cfg.DomainName)" -EmployeeID $h.Pin -Department $d.Name -Title $h.Title `
            -Company 'Демобанк' -AccountPassword $Password -Enabled $true -PasswordNeverExpires $true
        Add-ADGroupMember $d.Group -Members $h.Sam
    }
    'Transfer' {
        $d = $cfg.Departments | Where-Object { $_.OU -eq $ToOU }
        if (-not $d) { throw "OU має бути однією з: $($cfg.Departments.OU -join ', ')" }
        foreach ($g in $cfg.Departments.Group) {
            if ((Get-ADGroupMember $g).SamAccountName -contains $Sam) { Remove-ADGroupMember $g -Members $Sam -Confirm:$false }
        }
        Set-ADUser $Sam -Department $d.Name
        Add-ADGroupMember $d.Group -Members $Sam
        Move-ADObject $user.DistinguishedName -TargetPath "OU=$($d.OU),$rootDn"
    }
    'Dismiss' { Set-ADUser $Sam -Enabled $false }
    'Reset' {
        $hire = Get-ADUser -Filter "SamAccountName -eq '$($cfg.NewHire.Sam)'"
        if ($hire) { Remove-ADUser $hire.DistinguishedName -Confirm:$false }
        & "$PSScriptRoot/03-Initialize-Directory.ps1"
    }
}
Write-Host "$Action виконано. Тепер запустіть LDAP Import у веб-порталі XWS."
