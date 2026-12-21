<#
.SYNOPSIS
  Ролі AD DS та DNS, створення нового лісу. Запускати на DC01; наприкінці сервер перезавантажується.
#>
#Requires -Version 5.1
#Requires -RunAsAdministrator
[CmdletBinding()]
param(
    [SecureString]$DsrmPassword = (Read-Host 'Пароль DSRM (відновлення AD)' -AsSecureString)
)
$ErrorActionPreference = 'Stop'
$cfg = Import-PowerShellDataFile "$PSScriptRoot/../config/stand.psd1"

if ($env:COMPUTERNAME -ne $cfg.DC.Name) { throw "Цей скрипт призначено для $($cfg.DC.Name), а не $env:COMPUTERNAME." }
if ((Get-CimInstance Win32_ComputerSystem).DomainRole -ge 4) { Write-Host 'Сервер уже є контролером домену.'; return }

Install-WindowsFeature AD-Domain-Services, DNS -IncludeManagementTools | Out-Null
Install-ADDSForest -DomainName $cfg.DomainName -DomainNetbiosName $cfg.NetBiosName `
    -ForestMode WinThreshold -DomainMode WinThreshold -InstallDns `
    -SafeModeAdministratorPassword $DsrmPassword -Force
