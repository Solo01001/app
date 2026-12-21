<#
.SYNOPSIS
  Введення XWS01 у домен. Наприкінці сервер перезавантажується.
#>
#Requires -Version 5.1
#Requires -RunAsAdministrator
[CmdletBinding()]
param([PSCredential]$Credential)
$ErrorActionPreference = 'Stop'
$cfg = Import-PowerShellDataFile "$PSScriptRoot/../config/stand.psd1"

if ($env:COMPUTERNAME -ne $cfg.XWS.Name) { throw "Цей скрипт призначено для $($cfg.XWS.Name), а не $env:COMPUTERNAME." }
if ((Get-CimInstance Win32_ComputerSystem).Domain -eq $cfg.DomainName) { Write-Host 'Сервер уже в домені.'; return }
Resolve-DnsName "_ldap._tcp.dc._msdcs.$($cfg.DomainName)" -Type SRV | Out-Null

if (-not $Credential) { $Credential = Get-Credential "$($cfg.NetBiosName)\Administrator" }
$dc = 'DC=' + ($cfg.DomainName.Split('.') -join ',DC=')
Add-Computer -DomainName $cfg.DomainName -Credential $Credential -OUPath "OU=Servers,OU=$($cfg.RootOU),$dc" -Restart -Force
