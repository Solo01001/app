<#
.SYNOPSIS
  Ролі Windows для XWS (IIS, .NET, сервер друку) та правила брандмауера. Запускати на XWS01.
.NOTES
  Перелік компонентів базовий. Остаточний список визначає інсталятор
  XeroxWorkplaceSuitePrerequisites з комплекту релізу, який запускається наступним.
#>
#Requires -Version 5.1
#Requires -RunAsAdministrator
[CmdletBinding()]
param()
$ErrorActionPreference = 'Stop'
$cfg = Import-PowerShellDataFile "$PSScriptRoot/../config/stand.psd1"
if ($env:COMPUTERNAME -ne $cfg.XWS.Name) { throw "Цей скрипт призначено для $($cfg.XWS.Name), а не $env:COMPUTERNAME." }

# .NET Framework 4.7.2 = 461808
$net = (Get-ItemProperty 'HKLM:\SOFTWARE\Microsoft\NET Framework Setup\NDP\v4\Full').Release
if ($net -lt 461808) { throw "Потрібен .NET Framework 4.7.2 або новіший (Release=$net)." }
if (Get-ItemProperty 'HKLM:\SOFTWARE\Microsoft\Office\ClickToRun\Configuration' -ErrorAction SilentlyContinue) {
    Write-Warning 'Знайдено Microsoft Office: інсталятор XWS може зупинитися.'
}
$free = [math]::Round((Get-PSDrive C).Free / 1GB)
if ($free -lt 100) { Write-Warning "На диску C вільно $free ГБ, Xerox вимагає щонайменше 100 ГБ." }

$features = 'Web-Server', 'Web-Asp-Net45', 'Web-Net-Ext45', 'Web-ISAPI-Ext', 'Web-ISAPI-Filter',
            'Web-Windows-Auth', 'Web-Mgmt-Console', 'NET-Framework-45-ASPNET',
            'NET-WCF-HTTP-Activation45', 'Print-Server'
$r = Install-WindowsFeature -Name $features -IncludeManagementTools

if (-not (Get-NetFirewallRule -Name 'XWS-Demo-Web' -ErrorAction SilentlyContinue)) {
    New-NetFirewallRule -Name 'XWS-Demo-Web' -DisplayName 'XWS demo: web, EIP, client (80, 443)' -Direction Inbound `
        -Protocol TCP -LocalPort 80, 443 -RemoteAddress $cfg.Subnet -Action Allow | Out-Null
}
# Вбудована група «Спільний доступ до файлів і принтерів», незалежно від мови ОС
Get-NetFirewallRule -Group '@FirewallAPI.dll,-28502' | Where-Object Profile -match 'Domain' | Enable-NetFirewallRule

if ("$($r.RestartNeeded)" -eq 'Yes') { Write-Warning 'Перезавантажте сервер перед встановленням XWS.' }
Write-Host 'Далі: XeroxWorkplaceSuitePrerequisites, перезавантаження, XeroxWorkplaceSuite.'
