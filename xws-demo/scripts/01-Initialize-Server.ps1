<#
.SYNOPSIS
  Статична IP-адреса, DNS, часовий пояс та ім'я сервера. Наприкінці сервер перезавантажується.
.NOTES
  Запускати з консолі гіпервізора: під час зміни адреси RDP-сеанс обірветься.
#>
#Requires -Version 5.1
#Requires -RunAsAdministrator
[CmdletBinding()]
param(
    [Parameter(Mandatory)][ValidateSet('DC', 'XWS')][string]$Role,
    # Потрібен, лише якщо активних мережевих адаптерів декілька
    [string]$InterfaceAlias
)
$ErrorActionPreference = 'Stop'
$cfg  = Import-PowerShellDataFile "$PSScriptRoot/../config/stand.psd1"
$node = $cfg[$Role]

$nics = @(Get-NetAdapter -Physical | Where-Object Status -eq 'Up')
if ($InterfaceAlias) { $nics = @($nics | Where-Object Name -eq $InterfaceAlias) }
if ($nics.Count -ne 1) {
    throw "Потрібен рівно один активний адаптер, знайдено $($nics.Count). Вкажіть -InterfaceAlias."
}
$if = $nics[0].ifIndex

$current = @(Get-NetIPAddress -InterfaceIndex $if -AddressFamily IPv4 -ErrorAction SilentlyContinue)
if ($current.IPAddress -notcontains $node.IP) {
    Set-NetIPInterface -InterfaceIndex $if -AddressFamily IPv4 -Dhcp Disabled
    $current | Remove-NetIPAddress -Confirm:$false
    Get-NetRoute -InterfaceIndex $if -DestinationPrefix '0.0.0.0/0' -ErrorAction SilentlyContinue |
        Remove-NetRoute -Confirm:$false
    New-NetIPAddress -InterfaceIndex $if -IPAddress $node.IP -PrefixLength $cfg.PrefixLength `
        -DefaultGateway $cfg.Gateway | Out-Null
}
# До підвищення DC користується зовнішнім DNS; XWS одразу дивиться на DC.
$dns = if ($Role -eq 'DC') { $cfg.DnsForwarders } else { $cfg.DC.IP }
Set-DnsClientServerAddress -InterfaceIndex $if -ServerAddresses $dns
Set-TimeZone -Id $cfg.TimeZone

if ($env:COMPUTERNAME -ne $node.Name) {
    Rename-Computer -NewName $node.Name -Force
    Write-Host "Перезавантаження для зміни імені на $($node.Name)..."
    Restart-Computer -Force
} else {
    Write-Host "$($node.Name): $($node.IP) налаштовано."
}
