# Єдине місце, де змінюються параметри стенду. Паролів тут немає: скрипти питають їх під час запуску.
@{
    DomainName   = 'demobank.test'
    NetBiosName  = 'DEMOBANK'
    RootOU       = 'DemoBank'
    TimeZone     = 'FLE Standard Time'
    NtpServer    = 'time.windows.com'

    # Замініть на адреси своєї мережі до запуску першого скрипта
    PrefixLength = 24
    Subnet       = '192.168.50.0/24'
    Gateway      = '192.168.50.1'
    DnsForwarders = @('1.1.1.1', '8.8.8.8')
    DC           = @{ Name = 'DC01';  IP = '192.168.50.10' }
    XWS          = @{ Name = 'XWS01'; IP = '192.168.50.20'; Alias = 'print' }

    # Заповнити, коли буде відомий принтер, і повторно запустити 03-Initialize-Directory.ps1
    Printer      = @{ Name = 'mfp01'; IP = '' }

    LdapAccount  = 'svc-xws-ldap'

    Departments  = @(
        @{ OU = 'Retail';     Name = 'Департамент роздрібного бізнесу';    Group = 'GRP-Retail' }
        @{ OU = 'Corporate';  Name = 'Департамент корпоративного бізнесу'; Group = 'GRP-Corporate' }
        @{ OU = 'Operations'; Name = 'Операційний департамент';            Group = 'GRP-Operations' }
        @{ OU = 'IT';         Name = 'Департамент ІТ та безпеки';          Group = 'GRP-IT' }
    )

    # Співробітник, якого «приймають на роботу» під час показу
    NewHire      = @{ OU = 'Retail'; Sam = 'd.novak'; First = 'Дарина'; Last = 'Новак'; Title = 'Стажер відділення'; Pin = '200117' }
}
