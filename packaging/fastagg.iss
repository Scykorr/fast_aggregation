; Установщик fastagg. Собирается на windows-latest: ISCC.exe packaging\fastagg.iss
; Рядом должны лежать dist\fastagg.exe и, по желанию, packaging\runtimes\*.zip

#define MyAppName "fastagg"
#ifndef MyAppVersion
#define MyAppVersion "1.1.12"
#endif
#ifndef MyAppVersionFull
#define MyAppVersionFull "1.1.12"
#endif
#ifndef MyAppVersionQuad
#define MyAppVersionQuad "1.1.12.0"
#endif
#define MyAppExe "fastagg.exe"

[Setup]
AppId={{7F3A9C2E-6B14-4F0A-9D55-FA57A66E1101}}
AppName={#MyAppName}
AppVersion={#MyAppVersionFull}
VersionInfoVersion={#MyAppVersionQuad}
AppPublisher=fastagg
DefaultDirName={autopf}\fastagg
DefaultGroupName=fastagg
OutputDir=..\dist\installer
#ifndef SetupBaseName
#define SetupBaseName "fastagg-setup-1.1.12"
#endif
OutputBaseFilename={#SetupBaseName}
Compression=lzma2
SolidCompression=yes
ArchitecturesAllowed=x64
ArchitecturesInstallIn64BitMode=x64
SetupIconFile=fastagg.ico
UninstallDisplayIcon={app}\{#MyAppExe}
PrivilegesRequired=admin
ChangesEnvironment=yes
WizardStyle=modern

[Languages]
Name: "russian"; MessagesFile: "compiler:Languages\Russian.isl"

[Tasks]
Name: "rolecoord"; Description: "Координатор"; GroupDescription: "Роль этого компьютера:"; Flags: exclusive
Name: "rolenode"; Description: "Узел"; GroupDescription: "Роль этого компьютера:"; Flags: exclusive unchecked
Name: "ragstack"; Description: "Запускать RAG"; GroupDescription: "Дополнительно:"; Flags: unchecked
Name: "desktopicon"; Description: "Ярлык на рабочем столе"; GroupDescription: "Дополнительно:"; Flags: checkedonce

[Files]
Source: "..\dist\fastagg.exe"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\integrations\rag5060\start-stack.ps1"; DestDir: "{app}"; Flags: ignoreversion skipifsourcedoesntexist
Source: "..\integrations\rag5060\docker-compose.fastagg.yml"; DestDir: "{app}"; Flags: ignoreversion skipifsourcedoesntexist
; Каталог данных пользователя не чистится. Повторная установка обычного
; установщика поверх CUDA не удаляет уже лежащие архивы llama.cpp.
; Сам setup копируется в updates, чтобы «Обновить кластер» нашёл его без рук.
Source: "{srcexe}"; DestDir: "{%USERPROFILE}\.fast_aggregation\updates"; Flags: external ignoreversion uninsneveruninstall
Source: "runtimes\*"; DestDir: "{%USERPROFILE}\.fast_aggregation\runtimes\b12359"; Flags: ignoreversion recursesubdirs skipifsourcedoesntexist uninsneveruninstall
#ifdef BundleCuda
Source: "cuda\*.zip"; DestDir: "{%USERPROFILE}\.fast_aggregation\runtimes\b12359"; Flags: ignoreversion uninsneveruninstall
#endif
; Архивы CUDA, положенные рядом с setup.exe в папку cuda\, ставятся без пересборки установщика.
Source: "{src}\cuda\*"; DestDir: "{%USERPROFILE}\.fast_aggregation\runtimes\b12359"; Flags: external skipifsourcedoesntexist recursesubdirs uninsneveruninstall

[Icons]
Name: "{group}\Координатор"; Filename: "{app}\{#MyAppExe}"; Parameters: "coordinator"
Name: "{group}\Узел"; Filename: "{app}\{#MyAppExe}"; Parameters: "node"
Name: "{group}\Трей"; Filename: "{app}\{#MyAppExe}"; Parameters: "tray --role coordinator"
Name: "{autodesktop}\fastagg"; Filename: "{app}\{#MyAppExe}"; Parameters: "tray --role coordinator"; Tasks: desktopicon and rolecoord
Name: "{autodesktop}\fastagg"; Filename: "{app}\{#MyAppExe}"; Parameters: "tray --role node"; Tasks: desktopicon and rolenode

[Registry]
Root: HKCU; Subkey: "Software\Microsoft\Windows\CurrentVersion\Run"; ValueType: string; ValueName: "fastagg"; ValueData: """{app}\{#MyAppExe}"" tray --role coordinator"; Tasks: rolecoord and not ragstack; Flags: uninsdeletevalue
Root: HKCU; Subkey: "Software\Microsoft\Windows\CurrentVersion\Run"; ValueType: string; ValueName: "fastagg"; ValueData: "powershell.exe -NoProfile -ExecutionPolicy Bypass -File ""{app}\start-stack.ps1"""; Tasks: ragstack; Flags: uninsdeletevalue
Root: HKCU; Subkey: "Software\Microsoft\Windows\CurrentVersion\Run"; ValueType: string; ValueName: "fastagg"; ValueData: """{app}\{#MyAppExe}"" tray --role node"; Tasks: rolenode; Flags: uninsdeletevalue

[Run]
Filename: "{cmd}"; Parameters: "/C netsh advfirewall firewall delete rule name=fastagg-discovery & netsh advfirewall firewall add rule name=fastagg-discovery dir=in action=allow protocol=UDP localport=45221 profile=any"; Flags: runhidden
Filename: "{cmd}"; Parameters: "/C netsh advfirewall firewall delete rule name=fastagg-node & netsh advfirewall firewall add rule name=fastagg-node dir=in action=allow protocol=TCP localport=47000 profile=any"; Flags: runhidden
Filename: "{cmd}"; Parameters: "/C netsh advfirewall firewall delete rule name=fastagg-rpc & netsh advfirewall firewall add rule name=fastagg-rpc dir=in action=allow protocol=TCP localport=50052 profile=any"; Flags: runhidden
Filename: "{cmd}"; Parameters: "/C netsh advfirewall firewall delete rule name=fastagg-dashboard & netsh advfirewall firewall add rule name=fastagg-dashboard dir=in action=allow protocol=TCP localport=47080-47099 profile=any"; Flags: runhidden
Filename: "{cmd}"; Parameters: "/C netsh advfirewall firewall delete rule name=fastagg-roles & netsh advfirewall firewall add rule name=fastagg-roles dir=in action=allow protocol=TCP localport=18080-18099 profile=any"; Flags: runhidden
Filename: "{cmd}"; Parameters: "/C netsh advfirewall firewall delete rule name=fastagg-rpc-fallback & netsh advfirewall firewall add rule name=fastagg-rpc-fallback dir=in action=allow protocol=TCP localport=50160-50240 profile=any"; Flags: runhidden
Filename: "{cmd}"; Parameters: "/C netsh advfirewall firewall delete rule name=fastagg-rpc-alt & netsh advfirewall firewall add rule name=fastagg-rpc-alt dir=in action=allow protocol=TCP localport=47150-47249 profile=any"; Flags: runhidden
Filename: "{cmd}"; Parameters: "/C netsh advfirewall firewall delete rule name=fastagg-dashboard-fallback & netsh advfirewall firewall add rule name=fastagg-dashboard-fallback dir=in action=allow protocol=TCP localport=47100-47499 profile=any"; Flags: runhidden
Filename: "{cmd}"; Parameters: "/C netsh advfirewall firewall delete rule name=fastagg-dashboard-alt & netsh advfirewall firewall add rule name=fastagg-dashboard-alt dir=in action=allow protocol=TCP localport=18100-18189 profile=any"; Flags: runhidden
Filename: "{cmd}"; Parameters: "/C netsh advfirewall firewall delete rule name=fastagg-dashboard-wide & netsh advfirewall firewall add rule name=fastagg-dashboard-wide dir=in action=allow protocol=TCP localport=28080-28179 profile=any"; Flags: runhidden
Filename: "{cmd}"; Parameters: "/C netsh advfirewall firewall delete rule name=fastagg-api & netsh advfirewall firewall add rule name=fastagg-api dir=in action=allow protocol=TCP localport=11435-11450 profile=any"; Flags: runhidden
Filename: "{app}\{#MyAppExe}"; Description: "Открыть координатор"; Parameters: "coordinator"; Flags: nowait postinstall skipifsilent; Tasks: rolecoord
Filename: "{app}\{#MyAppExe}"; Description: "Открыть узел"; Parameters: "node"; Flags: nowait postinstall skipifsilent; Tasks: rolenode

[UninstallRun]
Filename: "{sys}\netsh.exe"; Parameters: "advfirewall firewall delete rule name=""fastagg-discovery"""; Flags: runhidden
Filename: "{sys}\netsh.exe"; Parameters: "advfirewall firewall delete rule name=""fastagg-node"""; Flags: runhidden
Filename: "{sys}\netsh.exe"; Parameters: "advfirewall firewall delete rule name=""fastagg-rpc"""; Flags: runhidden
Filename: "{sys}\netsh.exe"; Parameters: "advfirewall firewall delete rule name=""fastagg-dashboard"""; Flags: runhidden
Filename: "{sys}\netsh.exe"; Parameters: "advfirewall firewall delete rule name=""fastagg-roles"""; Flags: runhidden
Filename: "{sys}\netsh.exe"; Parameters: "advfirewall firewall delete rule name=""fastagg-rpc-fallback"""; Flags: runhidden
Filename: "{sys}\netsh.exe"; Parameters: "advfirewall firewall delete rule name=""fastagg-rpc-alt"""; Flags: runhidden
Filename: "{sys}\netsh.exe"; Parameters: "advfirewall firewall delete rule name=""fastagg-dashboard-fallback"""; Flags: runhidden
Filename: "{sys}\netsh.exe"; Parameters: "advfirewall firewall delete rule name=""fastagg-dashboard-alt"""; Flags: runhidden
Filename: "{sys}\netsh.exe"; Parameters: "advfirewall firewall delete rule name=""fastagg-dashboard-wide"""; Flags: runhidden
Filename: "{sys}\netsh.exe"; Parameters: "advfirewall firewall delete rule name=""fastagg-api"""; Flags: runhidden

[Code]
const
  EnvironmentKey = 'SYSTEM\CurrentControlSet\Control\Session Manager\Environment';
  WM_SETTINGCHANGE = $001A;
  SMTO_ABORTIFHUNG = $0002;

function SendMessageTimeout(hWnd: HWND; Msg: UINT; wParam: Longint; lParam: String; fuFlags: UINT; uTimeout: UINT; var lpdwResult: DWORD): DWORD;
  external 'SendMessageTimeoutW@user32.dll stdcall';

function PathHasDir(Path, Dir: String): Boolean;
begin
  Result := Pos(';' + Uppercase(Dir) + ';', ';' + Uppercase(Path) + ';') > 0;
end;

procedure BroadcastEnvironmentChange;
var
  Dummy: DWORD;
begin
  SendMessageTimeout(HWND_BROADCAST, WM_SETTINGCHANGE, 0, 'Environment', SMTO_ABORTIFHUNG, 5000, Dummy);
end;

procedure AddInstallDirToPath;
var
  OrigPath, Dir: String;
begin
  Dir := ExpandConstant('{app}');
  if not RegQueryStringValue(HKEY_LOCAL_MACHINE, EnvironmentKey, 'Path', OrigPath) then
    OrigPath := '';
  if PathHasDir(OrigPath, Dir) then
    exit;
  if OrigPath = '' then
    RegWriteExpandStringValue(HKEY_LOCAL_MACHINE, EnvironmentKey, 'Path', Dir)
  else
    RegWriteExpandStringValue(HKEY_LOCAL_MACHINE, EnvironmentKey, 'Path', OrigPath + ';' + Dir);
  BroadcastEnvironmentChange;
end;

function RemoveDirFromPath(const OrigPath, Dir: String): String;
var
  Items, Item: String;
  P: Integer;
begin
  Items := OrigPath;
  Result := '';
  while Items <> '' do
  begin
    P := Pos(';', Items);
    if P = 0 then
    begin
      Item := Items;
      Items := '';
    end
    else
    begin
      Item := Copy(Items, 1, P - 1);
      Delete(Items, 1, P);
    end;
    if (Item <> '') and (CompareText(Item, Dir) <> 0) then
    begin
      if Result <> '' then
        Result := Result + ';';
      Result := Result + Item;
    end;
  end;
end;

procedure RemoveInstallDirFromPath;
var
  OrigPath, Dir, Updated: String;
begin
  Dir := ExpandConstant('{app}');
  if not RegQueryStringValue(HKEY_LOCAL_MACHINE, EnvironmentKey, 'Path', OrigPath) then
    exit;
  if not PathHasDir(OrigPath, Dir) then
    exit;
  Updated := RemoveDirFromPath(OrigPath, Dir);
  RegWriteExpandStringValue(HKEY_LOCAL_MACHINE, EnvironmentKey, 'Path', Updated);
  BroadcastEnvironmentChange;
end;

procedure SavePreviousInstaller;
var
  Dir, Current: String;
  FindRec: TFindRec;
begin
  Dir := ExpandConstant('{%USERPROFILE}\.fast_aggregation\updates');
  ForceDirectories(Dir);
  Current := ExpandConstant('{srcexe}');
  if FindFirst(Dir + '\fastagg-setup*.exe', FindRec) then
  begin
    try
      repeat
        if CompareText(Dir + '\' + FindRec.Name, Current) <> 0 then
          FileCopy(Dir + '\' + FindRec.Name, Dir + '\previous.exe', False);
      until not FindNext(FindRec);
    finally
      FindClose(FindRec);
    end;
  end;
end;

procedure CurStepChanged(CurStep: TSetupStep);
begin
  if CurStep = ssInstall then
    SavePreviousInstaller;
  if CurStep = ssPostInstall then
    AddInstallDirToPath;
end;

procedure CurUninstallStepChanged(CurUninstallStep: TUninstallStep);
begin
  if CurUninstallStep = usPostUninstall then
    RemoveInstallDirFromPath;
end;
