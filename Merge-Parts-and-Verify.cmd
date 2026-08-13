@echo off
setlocal EnableExtensions
chcp 65001 >nul
cd /d "%~dp0"

set "PART1=H3-Studio-Portable-x64.zip.001"
set "PART2=H3-Studio-Portable-x64.zip.002"
set "OUTPUT=H3-Studio-Portable-x64.zip"
set "EXPECTED=76a60b5c8ae07e986815e921a0c391313cbfcead88ae4c60b752e468c561c32b"

if not exist "%PART1%" goto :missing
if not exist "%PART2%" goto :missing

echo [1/2] 正在合并分卷，请稍候...
copy /b "%PART1%"+"%PART2%" "%OUTPUT%" >nul
if errorlevel 1 goto :failed

echo [2/2] 正在校验 SHA256...
for /f "skip=1 tokens=*" %%H in ('certutil -hashfile "%OUTPUT%" SHA256') do (
    if not defined ACTUAL set "ACTUAL=%%H"
)
set "ACTUAL=%ACTUAL: =%"

if /i "%ACTUAL%"=="%EXPECTED%" (
    echo.
    echo 校验通过：%OUTPUT%
    echo 现在可右键 ZIP 选择“全部解压”，不要直接在压缩包预览中运行。
    pause
    exit /b 0
)

echo.
echo 校验失败。
echo 期望：%EXPECTED%
echo 实际：%ACTUAL%
echo 请重新下载两个分卷，并确保文件名没有被浏览器改名。
pause
exit /b 2

:missing
echo 缺少 %PART1% 或 %PART2%。
echo 请把两个分卷和本脚本放在同一目录，并保持原文件名。
pause
exit /b 1

:failed
echo 分卷合并失败，请检查磁盘剩余空间和文件权限。
pause
exit /b 3
