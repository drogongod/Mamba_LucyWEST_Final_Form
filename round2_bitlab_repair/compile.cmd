@echo off
call "C:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat" || exit /b 1
ml64 /c rhind.asm || exit /b 1
link /dll /noentry /export:rhind /out:rhind.dll rhind.obj
