@echo off
REM Kills the running ingest.py --queries.py AND the cmd/powershell chain that launched it
REM (so queued/buffered "run.bat train" lines in that window cannot restart it).
powershell -NoProfile -ExecutionPolicy Bypass -Command ^
 "$ps = Get-CimInstance Win32_Process; $t = $ps | ? { $_.CommandLine -like '*ingest.py --queries*' -and $_.Name -like 'python*' };" ^
 "if (-not $t) { Write-Host 'no training process found'; exit 0 };" ^
 "foreach ($p in $t) { $chain = @($p); $cur = $p; while ($true) { $par = $ps | ? { $_.ProcessId -eq $cur.ParentProcessId } | select -First 1; if (-not $par) { break }; if ($par.Name -notmatch '^(cmd|powershell|pwsh)\.exe$') { break }; $chain += $par; $cur = $par };" ^
 "  $chain = $chain[($chain.Count-1)..0]; foreach ($c in $chain) { Write-Host ('killing ' + $c.ProcessId + ' ' + $c.Name + '  ' + $c.CommandLine); Stop-Process -Id $c.ProcessId -Force -ErrorAction SilentlyContinue } }"
echo.
echo Corpus run stopped. Everything fetched so far is cached; CORPUS.bat resumes (finished jobs are skipped).
pause
