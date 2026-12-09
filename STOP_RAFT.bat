@echo off
REM Kills the running make_raft.py AND the cmd/powershell chain that launched it
REM (so queued/buffered "run.bat train" lines in that window cannot restart it).
powershell -NoProfile -ExecutionPolicy Bypass -Command ^
 "$ps = Get-CimInstance Win32_Process; $t = $ps | ? { $_.CommandLine -like '*make_raft*' -and $_.Name -like 'python*' };" ^
 "if (-not $t) { Write-Host 'no training process found'; exit 0 };" ^
 "foreach ($p in $t) { $chain = @($p); $cur = $p; while ($true) { $par = $ps | ? { $_.ProcessId -eq $cur.ParentProcessId } | select -First 1; if (-not $par) { break }; if ($par.Name -notmatch '^(cmd|powershell|pwsh)\.exe$') { break }; $chain += $par; $cur = $par };" ^
 "  $chain = $chain[($chain.Count-1)..0]; foreach ($c in $chain) { Write-Host ('killing ' + $c.ProcessId + ' ' + $c.Name + '  ' + $c.CommandLine); Stop-Process -Id $c.ProcessId -Force -ErrorAction SilentlyContinue } }"
echo.
echo RAFT generation stopped. data\raft.jsonl keeps every sample made so far (RAFT_KIMI.bat resumes from it).
pause
