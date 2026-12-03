param([double]$Hours = 6)
# Writes the Windows free commit (KiB, commit limit minus commit charge) to stdout once per
# second. Exits when stdout breaks (the reader is gone) or after $Hours hours.
Add-Type -TypeDefinition @"
using System;
using System.Runtime.InteropServices;
public static class KiviCommit {
    [StructLayout(LayoutKind.Sequential)]
    public class Status {
        public uint Length = 64;
        public uint MemoryLoad;
        public ulong TotalPhys, AvailPhys, TotalPageFile, AvailPageFile, TotalVirtual, AvailVirtual, AvailExtendedVirtual;
    }
    [DllImport("kernel32.dll", SetLastError = true)]
    static extern bool GlobalMemoryStatusEx([In, Out] Status status);
    public static long FreeKiB() {
        Status s = new Status();
        return GlobalMemoryStatusEx(s) ? (long)(s.AvailPageFile / 1024) : -1;
    }
}
"@
$end = (Get-Date).AddHours($Hours)
while ((Get-Date) -lt $end) {
    $next = (Get-Date).AddSeconds(1)
    try {
        [Console]::Out.WriteLine([KiviCommit]::FreeKiB())
        [Console]::Out.Flush()
    } catch {
        exit 1
    }
    $wait = ($next - (Get-Date)).TotalMilliseconds
    if ($wait -gt 0) { Start-Sleep -Milliseconds ([int]$wait) }
}
