# Current host verification

Probed on 2026-11-23 in the repository with PowerShell. Historical Ubuntu
measurements in other documents are not verification on this host.

- OS: Microsoft Windows 11 Home; PowerShell 5.1.26100.9818.
- Default Python: 3.11.9. Project requires Python >=3.12,<3.13.
- `uv`, `make`, and `bash` were not found on PATH; no project `.venv` exists.
- NVIDIA: RTX 3050 laptop GPU, 4096 MiB; driver 616.92.
- RAM: 16473596 KiB visible, 3281804 KiB free at probe time.
- C: free bytes: 251784433664.
- `curl.exe -I --max-time 15 https://www.sec.gov`: HTTP 403 Forbidden.
  This establishes host reachability, not successful EDGAR ingestion.
  Live verification pending; no configured contact User-Agent was supplied.
- System Python finds torch but not pytest or uv. Torch import/CUDA probe
  is still pending; NVIDIA driver presence does not prove PyTorch CUDA support.
- Initial command execution failed before any command ran:
  `windows unelevated restricted-token sandbox cannot enforce split writable root sets directly; refusing to run unsandboxed`.
  Read-only probes succeeded using the command approval mechanism.

Repository-local bootstrap completed: uv 0.13.9, Python 3.12.16, GNU Make 4.4.1.
Project Torch is 2.15.0+cpu with CUDA unavailable. The project dependency check
reports 86 compatible packages. Versions are captured in
`requirements-windows.lock` (install CPU Torch from its CPU index).

`make lint test` passed: Ruff clean; 46 passed in 99.37s. Evidence:
`artifacts/environment/make-lint-test.txt`, `probes.txt`, `torch.json`, and
bootstrap logs in that directory. The default system Python was never used
to execute pytest. POSIX/ROS execution has not been verified on this host.
