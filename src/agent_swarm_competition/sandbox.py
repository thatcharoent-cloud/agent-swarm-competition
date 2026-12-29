"""Isolated code execution sandboxes: LocalSubprocessSandbox and DockerSandbox adapter.

Isolation guarantees
--------------------
* LocalSubprocessSandbox enforces a wall-clock timeout, a scrubbed minimal environment,
  a fresh private temp working directory, and POSIX resource limits via
  resource.setrlimit in the child (RLIMIT_CPU derived from the timeout, RLIMIT_AS
  memory cap, RLIMIT_FSIZE, RLIMIT_CORE=0). It does NOT provide network isolation
  or filesystem isolation: the child runs as the same OS user and can still open sockets
  or read files outside its temp dir. Use it for trusted benchmark code only.
* Network and filesystem isolation require DockerSandbox (--network=none,
  --read-only rootfs, read-only bind mount, memory/CPU/pids limits).

Result integrity
----------------
The sandboxes only execute the untrusted worker and return its raw stdout. They do not
interpret, sign, or score results. Scoring happens in the parent process
(benchmarks.py), which compares the worker's raw per-case outputs against its own
reference implementation. The child never receives expected answers or secrets.
"""

from __future__ import annotations

import asyncio
import logging
import math
import os
import shutil
import signal
import sys
import tempfile
import time
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Callable, Optional

from pydantic import BaseModel

try:
    import resource
except ImportError:  # pragma: no cover - non-POSIX
    resource = None  # type: ignore[assignment]

logger = logging.getLogger(__name__)

DEFAULT_MEMORY_LIMIT_MB = 1024
DEFAULT_FILE_SIZE_LIMIT_MB = 64


class SandboxResult(BaseModel):
    """Structured output of a sandboxed Python execution."""

    exit_code: int
    stdout: str = ""
    stderr: str = ""
    timed_out: bool = False
    duration_sec: float = 0.0
    sandbox_kind: str = "local_subprocess"
    command: list[str] = []
    resource_limits: dict[str, int] = {}


class Sandbox(ABC):
    """Abstract sandbox interface shared by local subprocess and Docker runners."""

    @abstractmethod
    async def run_python(
        self,
        files: dict[str, str],
        entrypoint: str,
        timeout_sec: float = 10.0,
        *,
        stdin_data: Optional[bytes] = None,
    ) -> SandboxResult:
        """Execute entrypoint inside an isolated directory containing files."""


def _write_files(tmp_path: Path, files: dict[str, str]) -> None:
    for rel_name, content in files.items():
        target = (tmp_path / rel_name).resolve()
        if not str(target).startswith(str(tmp_path.resolve())):
            raise ValueError(f"Unsafe relative path in sandbox files: {rel_name}")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")


def _sanitized_env(tmpdir: str) -> dict[str, str]:
    return {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONNOUSERSITE": "1",
        "PYTHONHASHSEED": "0",
        "HOME": tmpdir,
        "TMPDIR": tmpdir,
    }


class LocalSubprocessSandbox(Sandbox):
    """Local subprocess runner: strict timeout, clean temp dir, sanitized env, rlimits.

    Resource limits are applied in the child via preexec_fn before exec:
      * RLIMIT_CPU   = ceil(timeout_sec) + cpu_grace_sec (hard = soft + 1)
      * RLIMIT_AS    = memory_limit_mb MiB (address-space cap; skipped if None)
      * RLIMIT_FSIZE = file_size_limit_mb MiB
      * RLIMIT_CORE  = 0
    If the platform refuses a limit, the child logs a warning to stderr and continues.

    NOTE: this runner does NOT isolate network or filesystem access. Network/FS
    isolation requires DockerSandbox.
    """

    def __init__(
        self,
        python_executable: Optional[str] = None,
        memory_limit_mb: Optional[int] = DEFAULT_MEMORY_LIMIT_MB,
        cpu_grace_sec: int = 1,
        file_size_limit_mb: Optional[int] = DEFAULT_FILE_SIZE_LIMIT_MB,
    ) -> None:
        self.python_executable = python_executable or sys.executable
        self.memory_limit_mb = memory_limit_mb
        self.cpu_grace_sec = cpu_grace_sec
        self.file_size_limit_mb = file_size_limit_mb

    def planned_limits(self, timeout_sec: float) -> dict[str, int]:
        cpu = max(1, math.ceil(timeout_sec) + max(0, self.cpu_grace_sec))
        limits = {"cpu_soft_sec": cpu, "cpu_hard_sec": cpu + 1}
        if self.memory_limit_mb:
            limits["address_space_bytes"] = int(self.memory_limit_mb) * 1024 * 1024
        if self.file_size_limit_mb:
            limits["file_size_bytes"] = int(self.file_size_limit_mb) * 1024 * 1024
        limits["core_bytes"] = 0
        return limits

    def _make_preexec(self, limits: dict[str, int]) -> Callable[[], None]:
        def _apply(name: str, res_id: int, soft: int, hard: int) -> None:
            try:
                _, cur_hard = resource.getrlimit(res_id)
                if cur_hard != resource.RLIM_INFINITY:
                    hard = min(hard, cur_hard)
                    soft = min(soft, hard)
                resource.setrlimit(res_id, (soft, hard))
            except (ValueError, OSError) as exc:  # platform restricts this limit
                try:
                    os.write(2, f"[sandbox] could not set {name}: {exc}\n".encode())
                except OSError:
                    pass

        def _preexec() -> None:
            if resource is None:
                return
            _apply("RLIMIT_CPU", resource.RLIMIT_CPU, limits["cpu_soft_sec"], limits["cpu_hard_sec"])
            if "address_space_bytes" in limits and hasattr(resource, "RLIMIT_AS"):
                _apply(
                    "RLIMIT_AS",
                    resource.RLIMIT_AS,
                    limits["address_space_bytes"],
                    limits["address_space_bytes"],
                )
            if "file_size_bytes" in limits and hasattr(resource, "RLIMIT_FSIZE"):
                _apply(
                    "RLIMIT_FSIZE",
                    resource.RLIMIT_FSIZE,
                    limits["file_size_bytes"],
                    limits["file_size_bytes"],
                )
            _apply("RLIMIT_CORE", resource.RLIMIT_CORE, 0, 0)

        return _preexec

    async def run_python(
        self,
        files: dict[str, str],
        entrypoint: str,
        timeout_sec: float = 10.0,
        *,
        stdin_data: Optional[bytes] = None,
    ) -> SandboxResult:
        start = time.monotonic()
        limits = self.planned_limits(timeout_sec)
        with tempfile.TemporaryDirectory(prefix="swarm_sbx_") as tmpdir:
            tmp_path = Path(tmpdir)
            _write_files(tmp_path, files)

            cmd = [self.python_executable, "-I", "-S", "-B", str(tmp_path / entrypoint)]
            proc = await asyncio.create_subprocess_exec(
                *cmd,
                cwd=tmpdir,
                env=_sanitized_env(tmpdir),
                stdin=asyncio.subprocess.PIPE if stdin_data is not None else asyncio.subprocess.DEVNULL,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                preexec_fn=self._make_preexec(limits),
                start_new_session=True,
            )
            timed_out = False
            try:
                stdout_b, stderr_b = await asyncio.wait_for(
                    proc.communicate(input=stdin_data), timeout=timeout_sec
                )
            except asyncio.TimeoutError:
                timed_out = True
                stdout_b, stderr_b = b"", b""
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except (ProcessLookupError, PermissionError):
                    proc.kill()
                try:
                    await proc.communicate()
                except Exception:
                    pass

            if timed_out:
                return SandboxResult(
                    exit_code=-1,
                    stdout="",
                    stderr=f"Sandbox execution timed out after {timeout_sec:.2f}s",
                    timed_out=True,
                    duration_sec=round(time.monotonic() - start, 4),
                    sandbox_kind="local_subprocess",
                    command=cmd,
                    resource_limits=limits,
                )
            return SandboxResult(
                exit_code=proc.returncode if proc.returncode is not None else -1,
                stdout=stdout_b.decode("utf-8", errors="replace"),
                stderr=stderr_b.decode("utf-8", errors="replace"),
                timed_out=False,
                duration_sec=round(time.monotonic() - start, 4),
                sandbox_kind="local_subprocess",
                command=cmd,
                resource_limits=limits,
            )


class DockerSandbox(Sandbox):
    """Docker sandbox adapter behind the same Sandbox interface.

    Provides the network (--network=none) and filesystem (--read-only rootfs,
    read-only bind mount) isolation that LocalSubprocessSandbox does not.

    """

    def __init__(
        self,
        image: str = "python:3.12-slim",
        cpus: str = "1.0",
        memory: str = "1g",
        pids_limit: int = 64,
        docker_bin: str = "docker",
    ) -> None:
        self.image = image
        self.cpus = cpus
        self.memory = memory
        self.pids_limit = pids_limit
        self.docker_bin = docker_bin

    def build_command(self, host_dir: str, entrypoint: str, interactive: bool = False) -> list[str]:
        cmd = [self.docker_bin, "run", "--rm"]
        if interactive:
            cmd.append("-i")
        cmd += [
            "--network=none",
            "--read-only",
            "--cap-drop=ALL",
            f"--cpus={self.cpus}",
            f"--memory={self.memory}",
            f"--pids-limit={self.pids_limit}",
            "--security-opt=no-new-privileges",
            "--tmpfs",
            "/tmp:rw,noexec,nosuid,size=64m",
            "-v",
            f"{host_dir}:/work:ro",
            "-w",
            "/work",
            self.image,
            "python3",
            "-I",
            "-S",
            "-B",
            f"/work/{entrypoint}",
        ]
        return cmd

    def is_available(self) -> bool:
        return shutil.which(self.docker_bin) is not None

    async def run_python(
        self,
        files: dict[str, str],
        entrypoint: str,
        timeout_sec: float = 10.0,
        *,
        stdin_data: Optional[bytes] = None,
    ) -> SandboxResult:
        start = time.monotonic()
        with tempfile.TemporaryDirectory(prefix="swarm_docker_") as tmpdir:
            tmp_path = Path(tmpdir)
            _write_files(tmp_path, files)

            cmd = self.build_command(tmpdir, entrypoint, interactive=stdin_data is not None)
            if not self.is_available():
                return SandboxResult(
                    exit_code=127,
                    stdout="",
                    stderr=f"Docker binary '{self.docker_bin}' not found on PATH; use LocalSubprocessSandbox.",
                    timed_out=False,
                    duration_sec=round(time.monotonic() - start, 4),
                    sandbox_kind="docker",
                    command=cmd,
                )

            proc = await asyncio.create_subprocess_exec(
                *cmd,
                stdin=asyncio.subprocess.PIPE if stdin_data is not None else asyncio.subprocess.DEVNULL,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            try:
                stdout_b, stderr_b = await asyncio.wait_for(
                    proc.communicate(input=stdin_data), timeout=timeout_sec
                )
                return SandboxResult(
                    exit_code=proc.returncode if proc.returncode is not None else -1,
                    stdout=stdout_b.decode("utf-8", errors="replace"),
                    stderr=stderr_b.decode("utf-8", errors="replace"),
                    timed_out=False,
                    duration_sec=round(time.monotonic() - start, 4),
                    sandbox_kind="docker",
                    command=cmd,
                )
            except asyncio.TimeoutError:
                proc.kill()
                try:
                    await proc.communicate()
                except Exception:
                    pass
                return SandboxResult(
                    exit_code=-1,
                    stdout="",
                    stderr=f"Docker sandbox timed out after {timeout_sec:.2f}s",
                    timed_out=True,
                    duration_sec=round(time.monotonic() - start, 4),
                    sandbox_kind="docker",
                    command=cmd,
                )
