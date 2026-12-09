"""실제 실행 환경과 시간을 기록한다. OS에 따라 확인할 수 없는 값은 null로 남긴다."""
import hashlib
import json
import os
import platform
import sys
import time
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def system_value(path, prefix):
    try:
        lines = Path(path).read_text().splitlines()
    except (OSError, UnicodeError):
        return None
    return next((line.split(":", 1)[1].strip() for line in lines if line.startswith(prefix)), None)


def started():
    return time.perf_counter(), datetime.now(timezone.utc).isoformat()


def record_run(output, started_at, design, source_names):
    tick, start = started_at
    try:
        os_name = platform.freedesktop_os_release().get("PRETTY_NAME",platform.system())
    except (OSError, AttributeError):
        os_name = platform.system()
    ram = system_value("/proc/meminfo", "MemTotal:")
    files = [ROOT / name for name in source_names]
    files += [ROOT / "data" / name for name in ("catalog.csv", "cpi_kr.csv")]
    data = dict(design=design, start_utc=start, end_utc=datetime.now(timezone.utc).isoformat(),
                elapsed_seconds=time.perf_counter()-tick, os=os_name, kernel=platform.release(),
                machine=platform.machine(), cpu_model=system_value("/proc/cpuinfo","model name") or platform.processor() or None,
                logical_cpus=os.cpu_count(), accessible_cpus=len(os.sched_getaffinity(0)) if hasattr(os,"sched_getaffinity") else os.cpu_count(),
                ram_gib=round(int(ram.split()[0])/1024**2,2) if ram else None,
                gpu_used=False, python=sys.version.split()[0],
                packages={name:version(name) for name in ("numpy","scipy","matplotlib")},
                sha256={str(f.relative_to(ROOT)):file_hash(f) for f in files},
                result_files=sorted(f.name for f in Path(output).iterdir() if f.is_file()))
    (Path(output)/"metadata.json").write_text(json.dumps(data, ensure_ascii=False, indent=2),encoding="utf-8")
    return data
