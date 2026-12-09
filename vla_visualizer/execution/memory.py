"""Read the Linux container's memory budget when the host exposes one."""
from pathlib import Path


def container_memory_files(mount=Path("/sys/fs/cgroup"), membership=Path("/proc/self/cgroup")):
    """Return all visible ancestor budgets, including the container's mount root."""
    try:
        lines = membership.read_text().splitlines()
    except OSError:
        return []
    budgets = []
    for line in lines:
        _, controllers, path = line.split(":", 2)
        if controllers == "":
            root, limit, usage, inactive = mount, "memory.max", "memory.current", "inactive_file"
        elif "memory" in controllers.split(","):
            root = mount / "memory"
            limit, usage, inactive = "memory.limit_in_bytes", "memory.usage_in_bytes", "total_inactive_file"
        else:
            continue
        folder = root / path.lstrip("/")
        if not folder.is_relative_to(root) or ".." in folder.parts:
            folder = root
        while folder.is_relative_to(root):
            try:
                size = int((folder / limit).read_text())
                if 0 < size < 2**60 and (folder / usage).is_file():
                    budgets.append((size, folder / usage, folder / "memory.stat", inactive))
            except (OSError, ValueError):
                pass
            if folder == root:
                break
            folder = folder.parent
    return budgets


def memory_pressure(budgets):
    """Keep room for the web app and allow Linux to reclaim inactive file cache."""
    for limit, usage, stats, key in budgets:
        try:
            current = int(usage.read_text())
            values = dict(line.split() for line in stats.read_text().splitlines())
            reclaimable = int(values.get(key, "0"))
        except (OSError, ValueError):
            continue
        reserve = min(128 * 1024**2, limit // 12)
        if current - reclaimable >= limit - reserve:
            return {"container_used_bytes": current, "inactive_file_bytes": reclaimable,
                    "container_limit_bytes": limit, "reserved_bytes": reserve}
    return {}
