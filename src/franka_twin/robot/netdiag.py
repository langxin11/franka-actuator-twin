"""Read-only host network diagnostics for 1 kHz Franka FCI links.

All checks inspect local kernel state (routing table, ``/sys/class/net``,
``ethtool --show-eee``, and ``/proc/net/tcp``) without modifying NIC settings
or opening any connection to the robot.
"""

from __future__ import annotations

import ipaddress
import re
import shutil
import socket
import struct
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from franka_twin.robot.safety import LOOPBACK_HOSTS

CheckStatus = Literal["OK", "WARN", "Info"]

_DEV_RE = re.compile(r"\bdev\s+(\S+)")
_SRC_RE = re.compile(r"\bsrc\s+(\S+)")
_EEE_RE = re.compile(r"EEE status:\s*(.+)", re.IGNORECASE)


@dataclass(frozen=True)
class FCINetworkReport:
    """Read-only summary of local NIC and Desk-traffic readiness for an FCI host."""

    host: str
    resolved_ip: str | None
    interface: str | None
    src_ip: str | None
    carrier: bool | None
    speed_mbps: int | None
    duplex: str | None
    eee_status: str | None
    desk_https_connections: int | None
    rows: tuple[tuple[str, CheckStatus, str], ...]
    warnings: tuple[str, ...]


def _is_loopback(host: str) -> bool:
    if host.strip().lower() in LOOPBACK_HOSTS:
        return True
    try:
        return ipaddress.ip_address(host.strip()).is_loopback
    except ValueError:
        return False


def _resolve_ipv4(host: str) -> str | None:
    try:
        addr = ipaddress.ip_address(host.strip())
        return str(addr) if isinstance(addr, ipaddress.IPv4Address) else None
    except ValueError:
        pass
    try:
        return socket.gethostbyname(host.strip())
    except OSError:
        return None


def _lookup_route(target_ip: str) -> tuple[str | None, str | None]:
    ip_bin = shutil.which("ip")
    if not ip_bin:
        return None, None
    try:
        proc = subprocess.run(
            [ip_bin, "-o", "route", "get", target_ip],
            capture_output=True,
            text=True,
            timeout=2.0,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None, None
    if proc.returncode != 0:
        return None, None
    line = proc.stdout.strip().splitlines()[0] if proc.stdout.strip() else ""
    dev_m = _DEV_RE.search(line)
    src_m = _SRC_RE.search(line)
    return (dev_m.group(1) if dev_m else None, src_m.group(1) if src_m else None)


def _read_sysfs_text(path: Path) -> str | None:
    try:
        return path.read_text(encoding="utf-8").strip()
    except OSError:
        return None


def _read_eee_status(interface: str) -> str | None:
    ethtool_bin = shutil.which("ethtool")
    if not ethtool_bin:
        return None
    try:
        proc = subprocess.run(
            [ethtool_bin, "--show-eee", interface],
            capture_output=True,
            text=True,
            timeout=2.0,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0:
        return "unsupported"
    match = _EEE_RE.search(proc.stdout)
    return match.group(1).strip() if match else None


def count_established_tcp_connections(
    remote_ipv4: str, remote_port: int, *, proc_net_tcp: Path = Path("/proc/net/tcp")
) -> int | None:
    """Count ESTABLISHED IPv4 TCP sockets to ``remote_ipv4:remote_port`` from procfs."""
    try:
        packed = socket.inet_aton(remote_ipv4)
    except OSError:
        return None
    # Linux /proc/net/tcp stores IPv4 addresses in host-endian 32-bit hex (little-endian on x86).
    ip_hex = f"{struct.unpack('=I', packed)[0]:08X}"
    port_hex = f"{int(remote_port):04X}"
    target = f"{ip_hex}:{port_hex}"
    try:
        lines = proc_net_tcp.read_text(encoding="utf-8").splitlines()
    except OSError:
        return None
    count = 0
    for line in lines[1:]:
        parts = line.split()
        if len(parts) >= 4 and parts[2].upper() == target and parts[3].upper() == "01":
            count += 1
    return count


def inspect_fci_network(
    host: str,
    *,
    sys_net_root: Path = Path("/sys/class/net"),
    proc_net_tcp: Path = Path("/proc/net/tcp"),
) -> FCINetworkReport:
    """Inspect local Linux NIC speed, EEE, and active Desk HTTPS sessions for ``host``."""
    if _is_loopback(host):
        return FCINetworkReport(
            host=host,
            resolved_ip=host,
            interface="lo",
            src_ip=host,
            carrier=True,
            speed_mbps=None,
            duplex=None,
            eee_status=None,
            desk_https_connections=0,
            rows=(("FCI network", "Info", "Loopback host; physical NIC checks skipped"),),
            warnings=(),
        )

    if sys.platform != "linux":
        return FCINetworkReport(
            host=host,
            resolved_ip=_resolve_ipv4(host),
            interface=None,
            src_ip=None,
            carrier=None,
            speed_mbps=None,
            duplex=None,
            eee_status=None,
            desk_https_connections=None,
            rows=(
                (
                    "FCI network",
                    "Info",
                    f"Read-only NIC inspection requires Linux ({sys.platform})",
                ),
            ),
            warnings=(),
        )

    resolved_ip = _resolve_ipv4(host)
    if resolved_ip is None:
        msg = f"Could not resolve IPv4 address for {host!r}"
        return FCINetworkReport(
            host=host,
            resolved_ip=None,
            interface=None,
            src_ip=None,
            carrier=None,
            speed_mbps=None,
            duplex=None,
            eee_status=None,
            desk_https_connections=None,
            rows=(("FCI route", "WARN", msg),),
            warnings=(msg,),
        )

    iface, src_ip = _lookup_route(resolved_ip)
    rows: list[tuple[str, CheckStatus, str]] = []
    warnings: list[str] = []

    if iface is None:
        msg = f"No route found to {resolved_ip}"
        rows.append(("FCI route", "WARN", msg))
        warnings.append(msg)
        carrier = None
        speed_mbps = None
        duplex = None
        eee_status = None
    else:
        rows.append(("FCI route", "OK", f"{resolved_ip} via {iface} (src {src_ip or '?'})"))
        iface_dir = sys_net_root / iface
        carrier_raw = _read_sysfs_text(iface_dir / "carrier")
        carrier = None if carrier_raw is None else carrier_raw == "1"
        speed_raw = _read_sysfs_text(iface_dir / "speed")
        try:
            speed_val = int(speed_raw) if speed_raw is not None else None
            speed_mbps = speed_val if (speed_val is not None and speed_val > 0) else None
        except ValueError:
            speed_mbps = None
        duplex = _read_sysfs_text(iface_dir / "duplex")

        if carrier is False:
            msg = f"No carrier on {iface}; check cable connection to robot control box"
            rows.append(("Link speed", "WARN", msg))
            warnings.append(msg)
        elif speed_mbps is None:
            rows.append(("Link speed", "Info", f"Unable to read speed on {iface}"))
        elif speed_mbps < 1000:
            msg = (
                f"{iface} link downshifted to {speed_mbps} Mb/s ({duplex or 'unknown'}); "
                "1000 Mb/s required for 1 kHz FCI (check/replace 8-wire Cat5e/Cat6 cable)"
            )
            rows.append(("Link speed", "WARN", msg))
            warnings.append(msg)
        else:
            rows.append(("Link speed", "OK", f"{speed_mbps} Mb/s ({duplex or 'unknown'} duplex)"))

        eee_status = _read_eee_status(iface)
        if eee_status is None:
            rows.append(("NIC EEE", "Info", f"ethtool unavailable or EEE unreadable on {iface}"))
        elif eee_status == "unsupported":
            rows.append(("NIC EEE", "Info", f"EEE not exposed on {iface}"))
        elif "disabled" in eee_status.lower():
            rows.append(("NIC EEE", "OK", eee_status))
        else:
            msg = f"{eee_status} on {iface}; run: sudo ethtool --set-eee {iface} eee off"
            rows.append(("NIC EEE", "WARN", msg))
            warnings.append(msg)

    desk_conns = count_established_tcp_connections(resolved_ip, 443, proc_net_tcp=proc_net_tcp)
    if desk_conns is None:
        rows.append(("Franka Desk :443", "Info", "Unable to inspect /proc/net/tcp"))
    elif desk_conns > 0:
        msg = (
            f"{desk_conns} active TCP connection(s) to {resolved_ip}:443; "
            "close Desk browser tabs after activating FCI to avoid 3–5 ms periodic stalls"
        )
        rows.append(("Franka Desk :443", "WARN", msg))
        warnings.append(msg)
    else:
        rows.append(
            ("Franka Desk :443", "OK", f"0 active HTTPS/WebSocket sessions to {resolved_ip}:443")
        )

    return FCINetworkReport(
        host=host,
        resolved_ip=resolved_ip,
        interface=iface,
        src_ip=src_ip,
        carrier=carrier,
        speed_mbps=speed_mbps,
        duplex=duplex,
        eee_status=eee_status,
        desk_https_connections=desk_conns,
        rows=tuple(rows),
        warnings=tuple(warnings),
    )
