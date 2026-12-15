#!/usr/bin/env python3
"""Memory and heat watchdog for GPU jobs on a unified-memory machine (GB10 / DGX Spark class).

On unified-memory systems GPU allocations come out of system RAM, and running out of it can hang the whole
machine instead of failing one process. nvidia-smi reports GPU memory as "Not Supported" there, so this
watchdog reads MemAvailable from /proc/meminfo.

It acts only on the targets you give it: a command it launches, existing process groups, or Docker containers.
It never touches any other process on the machine.

  MemAvailable < --warn-below-gib    log a warning
  MemAvailable < --kill-below-gib    stop the targets: SIGTERM, then SIGKILL after --grace-s (docker stop for
                                     containers), and exit with code 3
  GPU temp >= --pause-at-c           pause the targets (SIGSTOP / docker pause) until temp <= --resume-at-c
                                     (defaults 85 / 78 C: MSI EdgeXpert GB10 guidance is 67-78 C under sustained
                                     load and at most 85 C sustained before thermal throttling)
  --require-gib N                    preflight: refuse to launch unless N GiB plus the kill threshold are free

Usage:
  gpu_watchdog.py [options] -- CMD ...          launch CMD in its own process group and guard it
  gpu_watchdog.py [options] --container NAME    guard running containers (repeatable)
  gpu_watchdog.py [options] --pgid PGID         guard existing process groups (repeatable)

Exit codes: the guarded command's own code; 2 = preflight refused; 3 = targets stopped for low memory.
Stdlib only, so it runs with any Python 3.9+.
"""
import argparse
import datetime as dt
import json
import os
import shlex
import signal
import subprocess
import sys
import time

GIB = 1024 ** 3


def now():
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class Log:
    def __init__(self, path):
        self.fh = open(path, "a", buffering=1) if path else None

    def __call__(self, level, msg):
        line = f"{now()} {level:<5} {msg}"
        print(line, file=sys.stderr, flush=True)
        if self.fh:
            self.fh.write(line + "\n")


def mem_available_gib():
    with open("/proc/meminfo") as fh:
        for line in fh:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) * 1024 / GIB
    raise RuntimeError("MemAvailable not found in /proc/meminfo")


def gpu_stats():
    """(temperature C, utilization %, power W) of GPU 0, or Nones if nvidia-smi is unavailable."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=temperature.gpu,utilization.gpu,power.draw", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10).stdout.strip().splitlines()[0]
        vals = []
        for v in out.split(","):
            try:
                vals.append(float(v))
            except ValueError:
                vals.append(None)
        return tuple(vals[:3]) + (None,) * (3 - len(vals))
    except Exception:
        return None, None, None


class Docker:
    """Run docker directly, or through `sg docker` when the session lacks the docker group."""

    def __init__(self):
        self.via_sg = subprocess.run(["docker", "ps", "-q"], capture_output=True).returncode != 0

    def run(self, *args, timeout=120):
        if self.via_sg:
            cmd = ["sg", "docker", "-c", "docker " + " ".join(shlex.quote(a) for a in args)]
        else:
            cmd = ["docker", *args]
        return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)

    def running(self, name):
        r = self.run("inspect", "-f", "{{.State.Running}}", name, timeout=30)
        return r.returncode == 0 and r.stdout.strip() == "true"


def group_alive(pgid):
    try:
        os.killpg(pgid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--warn-below-gib", type=float, default=20.0)
    ap.add_argument("--kill-below-gib", type=float, default=12.0)
    ap.add_argument("--pause-at-c", type=float, default=85.0)
    ap.add_argument("--resume-at-c", type=float, default=78.0)
    ap.add_argument("--require-gib", type=float, default=0.0, help="preflight: free memory the job needs")
    ap.add_argument("--interval-s", type=float, default=2.0)
    ap.add_argument("--log-every-s", type=float, default=60.0)
    ap.add_argument("--grace-s", type=float, default=20.0)
    ap.add_argument("--container", action="append", default=[])
    ap.add_argument("--pgid", type=int, action="append", default=[])
    ap.add_argument("--log", help="append log lines to this file")
    ap.add_argument("--status-file", help="rewrite this JSON file with the latest reading")
    ap.add_argument("cmd", nargs=argparse.REMAINDER, help="-- CMD ... to launch and guard")
    a = ap.parse_args()
    cmd = a.cmd[1:] if a.cmd[:1] == ["--"] else a.cmd
    log = Log(a.log)
    if not (cmd or a.container or a.pgid):
        ap.error("give a command after --, or --container / --pgid targets")
    if a.kill_below_gib >= a.warn_below_gib or a.resume_at_c >= a.pause_at_c:
        ap.error("need kill < warn and resume < pause")

    avail = mem_available_gib()
    if cmd and a.require_gib and avail < a.require_gib + a.kill_below_gib:
        log("ERROR", f"preflight refused: {avail:.1f} GiB available, job needs {a.require_gib:.1f} GiB "
                     f"plus the {a.kill_below_gib:.1f} GiB floor")
        return 2

    docker = Docker() if a.container else None
    pgids = list(a.pgid)
    child = None
    if cmd:
        child = subprocess.Popen(cmd, start_new_session=True)
        pgids.append(child.pid)
        log("INFO", f"launched pgid {child.pid}: {' '.join(shlex.quote(c) for c in cmd)}")
    log("INFO", f"guarding pgids={pgids} containers={a.container}; warn<{a.warn_below_gib} GiB, "
                f"kill<{a.kill_below_gib} GiB, pause>={a.pause_at_c} C, resume<={a.resume_at_c} C")

    state = {"paused": False, "stopped": False}

    def pause(on):
        for g in pgids:
            if group_alive(g):
                os.killpg(g, signal.SIGSTOP if on else signal.SIGCONT)
        for c in a.container:
            docker.run("pause" if on else "unpause", c)
        state["paused"] = on

    def stop(reason):
        log("ERROR" if reason.startswith("low memory") else "INFO", f"stopping targets: {reason}")
        if state["paused"]:
            pause(False)
        for c in a.container:
            docker.run("stop", "-t", str(int(a.grace_s)), c, timeout=a.grace_s + 60)
        for g in pgids:
            if group_alive(g):
                os.killpg(g, signal.SIGTERM)
        deadline = time.time() + a.grace_s
        while time.time() < deadline and any(group_alive(g) for g in pgids):
            if child:
                child.poll()
            time.sleep(0.5)
        for g in pgids:
            if group_alive(g):
                log("WARN", f"pgid {g} ignored SIGTERM; sending SIGKILL")
                os.killpg(g, signal.SIGKILL)
        if child:
            try:
                child.wait(timeout=10)
            except subprocess.TimeoutExpired:
                pass
        state["stopped"] = True

    def on_signal(signum, _frame):
        # Stopping the watchdog must not leave a launched job running unguarded.
        if cmd:
            stop(f"watchdog received signal {signum}")
        elif state["paused"]:
            # Nor leave an attached job frozen by a heat pause.
            log("INFO", f"received signal {signum} while paused: resuming targets before exit")
            pause(False)
        sys.exit(130 if signum == signal.SIGINT else 143)

    signal.signal(signal.SIGTERM, on_signal)
    signal.signal(signal.SIGINT, on_signal)

    last_log = last_warn = 0.0
    rc = 0
    while True:
        avail = mem_available_gib()
        temp, util, power = gpu_stats()
        action = "ok"
        if avail < a.kill_below_gib:
            stop(f"low memory: {avail:.1f} GiB available < {a.kill_below_gib} GiB floor")
            rc, action = 3, "stopped_low_memory"
        elif avail < a.warn_below_gib and time.time() - last_warn > 30:
            log("WARN", f"memory getting low: {avail:.1f} GiB available")
            last_warn, action = time.time(), "warn_low_memory"
        if not state["stopped"] and temp is not None:
            if not state["paused"] and temp >= a.pause_at_c:
                log("WARN", f"GPU at {temp:.0f} C >= {a.pause_at_c} C: pausing targets")
                pause(True)
                action = "paused_heat"
            elif state["paused"] and temp <= a.resume_at_c:
                log("INFO", f"GPU back to {temp:.0f} C: resuming targets")
                pause(False)
                action = "resumed"
            elif state["paused"]:
                # Re-assert the pause: another guard on the same job may have resumed it in the meantime.
                for g in pgids:
                    if group_alive(g):
                        os.killpg(g, signal.SIGSTOP)
        if time.time() - last_log >= a.log_every_s or action != "ok":
            if action == "ok":
                log("INFO", f"mem_available={avail:.1f} GiB gpu_temp={temp} C util={util}% power={power} W"
                            f"{' (paused)' if state['paused'] else ''}")
                last_log = time.time()
            if a.status_file:
                tmp = a.status_file + ".tmp"
                with open(tmp, "w") as fh:
                    json.dump({"ts": now(), "mem_available_gib": round(avail, 2), "gpu_temp_c": temp,
                               "gpu_util_pct": util, "gpu_power_w": power, "paused": state["paused"],
                               "action": action, "pgids": pgids, "containers": a.container}, fh)
                os.replace(tmp, a.status_file)
        if state["stopped"]:
            break
        if child and child.poll() is not None:
            rc = child.returncode
            log("INFO", f"guarded command exited with code {rc}")
            break
        if not child:
            alive = [g for g in pgids if group_alive(g)] + [c for c in a.container if docker.running(c)]
            if not alive:
                log("INFO", "all guarded targets have exited")
                break
        time.sleep(a.interval_s)
    return rc


if __name__ == "__main__":
    sys.exit(main())
