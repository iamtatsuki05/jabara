"""Throwaway probe: where does a 2-process torchrun launch of tests/jabara/hf_ddp.py spend its time on this runner."""

import json
import os
import socket
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "tests" / "jabara" / "hf_ddp.py"
T0 = time.monotonic()
LABEL = sys.argv[1]


def log(msg: str) -> None:
    print(f"[{time.monotonic() - T0:7.1f}] {LABEL} {msg}", flush=True)


LOOKUP = r"""
import socket, sys, time
kind, arg = sys.argv[1], sys.argv[2]
t = time.monotonic()
try:
    if kind == 'getfqdn': r = socket.getfqdn(arg)
    elif kind == 'gethostbyaddr': r = socket.gethostbyaddr(arg)
    elif kind == 'getaddrinfo': r = sorted({a[4][0] for a in socket.getaddrinfo(arg, None)})
    elif kind == 'gethostbyname': r = socket.gethostbyname(arg)
    elif kind == 'getnameinfo': r = socket.getnameinfo((arg, 80), 0)
except Exception as e:
    r = f'{type(e).__name__}: {e}'
print(f'{time.monotonic() - t:.2f}s {r!r}')
"""


def sh(cmd: str) -> None:
    t = time.monotonic()
    done = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    log(f"$ {cmd} [{time.monotonic() - t:.1f}s]\n{done.stdout}{done.stderr}".rstrip())


def lookups() -> None:
    name = socket.gethostname()
    short = name.split(".")[0]
    log(f"gethostname -> {name!r}")
    calls = [
        ("getfqdn", name),
        ("getaddrinfo", name),
        ("getaddrinfo", short),
        ("gethostbyname", name),
        ("gethostbyaddr", name),
        ("gethostbyaddr", "127.0.0.1"),
        ("gethostbyaddr", "::1"),
        ("getaddrinfo", "localhost"),
    ]
    for kind, arg in calls:
        t = time.monotonic()
        try:
            out = subprocess.run(
                [sys.executable, "-c", LOOKUP, kind, arg], capture_output=True, text=True, timeout=150
            ).stdout.strip()
        except subprocess.TimeoutExpired:
            out = "TIMEOUT after 150 s"
        log(f"LOOKUP {kind}({arg}) -> {out} [wall {time.monotonic() - t:.1f}s]")


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def pump(stream, tag: str, start: float, lines: list) -> None:
    for line in stream:
        lines.append(line)
        print(f"  {tag} +{time.monotonic() - start:6.1f} {line.rstrip()[:400]}", flush=True)


def launch(what: str, wrapper: bool = False, stacks: float = 25) -> None:
    out = Path(tempfile.mkdtemp()) / "full"
    env = {
        **os.environ,
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "GLOO_SOCKET_IFNAME": "lo0",
    }
    head = [sys.executable, str(ROOT / "probe" / "nofqdn.py")] if wrapper else [sys.executable, "-m", "torch.distributed.run"]
    cmd = [*head, "--nproc_per_node=2", "--master_addr=127.0.0.1", f"--master_port={free_port()}", str(SCRIPT),
           str(out), f"--stacks-after={stacks}", "--delta", "--limit=2"]
    log(f"LAUNCH {what} start")
    start = time.monotonic()
    p = subprocess.Popen(cmd, cwd=out.parent, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    o: list = []
    e: list = []
    threads = [threading.Thread(target=pump, args=(p.stdout, "O", start, o)),
               threading.Thread(target=pump, args=(p.stderr, "E", start, e))]
    for t in threads:
        t.start()
    try:
        rc = p.wait(timeout=600)
    except subprocess.TimeoutExpired:
        p.terminate()
        rc = p.wait()
    for t in threads:
        t.join()
    wall = time.monotonic() - start
    stages = {}
    for line in o:
        if line.startswith('{"rank"'):
            ev = json.loads(line)
            if "at" in ev:
                stages.setdefault(ev["at"], []).append(ev["t"])
    log(f"LAUNCH {what} rc={rc} wall={wall:.1f}s stages={stages}")


def lightning() -> None:
    t = time.monotonic()
    done = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", str(ROOT / "tests/jabara/test_lightning.py"),
         "-k", "ddp", "--durations=3"], cwd=ROOT, capture_output=True, text=True,
        env={**os.environ, "OMP_NUM_THREADS": "1"},
    )
    log(f"LIGHTNING rc={done.returncode} wall={time.monotonic() - t:.1f}s\n{done.stdout[-1500:]}")


if __name__ == "__main__":
    for step in sys.argv[2:]:
        if step == "info":
            for c in ["hostname", "hostname -s", "scutil --get HostName", "scutil --get LocalHostName",
                      "scutil --get ComputerName", "cat /etc/hosts", "scutil --dns | head -30", "ifconfig lo0",
                      "sw_vers"]:
                sh(c)
        elif step == "diag":
            for c in ["cat /etc/resolv.conf", "networksetup -listallnetworkservices", "ls -la /etc/resolver",
                      "dig -x 127.0.0.1 +time=5 +tries=1 | grep -E 'status|SERVER|Query time|timed out'",
                      "dig -x 127.0.0.1 @1.1.1.1 +time=5 +tries=1 | grep -E 'status|SERVER|Query time|timed out'",
                      "dig example.com +time=5 +tries=1 | grep -E 'status|SERVER|Query time|timed out'",
                      "dscacheutil -q host -a ip_address 127.0.0.1"]:
                sh(c)
        elif step == "sample":
            t = time.monotonic()
            q = subprocess.Popen([sys.executable, "-c", LOOKUP, "gethostbyaddr", "127.0.0.1"], stdout=subprocess.PIPE, text=True)
            time.sleep(8)
            sh(f"sample {q.pid} 2 2>/dev/null | sed -n '/Call graph/,/Total number/p' | head -80")
            log(f"sampled lookup -> {q.communicate()[0].strip()} [wall {time.monotonic() - t:.1f}s]")
            sh("log show --last 50s --info --debug --predicate 'process == \"mDNSResponder\"' | tail -60")
            sh("pgrep -lf mDNSResponder; launchctl print system/com.apple.mDNSResponder | head -15")
        elif step == "mdnslog":
            import re
            for kind, arg in [("gethostbyaddr", "127.0.0.1"), ("getaddrinfo", socket.gethostname())]:
                t = time.monotonic()
                q = subprocess.Popen([sys.executable, "-c", LOOKUP, kind, arg], stdout=subprocess.PIPE, text=True)
                res = q.communicate()[0].strip()
                log(f"{kind}({arg}) pid {q.pid} -> {res} [wall {time.monotonic() - t:.1f}s]")
                text = subprocess.run(["log", "show", "--last", f"{int(time.monotonic() - t) + 5}s", "--info",
                                       "--debug", "--predicate", 'process == "mDNSResponder"'],
                                      capture_output=True, text=True).stdout.splitlines()
                rids = {m for line in text if f"PID[{q.pid}]" in line or f"client pid: {q.pid} " in line
                        for m in re.findall(r"\[(R\d+)", line)}
                qids = {m for line in text for r in rids if f"[{r}->" in line for m in re.findall(rf"\[{r}->(Q\d+)\]", line)}
                keys = [f"[{r}]" for r in rids] + [f"[{r}->" for r in rids] + [f"{q}]" for q in qids]
                keys += [f"PID[{q.pid}]", f"pid: {q.pid} "]
                hits = [line[11:] for line in text if any(k in line for k in keys)]
                log(f"mDNSResponder lines for pid {q.pid}: {len(hits)} (requests {sorted(rids)}, questions {sorted(qids)})")
                print("\n".join(hits[:80]), flush=True)
            sh("launchctl list | grep -i mdns")
        elif step == "quick":
            name = socket.gethostname()
            for kind, arg in [("gethostbyaddr", "127.0.0.1"), ("getnameinfo", "127.0.0.1"), ("getfqdn", name), ("gethostbyaddr", "::1")]:
                t = time.monotonic()
                try:
                    out = subprocess.run([sys.executable, "-c", LOOKUP, kind, arg], capture_output=True, text=True,
                                         timeout=150).stdout.strip()
                except subprocess.TimeoutExpired:
                    out = "TIMEOUT"
                log(f"LOOKUP {kind}({arg}) -> {out} [wall {time.monotonic() - t:.1f}s]")
        elif step == "lookups":
            lookups()
        elif step == "launch":
            launch("torchrun")
        elif step == "launch3":
            for _ in range(3):
                launch("torchrun")
        elif step == "wrapper3":
            for _ in range(3):
                launch("torchrun-with-getfqdn-replaced", wrapper=True)
        elif step == "launch-wrapper":
            launch("torchrun-with-getfqdn-replaced", wrapper=True)
        elif step == "lightning":
            lightning()
