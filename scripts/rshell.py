#!/usr/bin/env python3
"""Small SSH helper that avoids SFTP (broken on this host) by tunneling
file content through base64 inside an ordinary exec_command.

  python rshell.py put <local> <remote>
  python rshell.py cmd "<shell command>"
  python rshell.py get <remote> <local>
"""
import base64
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rcli


def run(cmd, timeout=180):
    c = rcli.client()
    try:
        _, so, se = c.exec_command(cmd, timeout=timeout)
        out = so.read().decode("utf-8", "replace")
        err = se.read().decode("utf-8", "replace")
        rc = so.channel.recv_exit_status()
        sys.stdout.write(out)
        if err:
            sys.stderr.write(err)
        return rc
    finally:
        c.close()


def main():
    mode = sys.argv[1]
    if mode == "put":
        local, remote_arg = sys.argv[2], sys.argv[3]
        # Git Bash rewrites argv values that start with "/" into Windows paths
        # when launching a native python.exe, so pass only a basename here.
        remote = remote_arg if remote_arg.startswith("/") else "/tmp/" + remote_arg
        data = open(local, "rb").read()
        b64 = base64.b64encode(data).decode()
        # chunk to keep single command line manageable
        chunks = [b64[i:i + 2000] for i in range(0, len(b64), 2000)]
        cmd = "rm -f %s; " % remote
        cmd += "; ".join("printf '%%s' '%s' >> %s" % (ch, remote) for ch in chunks)
        cmd += "; base64 -d %s > %s.tmp && mv %s.tmp %s && echo WROTE %s bytes" % (
            remote, remote, remote, remote, len(data)
        )
        rc = run(cmd, timeout=120)
        print("put rc", rc)
    elif mode == "get":
        remote_arg, local = sys.argv[2], sys.argv[3]
        remote = remote_arg if remote_arg.startswith("/") else "/tmp/" + remote_arg
        c = rcli.client()
        try:
            _, so, _ = c.exec_command("base64 -w0 %s" % remote, timeout=120)
            b64 = so.read().decode().strip()
        finally:
            c.close()
        open(local, "wb").write(base64.b64decode(b64))
        print("downloaded", remote, "->", local)
    else:
        rc = run(sys.argv[2], timeout=int(os.environ.get("RSH_TIMEOUT", "180")))
        sys.exit(rc)


if __name__ == "__main__":
    main()
