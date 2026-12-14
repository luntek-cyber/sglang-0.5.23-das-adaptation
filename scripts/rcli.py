import argparse
import os
import sys

import paramiko

HOST = os.environ.get("SGLANG_SSH_HOST", "")
PORT = int(os.environ.get("SGLANG_SSH_PORT", "22"))
USER = os.environ.get("SGLANG_SSH_USER", "")
PASS = os.environ.get("SGLANG_SSH_PASS", "")


def client():
    c = paramiko.SSHClient()
    c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    c.connect(HOST, port=PORT, username=USER, password=PASS, timeout=30)
    return c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cmd", help="remote shell command")
    ap.add_argument("--put", nargs=2, metavar=("LOCAL", "REMOTE"))
    ap.add_argument("--get", nargs=2, metavar=("REMOTE", "LOCAL"))
    ap.add_argument("--timeout", type=int, default=180)
    args = ap.parse_args()

    c = client()
    try:
        if args.put:
            local, remote = args.put
            sftp = c.open_sftp()
            sftp.put(local, remote)
            sftp.close()
            print("uploaded", local, "->", remote)
            return
        if args.get:
            remote, local = args.get
            sftp = c.open_sftp()
            sftp.get(remote, local)
            sftp.close()
            print("downloaded", remote, "->", local)
            return
        if not args.cmd:
            print("nothing to do", file=sys.stderr)
            sys.exit(2)
        stdin, stdout, stderr = c.exec_command(args.cmd, timeout=args.timeout)
        out = stdout.read().decode("utf-8", "replace")
        err = stderr.read().decode("utf-8", "replace")
        rc = stdout.channel.recv_exit_status()
        sys.stdout.write(out)
        sys.stderr.write(err)
        sys.exit(rc)
    finally:
        c.close()


if __name__ == "__main__":
    main()
