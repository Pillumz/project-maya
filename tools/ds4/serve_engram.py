#!/usr/bin/env python3
"""Expose only the packed layer-14 Q5_K Engram rows on loopback for a private SSH tunnel."""
import argparse
import os
import select
import socket
import socketserver
import struct
import threading
import time
from pathlib import Path

HEADER = struct.Struct('<IIQ')
OP = 0x3147454D
ROW = 176


def table(pack):
    desc = dict(line.split(' ', 1) for line in (pack / 'ds4.txt').read_text().splitlines())
    index = (pack / 'tensors.txt').read_text().splitlines()
    entry, = [line.split() for line in index if line.startswith('t layers.14.engram.embed.weight ')]
    if entry[2] != 'Q5_K' or entry[-1] != '256':
        raise ValueError('expected Q5_K rows with 256 elements')
    name, = [line.split(' ', 2)[2] for line in index if line.startswith('file ' + entry[3] + ' ')]
    path = Path(desc['model_dir']) / name
    base, size, count = map(int, entry[4:7])
    if base < 0 or count <= 0 or size != count * ROW or base + size > path.stat().st_size:
        raise ValueError('table outside GGUF shard')
    return path, base, size


class Handler(socketserver.StreamRequestHandler):
    def handle(self):
        self.request.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        server = self.server
        self.request.settimeout(server.frame_timeout)
        jobs = rows = 0
        try:
            while True:
                # A supervised relay keeps one connection per reader for its whole
                # lifetime. Allow idle time between batches, but bound partial frames.
                if server.controller_timeout and jobs:
                    self.request.settimeout(None)
                    first = self.rfile.read(1)
                    if not first:
                        return
                    self.request.settimeout(server.frame_timeout)
                    head = first + self.rfile.read(HEADER.size - 1)
                else:
                    head = self.rfile.read(HEADER.size)
                    if not head:
                        return
                op, flags, length = HEADER.unpack(head)
                if op != OP or flags or not 12 <= length <= 4 + 8 * 512 or (length - 4) % 8:
                    return
                data = self.rfile.read(length)
                if len(data) != length or struct.unpack_from('<I', data)[0] != ROW:
                    return
                out = bytearray()
                for (offset,) in struct.iter_unpack('<Q', memoryview(data)[4:]):
                    delta = offset - server.base
                    if delta < 0 or delta % ROW or delta >= server.size:
                        return
                    buf = os.pread(server.fd, ROW, offset)
                    if len(buf) != ROW:
                        return
                    out.extend(buf)
                self.request.sendall(HEADER.pack(OP, 0, len(out)) + out)
                jobs += 1
                rows += len(out) // ROW
        except (OSError, struct.error):
            return
        finally:
            with server.log_lock:
                print(f'Engram connection: batches {jobs} rows {rows} bytes {rows * ROW}', flush=True)


class Server(socketserver.ThreadingTCPServer):
    allow_reuse_address = True
    daemon_threads = True
    request_queue_size = 32
    frame_timeout = 600

    def __init__(self, port, pack, controller_timeout=0):
        self.controller_timeout = controller_timeout
        self.deadline = time.monotonic() + controller_timeout
        path, self.base, self.size = table(pack)
        super().__init__(('127.0.0.1', port), Handler)
        self.fd = os.open(path, os.O_RDONLY)
        os.posix_fadvise(self.fd, 0, 0, os.POSIX_FADV_RANDOM)
        self.capacity = threading.BoundedSemaphore(24)
        self.log_lock = threading.Lock()

    def service_actions(self):
        if self.controller_timeout:
            if time.monotonic() >= self.deadline:
                raise SystemExit('Engram controller timeout')
            if select.select([0], [], [], 0)[0]:
                beat = os.read(0, 4096)
                if not beat:
                    raise SystemExit(0)
                if beat.strip(b'\n'):
                    raise SystemExit('invalid Engram heartbeat')
                self.deadline = time.monotonic() + self.controller_timeout

    def process_request(self, request, address):
        if self.capacity.acquire(blocking=False):
            super().process_request(request, address)
        else:
            self.shutdown_request(request)

    def process_request_thread(self, request, address):
        try:
            super().process_request_thread(request, address)
        finally:
            self.capacity.release()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pack', type=Path, required=True)
    parser.add_argument('--port', type=int, required=True)
    parser.add_argument('--controller-timeout', type=int, default=0,
                        help='supervise via newline heartbeats on stdin; keep established idle readers')
    args = parser.parse_args()
    if not 0 <= args.controller_timeout <= 600:
        parser.error('controller timeout must be 0..600 seconds')
    with Server(args.port, args.pack, args.controller_timeout) as service:
        print('Engram ready', service.server_address, service.base, service.size, flush=True)
        service.serve_forever()
