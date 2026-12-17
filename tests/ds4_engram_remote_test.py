import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools/ds4'))
from serve_engram import HEADER, OP, ROW, Server

with tempfile.TemporaryDirectory() as tmp:
    d = Path(tmp)
    (d / 'ds4.txt').write_text(f'model_dir {d}\n')
    (d / 'tensors.txt').write_text('file 6 test.gguf\nt layers.14.engram.embed.weight Q5_K 6 192 174416 991 256\n')
    (d / 'test.gguf').write_bytes(bytes(i % 251 for i in range(192 + 176 * 991)))
    with Server(0, d) as server:
        t = threading.Thread(target=server.serve_forever)
        t.start()
        try:
            subprocess.run([sys.argv[1], str(server.server_address[1])], timeout=12, check=True)
        finally:
            server.shutdown()
            t.join()

    # Supervised readers must survive an idle chat without relaxing the deadline
    # for an incomplete frame. handle_request leaves stdin to the test runner.
    with Server(0, d, controller_timeout=5) as server:
        server.frame_timeout = .2
        server.timeout = 3
        t = threading.Thread(target=server.handle_request)
        t.start()
        with socket.create_connection(server.server_address, timeout=3) as sock, sock.makefile('rb') as stream:
            request = HEADER.pack(OP, 0, 12) + struct.pack('<IQ', ROW, 192)
            for i in range(2):
                if i:
                    time.sleep(.5)
                sock.sendall(request)
                assert stream.read(HEADER.size) == HEADER.pack(OP, 0, ROW)
                assert stream.read(ROW) == (d / 'test.gguf').read_bytes()[192:192 + ROW]
            sock.sendall(request[:1])
            assert stream.read(1) == b''
        t.join(timeout=3)
        assert not t.is_alive()
