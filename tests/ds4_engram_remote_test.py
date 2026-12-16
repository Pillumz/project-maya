import subprocess
import sys
import tempfile
import threading
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools/ds4'))
from serve_engram import Server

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
