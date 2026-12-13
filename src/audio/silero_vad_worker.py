"""Worker persistente en memoria para Silero VAD ONNX (512 muestras @ 16 kHz)."""

import argparse
import json
import struct
import sys

import numpy as np
import onnxruntime as ort


def main() -> int:
    parser = argparse.ArgumentParser(description="Worker Silero VAD ONNX")
    parser.add_argument("--model", required=True, help="Ruta a silero_vad.onnx")
    args = parser.parse_args()

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(args.model, sess_options=opts, providers=["CPUExecutionProvider"])

    state = np.zeros((2, 1, 128), dtype=np.float32)
    ctx = np.zeros(64, dtype=np.float32)
    sr_arr = np.array(16000, dtype=np.int64)
    buf = np.zeros(0, dtype=np.float32)

    sys.stdout.buffer.write((json.dumps({"ready": True}) + "\n").encode("utf-8"))
    sys.stdout.buffer.flush()

    while True:
        hdr = sys.stdin.buffer.read(4)
        if not hdr or len(hdr) < 4:
            break
        (pcm_len,) = struct.unpack(">I", hdr)
        pcm = sys.stdin.buffer.read(pcm_len) if pcm_len > 0 else b""
        if not pcm:
            sys.stdout.buffer.write(b"0.0\n")
            sys.stdout.buffer.flush()
            continue

        samples = np.frombuffer(pcm[: len(pcm) - (len(pcm) % 2)], dtype=np.int16).astype(np.float32) / 32768.0
        buf = np.concatenate([buf, samples])
        if buf.size < 512:
            max_prob = 0.0
        else:
            chunk = buf[-512:]
            buf = chunk
            inp = np.concatenate([ctx, chunk])[np.newaxis, :]
            ctx = chunk[-64:]
            out, state = sess.run(None, {"input": inp, "state": state, "sr": sr_arr})
            max_prob = float(out[0][0])

        sys.stdout.buffer.write(f"{max_prob:.4f}\n".encode("utf-8"))
        sys.stdout.buffer.flush()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

