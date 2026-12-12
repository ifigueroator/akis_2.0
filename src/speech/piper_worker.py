"""Worker persistente en memoria para Piper TTS (evita recargar ONNX en cada frase)."""

import argparse
import json
import struct
import sys

from piper.voice import PiperVoice


def main() -> int:
    parser = argparse.ArgumentParser(description="Worker persistente Piper TTS")
    parser.add_argument("--model", required=True, help="Ruta al modelo .onnx de Piper")
    args = parser.parse_args()

    voice = PiperVoice.load(args.model)
    ready_line = json.dumps({"ready": True, "sample_rate": int(voice.config.sample_rate)}) + "\n"
    sys.stdout.buffer.write(ready_line.encode("utf-8"))
    sys.stdout.buffer.flush()

    while True:
        raw_line = sys.stdin.buffer.readline()
        if not raw_line:
            break
        line = raw_line.decode("utf-8", errors="ignore").strip()
        if not line:
            continue
        try:
            req = json.loads(line)
            text = str(req.get("text", "")).strip()
        except Exception:
            text = ""

        if text:
            pcm = b"".join(chunk.audio_int16_bytes for chunk in voice.synthesize(text))
        else:
            pcm = b""

        sys.stdout.buffer.write(struct.pack(">I", len(pcm)))
        if pcm:
            sys.stdout.buffer.write(pcm)
        sys.stdout.buffer.flush()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

