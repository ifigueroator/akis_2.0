"""Worker persistente en memoria para STT híbrido (Encoder Whisper en NPU RKNN + Decoder ONNX)."""

import argparse
import json
import os
import struct
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import onnxruntime as ort
from rknnlite.api import RKNNLite


def _bytes_to_unicode() -> Dict[int, str]:
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, [chr(c) for c in cs]))


class WhisperRknnEngine:
    """Mantiene cargado encoder.rknn en NPU y decoders ONNX en CPU."""

    def __init__(self, model_dir: Path) -> None:
        self.model_dir = model_dir
        self.mel_filters = np.loadtxt(str(model_dir / "mel_80_filters.txt"), dtype=np.float32).reshape(80, 201)
        self.window = np.hanning(401)[:-1].astype(np.float32)

        tok_data = json.loads((model_dir / "tokenizer.json").read_text(encoding="utf-8"))
        self.id_to_tok: Dict[int, str] = {int(v): k for k, v in tok_data["model"]["vocab"].items()}
        self.tok_to_id: Dict[str, int] = dict(tok_data["model"]["vocab"])
        for item in tok_data.get("added_tokens", []):
            self.id_to_tok[int(item["id"])] = item["content"]
            self.tok_to_id[item["content"]] = int(item["id"])

        b2u = _bytes_to_unicode()
        self.u2b = {v: k for k, v in b2u.items()}

        self.sot_id = self.tok_to_id["<|startoftranscript|>"]
        self.sop_id = self.tok_to_id.get("<|startofprev|>")
        self.transcribe_id = self.tok_to_id["<|transcribe|>"]
        self.notimestamps_id = self.tok_to_id["<|notimestamps|>"]
        self.eot_id = self.tok_to_id["<|endoftext|>"]
        self.prompt_ids = self._encode_prompt("Robot, AKIS, Odonato, qué día es hoy, qué día cae, recuerda, sí, no.")

        self.rknn = RKNNLite(verbose=False)
        if self.rknn.load_rknn(str(model_dir / "encoder.rknn")) != 0:
            raise RuntimeError("No se pudo cargar encoder.rknn")
        if self.rknn.init_runtime(core_mask=RKNNLite.NPU_CORE_0) != 0:
            raise RuntimeError("No se pudo inicializar runtime NPU para encoder.rknn")

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 4
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
        self.dec0 = ort.InferenceSession(
            str(model_dir / "decoder_model.onnx"),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
        self.dec1 = ort.InferenceSession(
            str(model_dir / "decoder_with_past_model.onnx"),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
        self.dec0_out_names = [o.name for o in self.dec0.get_outputs()]
        self.dec1_in_names = [i.name for i in self.dec1.get_inputs()]
        self.dec1_out_names = [o.name for o in self.dec1.get_outputs()]

    def _log_mel(self, audio_pcm: bytes, sample_rate: int) -> np.ndarray:
        wav = np.frombuffer(audio_pcm, dtype=np.int16).astype(np.float32) / 32768.0
        if sample_rate != 16000 and len(wav) > 0:
            n_out = int(len(wav) * 16000 / sample_rate)
            wav = np.interp(np.linspace(0, len(wav) - 1, n_out), np.arange(len(wav)), wav).astype(np.float32)
        if len(wav) > 0:
            wav = wav - float(np.mean(wav))
            peak = float(np.max(np.abs(wav)))
            if 0.008 < peak < 0.45:
                wav = wav * (0.55 / peak)

        n_samples = 480000
        if len(wav) > n_samples:
            wav = wav[:n_samples]
        elif len(wav) < n_samples:
            wav = np.pad(wav, (0, n_samples - len(wav)))

        padded = np.pad(wav, (200, 200), mode="reflect")
        frames = np.lib.stride_tricks.sliding_window_view(padded, 400)[::160][:3000]
        mag = np.abs(np.fft.rfft(frames * self.window, axis=1)) ** 2
        log_spec = np.log10(np.maximum(self.mel_filters @ mag.T, 1e-10))
        log_spec = np.maximum(log_spec, log_spec.max() - 8.0)
        return ((log_spec + 4.0) / 4.0)[np.newaxis, :, :].astype(np.float32)

    def _encode_prompt(self, text: str) -> List[int]:
        if self.sop_id is None or not text:
            return []
        b2u = _bytes_to_unicode()
        u_str = "".join(b2u[b] for b in text.encode("utf-8"))
        ids: List[int] = []
        i = 0
        while i < len(u_str):
            best = None
            for j in range(min(len(u_str), i + 16), i, -1):
                sub = u_str[i:j]
                if sub in self.tok_to_id:
                    best = self.tok_to_id[sub]
                    i = j
                    break
            if best is None:
                i += 1
            else:
                ids.append(best)
        return ids

    def _decode_tokens(self, ids: List[int]) -> str:
        toks = [self.id_to_tok[i] for i in ids if i in self.id_to_tok and not self.id_to_tok[i].startswith("<|")]
        raw = bytearray([self.u2b[ch] for tok in toks for ch in tok if ch in self.u2b])
        return raw.decode("utf-8", errors="replace").strip()

    def transcribe(self, audio_pcm: bytes, sample_rate: int = 16000, language: str = "es") -> str:
        if not audio_pcm:
            return ""
        mel = self._log_mel(audio_pcm, sample_rate)
        enc_hidden = self.rknn.inference(inputs=[mel], data_format="nchw")[0]

        lang_tok = self.tok_to_id.get(f"<|{language}|>", self.tok_to_id.get("<|es|>", self.sot_id))
        prefix = ([self.sop_id] + self.prompt_ids) if (self.sop_id is not None and self.prompt_ids) else []
        prompt = prefix + [self.sot_id, lang_tok, self.transcribe_id, self.notimestamps_id]
        outs = self.dec0.run(
            None,
            {
                "input_ids": np.array([prompt], dtype=np.int64),
                "encoder_hidden_states": enc_hidden,
            },
        )
        past = {
            name.replace("present.", "past_key_values."): val
            for name, val in zip(self.dec0_out_names[1:], outs[1:])
        }

        generated: List[int] = []
        next_tok = int(np.argmax(outs[0][0, -1]))
        repeat_count = 0
        last_tok = -1
        for _ in range(96):
            if next_tok == self.eot_id:
                break
            if next_tok == last_tok:
                repeat_count += 1
                if repeat_count >= 4:
                    break
            else:
                repeat_count = 0
            last_tok = next_tok
            generated.append(next_tok)

            feed = {"input_ids": np.array([[next_tok]], dtype=np.int64)}
            for k in self.dec1_in_names[1:]:
                feed[k] = past[k]
            outs = self.dec1.run(None, feed)
            next_tok = int(np.argmax(outs[0][0, -1]))
            for name, val in zip(self.dec1_out_names[1:], outs[1:]):
                if ".decoder." in name:
                    past[name.replace("present.", "past_key_values.")] = val

        return self._decode_tokens(generated)


def main() -> int:
    parser = argparse.ArgumentParser(description="Worker persistente Whisper RKNN + ONNX")
    parser.add_argument("--model-dir", required=True, help="Directorio con encoder.rknn y decoders ONNX")
    args = parser.parse_args()

    # Aislar stdout del protocolo JSON frente a mensajes C de librknnrt
    proto_fd = os.dup(1)
    os.dup2(2, 1)
    proto_out = os.fdopen(proto_fd, "wb", buffering=0)

    engine = WhisperRknnEngine(Path(args.model_dir))
    proto_out.write((json.dumps({"ready": True}) + "\n").encode("utf-8"))

    while True:
        hdr_len_raw = sys.stdin.buffer.read(4)
        if not hdr_len_raw or len(hdr_len_raw) < 4:
            break
        (hdr_len,) = struct.unpack(">I", hdr_len_raw)
        hdr_raw = sys.stdin.buffer.read(hdr_len)
        if len(hdr_raw) < hdr_len:
            break
        req = json.loads(hdr_raw.decode("utf-8"))
        pcm_len = int(req.get("pcm_len", 0))
        pcm = sys.stdin.buffer.read(pcm_len) if pcm_len > 0 else b""

        t0 = time.perf_counter()
        text = engine.transcribe(
            pcm,
            sample_rate=int(req.get("sample_rate", 16000)),
            language=str(req.get("language", "es")),
        )
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        resp = json.dumps({"text": text, "latency_ms": latency_ms}, ensure_ascii=False) + "\n"
        proto_out.write(resp.encode("utf-8"))

    engine.rknn.release()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
