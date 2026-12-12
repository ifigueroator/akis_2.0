"use strict";

/**
 * Worker aislado para extracción de descriptores faciales 128D con @vladmandic/face-api.
 * Mantiene compatibilidad exacta con los embeddings almacenados en odonato_db.
 * Libera tensores explícitamente con tf.tidy() / tf.dispose() en cada inferencia.
 */

const fs = require("fs");
const path = require("path");
const readline = require("readline");

const MODELS_DIR = process.argv[2] || path.resolve(process.cwd(), "models/face_api");
const MODULES_DIR = process.argv[3] || process.env.AKIS_FACE_API_MODULES_DIR || "";

if (MODULES_DIR && fs.existsSync(MODULES_DIR) && !module.paths.includes(MODULES_DIR)) {
  module.paths.push(MODULES_DIR);
}

const tf = require("@tensorflow/tfjs");
require("@tensorflow/tfjs-backend-wasm");
const faceapi = require("@vladmandic/face-api/dist/face-api.node-wasm.js");

async function init() {
  try {
    await tf.setBackend("wasm");
  } catch {
    await tf.setBackend("cpu");
  }
  await tf.ready();

  await faceapi.nets.tinyFaceDetector.loadFromDisk(MODELS_DIR);
  await faceapi.nets.faceLandmark68TinyNet.loadFromDisk(MODELS_DIR);
  await faceapi.nets.faceRecognitionNet.loadFromDisk(MODELS_DIR);

  process.stdout.write(JSON.stringify({ ready: true, backend: tf.getBackend() }) + "\n");
}

async function processRequest(req) {
  const { id, rgb_base64, width, height } = req;
  if (!rgb_base64 || !width || !height) {
    return { id, ok: false, error: "invalid_request" };
  }

  const buf = Buffer.from(rgb_base64, "base64");
  const expected = width * height * 3;
  if (buf.length !== expected) {
    return { id, ok: false, error: `size_mismatch:${buf.length}!=${expected}` };
  }

  let tensor = null;
  try {
    tensor = tf.tensor3d(new Uint8Array(buf), [height, width, 3], "int32");
    const result = await faceapi
      .detectSingleFace(tensor, new faceapi.TinyFaceDetectorOptions({ inputSize: 320, scoreThreshold: 0.25 }))
      .withFaceLandmarks(true)
      .withFaceDescriptor();

    if (!result || !result.descriptor) {
      return { id, ok: true, found: false, descriptor: null };
    }

    return {
      id,
      ok: true,
      found: true,
      score: Number(result.detection.score),
      descriptor: Array.from(result.descriptor),
    };
  } finally {
    if (tensor) {
      tensor.dispose();
    }
  }
}

init()
  .then(() => {
    const rl = readline.createInterface({ input: process.stdin, crlfDelay: Infinity });
    rl.on("line", async (line) => {
      if (!line.trim()) return;
      try {
        const req = JSON.parse(line);
        const resp = await processRequest(req);
        process.stdout.write(JSON.stringify(resp) + "\n");
      } catch (err) {
        process.stdout.write(JSON.stringify({ ok: false, error: String(err) }) + "\n");
      }
    });
  })
  .catch((err) => {
    process.stderr.write(`face_api_worker init error: ${String(err)}\n`);
    process.exit(1);
  });

