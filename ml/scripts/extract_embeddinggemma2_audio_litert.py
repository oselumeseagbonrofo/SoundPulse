from __future__ import annotations

import argparse
import struct
import sys
import urllib.request
from pathlib import Path
from typing import Any

import flatbuffers
import numpy as np
from tensorflow.lite.python import schema_py_generated as tflite_schema


DEFAULT_LITERTLM_URL = (
    "https://huggingface.co/litert-community/embeddinggemma-2-740m-litert-lm/"
    "resolve/main/embeddinggemma-2-740m.litertlm"
)
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT_DIR = (
    PROJECT_ROOT / "ml" / "export" / "artifacts" / "generated" / "pretrained_backbones" / "embeddinggemma2_audio_litert"
)

_DTYPE_TFLITE_MODEL = 3
_DTYPE_TFLITE_WEIGHTS = 7
_TARGET_SECTION_MAP = {
    "tf_lite_audio_encoder_hw": "audio_encoder.tflite",
    "tf_lite_audio_adapter": "audio_adapter.tflite",
}


def _fetch_range(url: str, start: int, end: int, chunk_size: int = 1024 * 1024) -> bytes:
    """Downloads a half-open byte range [start, end) from url."""
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "Mozilla/5.0", "Range": f"bytes={start}-{end - 1}"},
    )
    chunks: list[bytes] = []
    with urllib.request.urlopen(req, timeout=120) as resp:
        while True:
            chunk = resp.read(chunk_size)
            if not chunk:
                break
            chunks.append(chunk)
    data = b"".join(chunks)
    expected = end - start
    if len(data) != expected:
        raise RuntimeError(f"Range fetch size mismatch for [{start}, {end}): expected {expected}, got {len(data)}")
    return data


def _parse_litertlm_sections(header_bytes: bytes) -> list[dict[str, Any]]:
    if header_bytes[:8] != b"LITERTLM":
        raise ValueError("Invalid LITERTLM magic header")
    header_end = struct.unpack_from("<Q", header_bytes, 24)[0]
    fb = header_bytes[32:header_end]

    def u32(o: int) -> int:
        return struct.unpack_from("<I", fb, o)[0]

    def i32(o: int) -> int:
        return struct.unpack_from("<i", fb, o)[0]

    def u16(o: int) -> int:
        return struct.unpack_from("<H", fb, o)[0]

    def u64(o: int) -> int:
        return struct.unpack_from("<Q", fb, o)[0]

    def vtable(table_pos: int) -> list[int]:
        vpos = table_pos - i32(table_pos)
        vsize = u16(vpos)
        return [u16(vpos + o) for o in range(4, vsize, 2)]

    def read_str(pos: int) -> str:
        spos = pos + u32(pos)
        slen = u32(spos)
        return fb[spos + 4 : spos + 4 + slen].decode("utf-8", "replace")

    def vec_tables(pos: int) -> list[int]:
        vpos = pos + u32(pos)
        vlen = u32(vpos)
        return [(vpos + 4 + i * 4) + u32(vpos + 4 + i * 4) for i in range(vlen)]

    root = u32(0)
    rfields = vtable(root)
    sec_meta_pos = root + rfields[1] + u32(root + rfields[1])
    sec_meta_fields = vtable(sec_meta_pos)
    objs = vec_tables(sec_meta_pos + sec_meta_fields[0])

    sections: list[dict[str, Any]] = []
    for opos in objs:
        ofields = vtable(opos)
        kv: dict[str, str] = {}
        if len(ofields) > 0 and ofields[0]:
            for kvpos in vec_tables(opos + ofields[0]):
                kvf = vtable(kvpos)
                key = read_str(kvpos + kvf[0]) if len(kvf) > 0 and kvf[0] else ""
                vtype = fb[kvpos + kvf[1]] if len(kvf) > 1 and kvf[1] else 0
                if len(kvf) > 2 and kvf[2] and vtype == 9:
                    vpos = kvpos + kvf[2] + u32(kvpos + kvf[2])
                    vf = vtable(vpos)
                    if vf and vf[0]:
                        kv[key] = read_str(vpos + vf[0])
        begin = u64(opos + ofields[1]) if len(ofields) > 1 and ofields[1] else 0
        end = u64(opos + ofields[2]) if len(ofields) > 2 and ofields[2] else 0
        dtype = fb[opos + ofields[3]] if len(ofields) > 3 and ofields[3] else 0
        sections.append({"dtype": dtype, "begin": begin, "end": end, "kv": kv})
    return sections


def _repack_tflite_with_external_weights(model_bytes: bytes, weights_bytes: bytes) -> bytes:
    model_t = tflite_schema.ModelT.InitFromPackedBuf(model_bytes, 0)
    ext_map: dict[int, tuple[int, int]] = {
        int(eb.id): (int(eb.offset), int(eb.length)) for eb in (model_t.externalBuffers or [])
    }
    if not ext_map:
        return model_bytes

    for sg in model_t.subgraphs or []:
        for tensor in sg.tensors or []:
            ext_id = int(getattr(tensor, "externalBuffer", 0) or 0)
            if ext_id and ext_id in ext_map:
                offset, length = ext_map[ext_id]
                raw = weights_bytes[offset : offset + length]
                if len(raw) != length:
                    raise RuntimeError(f"Weight slice out of range for externalBuffer={ext_id}")
                new_buf = tflite_schema.BufferT()
                new_buf.data = np.frombuffer(raw, dtype=np.uint8)
                new_buf.offset = 0
                new_buf.size = 0
                model_t.buffers.append(new_buf)
                tensor.buffer = len(model_t.buffers) - 1
                tensor.externalBuffer = 0

    model_t.externalBuffers = None
    model_t.externalBufferGroups = None

    builder = flatbuffers.Builder(max(1024, len(model_bytes) + len(weights_bytes) + 65536))
    root = model_t.Pack(builder)
    builder.Finish(root, b"TFL3")
    return bytes(builder.Output())


def extract_audio_tflite_models(
    output_dir: Path = DEFAULT_OUT_DIR,
    litertlm_url: str = DEFAULT_LITERTLM_URL,
) -> tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    encoder_path = output_dir / "audio_encoder.tflite"
    adapter_path = output_dir / "audio_adapter.tflite"
    if encoder_path.exists() and encoder_path.stat().st_size > 0 and adapter_path.exists() and adapter_path.stat().st_size > 0:
        return encoder_path, adapter_path

    print("Fetching LITERTLM header...", flush=True)
    header_bytes = _fetch_range(litertlm_url, 0, 8192)
    sections = _parse_litertlm_sections(header_bytes)

    by_type: dict[str, dict[int, dict[str, Any]]] = {k: {} for k in _TARGET_SECTION_MAP}
    for sec in sections:
        mt = sec["kv"].get("model_type")
        if mt in by_type:
            by_type[mt][sec["dtype"]] = sec

    for model_type, out_name in _TARGET_SECTION_MAP.items():
        dst = output_dir / out_name
        if dst.exists() and dst.stat().st_size > 0:
            continue
        sec_map = by_type[model_type]
        if _DTYPE_TFLITE_MODEL not in sec_map or _DTYPE_TFLITE_WEIGHTS not in sec_map:
            raise RuntimeError(f"Missing model/weights section for {model_type}: found dtypes={list(sec_map)}")
        m_sec = sec_map[_DTYPE_TFLITE_MODEL]
        w_sec = sec_map[_DTYPE_TFLITE_WEIGHTS]
        print(
            f"Downloading {model_type} -> {out_name} "
            f"(graph={(m_sec['end']-m_sec['begin'])/1e6:.2f} MB, weights={(w_sec['end']-w_sec['begin'])/1e6:.2f} MB)...",
            flush=True,
        )
        model_bytes = _fetch_range(litertlm_url, m_sec["begin"], m_sec["end"])
        weights_bytes = _fetch_range(litertlm_url, w_sec["begin"], w_sec["end"])
        repacked = _repack_tflite_with_external_weights(model_bytes, weights_bytes)
        dst.write_bytes(repacked)
        print(f"Wrote {dst} ({dst.stat().st_size:,} bytes)", flush=True)

    return encoder_path, adapter_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Extract standalone EmbeddingGemma 2 audio TFLite models from .litertlm.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--url", default=DEFAULT_LITERTLM_URL)
    args = parser.parse_args()
    enc, adp = extract_audio_tflite_models(args.output_dir, args.url)
    print(f"Encoder: {enc} ({enc.stat().st_size:,} bytes)")
    print(f"Adapter: {adp} ({adp.stat().st_size:,} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
