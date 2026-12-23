# SPDX-License-Identifier: Apache-2.0
"""Round 3 conformance and adversarial unit tests for ck fit, ck lora, ck merge, and tensor_io."""

from __future__ import annotations

import hashlib, io, json, math, os, stat, struct, subprocess, sys
from pathlib import Path
from typing import Any

import blake3, pytest

from ck_core.cli import main as ck_main
from ck_core.validators import ArtifactValidationError, validate_gguf_bytes, validate_safetensors_bytes
from ck_runtime import fit as fit_mod, tensor_io as tio_mod
from ck_runtime.fit import (
    CK_150M_ARCH, EXIT_NO_FIT, EXIT_UNMEASURED, FitProbeError, QWEN3_4B_ARCH,
    _fetch_https_range_pinned, evaluate_fit, load_calibration_table,
)
from ck_runtime.lora import (
    EXIT_ENGINE_MISSING, EXIT_PURE_Q4_FAILURE, LoraGateError, LoraTrainingError, _B2U, _pretok_qwen3,
    capture_rng_state_tensors, export_gguf_to_safetensors, export_lora_to_gguf, load_boundary_checkpoint,
    plan_lora_training, prepare_sft_dataset, run_lora_resume, run_lora_training, save_boundary_checkpoint,
    validate_gguf_microbatch_invariant, validate_rpc_endpoints, verify_pure_training_gguf,
)
from ck_runtime.merge import (
    EXIT_ENERGY_FLOOR, EnergyFloorError, MergeConfigError, contract_lora_delta_f64, dare_mask_and_rescale_f64,
    exact_svd_lapack_f64, generate_hmt_omega, hmt_randomized_svd_f64, hmt_u_from_u64, kbn_sum, merge_adapters,
    parse_min_energy, reduce_deltas_f64, refactor_delta_to_lora_f64, ties_trim_f64,
)
from ck_runtime.tensor_io import (
    TensorData, assert_no_symlink_components, matrix_to_tensor, parse_gguf_header, parse_safetensors_header_prefix,
    read_gguf_tensors, read_safetensors, tensor_from_floats, tensor_from_ints, tensor_to_f64_matrix, write_safetensors,
)

BASE_SHA_A, SEED_HEX = "a" * 64, "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"


def _make_bpe_tokenizer(path: Path, *, list_merges: bool = False) -> tuple[Path, str]:
    vocab = {_B2U[b]: b for b in range(256)}
    vocab.update({"he": 256, "ll": 257, "hell": 258, "hello": 259, "<|im_start|>": 260, "<|im_end|>": 261})
    merges = [["h", "e"], ["l", "l"], ["he", "ll"], ["hell", "o"]] if list_merges else ["h e", "l l", "he ll", "hell o"]
    obj = {"model": {"type": "BPE", "vocab": vocab, "merges": merges}, "added_tokens": [{"id": 260, "content": "<|im_start|>"}, {"id": 261, "content": "<|im_end|>"}]}
    raw = json.dumps(obj, sort_keys=True).encode("utf-8")
    path.write_bytes(raw)
    return path, hashlib.sha256(raw).hexdigest()


def _make_adapter_dir(root: Path, *, a_vals: list[list[float]], b_vals: list[list[float]], rank: int, alpha: float, base_sha: str = BASE_SHA_A, use_rslora: bool = False, proj: str = "q_proj", prefix: str = "base_model.model.model") -> Path:
    root.mkdir(parents=True, exist_ok=True)
    blk = "self_attn" if proj in {"q_proj", "k_proj", "v_proj", "o_proj"} else "mlp"
    tensors = {f"{prefix}.layers.0.{blk}.{proj}.lora_A.weight": matrix_to_tensor(a_vals), f"{prefix}.layers.0.{blk}.{proj}.lora_B.weight": matrix_to_tensor(b_vals)}
    (root / "adapter_model.safetensors").write_bytes(write_safetensors(tensors, metadata={"format": "pt", "license": "Apache-2.0"}))
    cfg = {"peft_type": "LORA", "r": rank, "lora_alpha": alpha, "use_rslora": use_rslora, "target_modules": [proj], "bias": "none", "base_model_sha256": base_sha}
    (root / "adapter_config.json").write_text(json.dumps(cfg, indent=2, sort_keys=True), encoding="utf-8")
    return root


def _build_q4_gguf(*, hidden_q6k: bool = False, include_arch_meta: bool = True, dims_2d: tuple[int, int] = (32, 1), pad_byte: int = 0, overlap: bool = False, include_array_meta: bool = False) -> bytes:
    _s = lambda x: struct.pack("<Q", len(x.encode("utf-8"))) + x.encode("utf-8")
    kvs: list[tuple[str, int, bytes]] = [("general.architecture", 8, _s("qwen3")), ("general.file_type", 4, struct.pack("<I", 2)), ("general.license", 8, _s("Apache-2.0")), ("general.alignment", 4, struct.pack("<I", 32))]
    if include_arch_meta:
        kvs.extend([("qwen3.block_count", 4, struct.pack("<I", 36)), ("qwen3.embedding_length", 4, struct.pack("<I", 2560)), ("qwen3.attention.head_count", 4, struct.pack("<I", 32)), ("qwen3.attention.head_count_kv", 4, struct.pack("<I", 8)), ("qwen3.attention.key_length", 4, struct.pack("<I", 128)), ("qwen3.feed_forward_length", 4, struct.pack("<I", 9728)), ("qwen3.vocab_size", 4, struct.pack("<I", 151936)), ("qwen3.context_length", 4, struct.pack("<I", 40960))])
    if include_array_meta:
        kvs.extend([("tokenizer.ggml.tokens", 9, struct.pack("<IQ", 8, 3) + _s("<unk>") + _s("hello") + _s("world")), ("tokenizer.ggml.scores", 9, struct.pack("<IQ3f", 6, 3, 0.0, -1.5, -2.5))])
    q_bytes = (dims_2d[0] // 32) * 18 * dims_2d[1]
    q_blk = (struct.pack("<e", 1.0) + bytes([0x99] * 16)) * ((dims_2d[0] // 32) * dims_2d[1])
    pad_q = (32 - (q_bytes % 32)) % 32
    if hidden_q6k:
        tensors, payload = [("blk.0.attn_q.weight", list(dims_2d), 2, 0), ("token_embd.weight", [256, 1], 14, q_bytes + pad_q)], q_blk + b"\x00" * pad_q + b"\x00" * 210
    else:
        off2 = 0 if overlap else (q_bytes + pad_q)
        tensors, payload = [("blk.0.attn_q.weight", list(dims_2d), 2, 0), ("output_norm.weight", [2], 0, off2)], q_blk + b"\x00" * pad_q + struct.pack("<ff", 1.0, 2.0)
    out = bytearray(b"GGUF") + struct.pack("<IQQ", 3, len(tensors), len(kvs))
    for k, vt, rv in kvs:
        out += _s(k) + struct.pack("<I", vt) + rv
    for name, dims, gt, off in tensors:
        out += _s(name) + struct.pack("<I", len(dims)) + b"".join(struct.pack("<Q", d) for d in dims) + struct.pack("<IQ", gt, off)
    return bytes(out) + bytes([pad_byte]) * ((32 - (len(out) % 32)) % 32) + payload


def _make_opt_state(kind: str, ad_tensors: dict[str, TensorData], step: int) -> dict[str, TensorData]:
    out: dict[str, TensorData] = {}
    for pname, td in ad_tensors.items():
        n = td.numel
        if kind == "ggml_adamw_fp32":
            out[f"{pname}.grad_m"], out[f"{pname}.grad_v"] = tensor_from_floats([0.1] * n, td.shape, "F32"), tensor_from_floats([0.05] * n, td.shape, "F32")
        elif kind == "adamw_fp32":
            out[f"{pname}.exp_avg"], out[f"{pname}.exp_avg_sq"], out[f"{pname}.step"] = tensor_from_floats([0.1] * n, td.shape, "F32"), tensor_from_floats([0.05] * n, td.shape, "F32"), tensor_from_ints([step], (1,), "I64")
        else:
            nb = max(1, (n + 255) // 256)
            out.update({f"{pname}.state1": tensor_from_ints([1] * n, td.shape, "U8"), f"{pname}.state2": tensor_from_ints([2] * n, td.shape, "U8"), f"{pname}.absmax1": tensor_from_floats([0.5] * nb, (nb,), "F32"), f"{pname}.absmax2": tensor_from_floats([0.25] * nb, (nb,), "F32"), f"{pname}.qmap1": tensor_from_floats([0.0] * 256, (256,), "F32"), f"{pname}.qmap2": tensor_from_floats([0.0] * 256, (256,), "F32"), f"{pname}.step": tensor_from_ints([step], (1,), "I64")})
    return out


def test_fit_math_tiers_spoof_metal_sysctl_gguf_header_and_darwin_guard(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    assert (QWEN3_4B_ARCH.n_total, QWEN3_4B_ARCH.lora_trainable_params(16, "attn4"), QWEN3_4B_ARCH.lora_trainable_params(16, "all7"), CK_150M_ARCH.n_total) == (4_022_468_096, 11_796_480, 33_030_144, 149_059_584)
    for ctx, exp_pre, exp_tot in ((2048, 2.92, 4.57), (4096, 3.21, 4.86), (8192, 3.80, 5.45)):
        r = evaluate_fit("qwen3-4b-q4_0", mode="infer-gguf", context_length=ctx, backend="vulkan", vram_gib=12.0, free_disk_gib=50.0)
        assert r["verdict"] == "FIT" and abs(r["analytical_pre_reserve_gib"] - exp_pre) < 0.02 and abs(r["analytical_vram_gib"] - exp_tot) < 0.02
    assert evaluate_fit("qwen3-4b-q4_0", mode="infer-gguf", context_length=4096, backend="metal", ram_bytes=8 * (1024 ** 3), unified_memory=True, free_disk_gib=50.0)["verdict"] == "FIT"
    assert evaluate_fit("qwen3-4b-q4_0", mode="infer-gguf", context_length=8192, backend="metal", ram_bytes=8 * (1024 ** 3), unified_memory=True, free_disk_gib=50.0)["exit_code"] == EXIT_NO_FIT
    for ctx, exp in ((2048, "FIT"), (4096, "FIT"), (8192, "NO_FIT")):
        assert evaluate_fit("qwen3-4b-q4_0", mode="train-lora-torch", context_length=ctx, backend="vulkan", quant="NF4", vram_gib=12.0, free_disk_gib=50.0)["verdict"] == exp
    assert evaluate_fit("ck-150m", mode="train-pretrain", context_length=2048, backend="vulkan", quant="BF16", vram_gib=12.0, free_disk_gib=50.0, uplink_mbps=20.0)["static_pretrain_gpu_bytes"] == 2_384_953_344

    # Item 7: Spoofed architecture_summary.base_bytes=1 MUST raise FitProbeError; string bool / negative replicated_bytes rejected
    summary_spoof = {"arch": "qwen3", "quant": "BF16", "num_layers": 36, "hidden_size": 2560, "num_q_heads": 32, "num_kv_heads": 8, "head_dim": 128, "intermediate_size": 9728, "vocab_size": 151936, "max_position_embeddings": 40960, "base_bytes": 1}
    st_spoof = tmp_path / "spoof.safetensors"
    st_spoof.write_bytes(write_safetensors({"w": tensor_from_floats([1.0, 2.0, 3.0, 4.0], (2, 2), "F32")}, metadata={"architecture_summary": json.dumps(summary_spoof)}))
    with pytest.raises(FitProbeError, match="spoofed"):
        evaluate_fit(str(st_spoof), mode="infer-gguf", context_length=2048, backend="cpu", vram_gib=16.0, free_disk_gib=50.0)
    for bad_sum in ({**summary_spoof, "base_bytes": 16, "tied_embeddings": "false"}, {**summary_spoof, "base_bytes": 16, "replicated_bytes": -1}):
        st_b = tmp_path / "bad_s.safetensors"
        st_b.write_bytes(write_safetensors({"w": tensor_from_floats([1.0, 2.0, 3.0, 4.0], (2, 2), "F32")}, metadata={"architecture_summary": json.dumps(bad_sum)}))
        with pytest.raises(FitProbeError):
            evaluate_fit(str(st_b), mode="infer-gguf", context_length=2048, backend="cpu", vram_gib=16.0, free_disk_gib=50.0)

    # Item 8 + P1-7: Metal sysctl failure -> UNMEASURED/22; when sysctl == 0, exercise real ctypes Metal seam + fault injection!
    monkeypatch.setattr(fit_mod.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(fit_mod.shutil, "which", lambda n: "/usr/sbin/sysctl" if n == "sysctl" else None)
    for behavior in (
        lambda *a, **kw: type("P", (), {"returncode": 1, "stdout": ""})(),
        lambda *a, **kw: (_ for _ in ()).throw(subprocess.TimeoutExpired("sysctl", 5)),
        lambda *a, **kw: (_ for _ in ()).throw(OSError("no sysctl")),
    ):
        monkeypatch.setattr(fit_mod.subprocess, "run", behavior)
        r_m = evaluate_fit("qwen3-4b-q4_0", mode="infer-gguf", context_length=2048, backend="metal", free_disk_gib=50.0)
        assert r_m["verdict"] == "UNMEASURED" and r_m["exit_code"] == EXIT_UNMEASURED and r_m["hardware_probe"]["probe_complete"] is False

    import ctypes as _ctypes
    monkeypatch.setattr(fit_mod.subprocess, "run", lambda *a, **kw: type("P", (), {"returncode": 0, "stdout": "0\n"})())
    if sys.platform == "darwin":
        r_live = evaluate_fit("ck-150m", mode="train-pretrain", context_length=2048, backend="metal", free_disk_gib=50.0)
        assert r_live["verdict"] == "FIT" and r_live["exit_code"] == 0 and r_live["available_vram_gib"] > 0

    def _run_cdll_seam(*, dev_ptr: int = 0x1234, rec_sel: int = 0xA1, rel_sel: int = 0xB2, rec_val: int = 55_662_788_608, missing_lib: bool = False, getter_raises: bool = False) -> tuple[int | None, list[tuple[Any, ...]]]:
        calls: list[tuple[Any, ...]] = []
        class _Fn:
            def __init__(self, fn): self._fn = fn; self.restype = None; self.argtypes = None
            def __call__(self, *a): return self._fn(*a)
        class _FakeMetal:
            def __init__(self): self.MTLCreateSystemDefaultDevice = _Fn(lambda: dev_ptr)
        class _FakeObjc:
            def __init__(self):
                self.sel_registerName = _Fn(lambda s: rec_sel if s == b"recommendedMaxWorkingSetSize" else rel_sel)
        def _fake_cdll(path: str):
            if missing_lib: raise OSError(f"missing {path}")
            return _FakeMetal() if "Metal" in path else _FakeObjc()
        def _fake_cfunctype(restype, *argtypes):
            def _bind(spec):
                sym = spec[0]
                if sym == "objc_release":
                    def _rel(d):
                        calls.append(("objc_release", d))
                    return _rel
                def _inv(d, sel):
                    calls.append((d, sel))
                    if sel == rec_sel and getter_raises:
                        raise RuntimeError("getter boom")
                    return rec_val if restype is not None else None
                return _inv
            return _bind
        with monkeypatch.context() as mp:
            mp.setitem(sys.modules, "torch", None)
            mp.setattr(_ctypes, "CDLL", _fake_cdll)
            mp.setattr(_ctypes, "CFUNCTYPE", _fake_cfunctype)
            return fit_mod._detect_metal_recommended_working_set_bytes(), calls

    val_ok, c_ok = _run_cdll_seam()
    assert val_ok == 55_662_788_608 and c_ok == [(0x1234, 0xA1), (0x1234, 0xB2)]
    val_nd, c_nd = _run_cdll_seam(dev_ptr=0)
    assert val_nd is None and c_nd == []
    val_ml, c_ml = _run_cdll_seam(missing_lib=True)
    assert val_ml is None and c_ml == []
    val_nr, c_nr = _run_cdll_seam(rec_sel=0)
    assert val_nr is None and c_nr == [(0x1234, 0xB2)]
    val_nl, c_nl = _run_cdll_seam(rel_sel=0)
    assert val_nl == 55_662_788_608 and c_nl == [(0x1234, 0xA1), ("objc_release", 0x1234)]
    val_ex, c_ex = _run_cdll_seam(getter_raises=True)
    assert val_ex is None and c_ex == [(0x1234, 0xA1), (0x1234, 0xB2)]
    with monkeypatch.context() as mp:
        mp.setitem(sys.modules, "torch", None)
        mp.setattr(_ctypes, "CDLL", lambda p: (_ for _ in ()).throw(OSError("no metal")))
        r_m0_none = evaluate_fit("ck-150m", mode="train-pretrain", context_length=2048, backend="metal", free_disk_gib=50.0)
        assert r_m0_none["verdict"] == "UNMEASURED" and r_m0_none["exit_code"] == EXIT_UNMEASURED and r_m0_none["hardware_probe"]["probe_complete"] is False
    monkeypatch.undo()

    # Item 8: GGUF header rejects non-zero padding and overlapping offsets; darwin /var link exempted while user symlink fails
    with pytest.raises(ArtifactValidationError, match="non-zero GGUF header alignment padding"):
        parse_gguf_header(_build_q4_gguf(pad_byte=0xFF))
    with pytest.raises(ArtifactValidationError, match="overlapping GGUF tensor offsets"):
        parse_gguf_header(_build_q4_gguf(overlap=True))
    real_lstat, real_rl = os.lstat, os.readlink
    monkeypatch.setattr(tio_mod.sys, "platform", "darwin")
    monkeypatch.setattr(tio_mod.os, "lstat", lambda p: type("S", (), {"st_mode": stat.S_IFLNK | 0o777, "st_nlink": 1})() if Path(p) in {Path("/var"), Path("/var/bad")} else type("S", (), {"st_mode": stat.S_IFDIR | 0o755, "st_nlink": 1})())
    monkeypatch.setattr(tio_mod.os, "readlink", lambda p: "private/var" if Path(p) == Path("/var") else "/etc")
    assert_no_symlink_components(Path("/var/folders/x/a.txt"))
    with pytest.raises(ArtifactValidationError, match="symlink rejected"):
        assert_no_symlink_components(Path("/var/bad/a.txt"))
    monkeypatch.undo()
    assert os.lstat is real_lstat and os.readlink is real_rl

    # Calibration strict bool & duplicate check + CLI exit codes
    bad_cal = tmp_path / "cal.json"
    bad_cal.write_text(json.dumps({"entries": [{"backend": "cpu", "arch": "qwen3", "quant": "Q4_0", "grad_ckpt": "false", "mode": "infer-gguf", "multiplier": 1.0}]}), encoding="utf-8")
    with pytest.raises(ValueError, match="strict boolean"):
        load_calibration_table(bad_cal)
    assert ck_main(["fit", "qwen3-4b-q4_0", "--mode", "infer-gguf", "--ctx", "2048", "--backend", "cpu", "--vram-gib", "16", "--free-disk-gib", "50"]) == 0
    assert '"common-knowledge.fit.v1"' in capsys.readouterr().out


def test_fit_https_range_mandatory_content_length_strong_etag_and_slow_drip(monkeypatch: pytest.MonkeyPatch) -> None:
    for bad_url in ("http://example.org/m.gguf", "https://127.0.0.1/m.gguf"):
        with pytest.raises(ArtifactValidationError):
            _fetch_https_range_pinned(bad_url, 0, 9)

    class _FakeResp:
        def __init__(self, status: int, headers: dict[str, str], body: bytes, *, slow: bool = False) -> None:
            self.status, self._h, self._stream, self._slow = status, headers, io.BytesIO(body), slow
        def getheader(self, k: str) -> str | None:
            return self._h.get(k)
        def read1(self, amt: int | None = None) -> bytes:
            if self._slow:
                t[0] += 100.0
            return self._stream.read() if amt is None else self._stream.read(min(amt, 4))
        def read(self, amt: int | None = None) -> bytes:
            raise AssertionError("must prefer read1 over BufferedReader.read for slow-drip enforcement")

    t = [1000.0]
    def _run_case(responses: list[_FakeResp], **kw: Any) -> Any:
        it = iter(responses)
        monkeypatch.setattr(fit_mod.time, "monotonic", lambda: t[0])
        monkeypatch.setattr(fit_mod.socket, "getaddrinfo", lambda h, p, type=0: [(fit_mod.socket.AF_INET, 1, 6, "", ("93.184.216.34", p))])
        monkeypatch.setattr(fit_mod.socket, "create_connection", lambda addr, timeout=None: object())
        monkeypatch.setattr(fit_mod.ssl.SSLContext, "wrap_socket", lambda self, s, server_hostname=None: s)
        monkeypatch.setattr(fit_mod.http.client.HTTPSConnection, "request", lambda self, m, p, headers=None: None)
        monkeypatch.setattr(fit_mod.http.client.HTTPSConnection, "getresponse", lambda self: next(it))
        monkeypatch.setattr(fit_mod.http.client.HTTPSConnection, "close", lambda self: None)
        return _fetch_https_range_pinned("https://mirror.example.org/m.gguf", 0, 9, **kw)

    # Item 2 + P1 #3: missing Content-Length, missing/weak ETag, TE, 412, oversized, slow-drip read1, & OSError wrapping
    for bad_resps, kw in (
        ([_FakeResp(206, {"Content-Range": "bytes 0-9/100", "ETag": '"v1"'}, b"0123456789")], {}),
        ([_FakeResp(206, {"Content-Range": "bytes 0-9/100", "Content-Length": "10"}, b"0123456789")], {}),
        ([_FakeResp(206, {"Content-Range": "bytes 0-9/100", "Content-Length": "10", "ETag": 'W/"v1"'}, b"0123456789")], {}),
        ([_FakeResp(206, {"Content-Range": "bytes 0-9/100", "Content-Length": "10", "ETag": '"v1"', "Transfer-Encoding": "chunked"}, b"0123456789")], {}),
        ([_FakeResp(412, {"ETag": '"v2"'}, b"")], {"expected_etag": '"v1"'}),
        ([_FakeResp(206, {"Content-Range": "bytes 0-9/100", "Content-Length": "10", "ETag": '"v1"'}, b"X" * 20)], {}),
        ([_FakeResp(206, {"Content-Range": "bytes 0-9/100", "Content-Length": "10", "ETag": '"v1"'}, b"0123456789", slow=True)], {"timeout_s": 5.0}),
    ):
        with pytest.raises(ArtifactValidationError):
            _run_case(bad_resps, **kw)
    body, etag, tot = _run_case([_FakeResp(302, {"Location": "https://cdn.example.org/m.gguf"}, b""), _FakeResp(206, {"Content-Range": "bytes 0-9/100", "Content-Length": "10", "ETag": '"s1"'}, b"0123456789")])
    assert (body, etag, tot) == (b"0123456789", '"s1"', 100)
    monkeypatch.setattr(fit_mod.socket, "create_connection", lambda addr, timeout=None: (_ for _ in ()).throw(TimeoutError("connect stalled")))
    with pytest.raises(ArtifactValidationError, match="transport error"):
        _fetch_https_range_pinned("https://mirror.example.org/m.gguf", 0, 9)


def test_lora_real_bpe_mandatory_output_noop_reject_and_bijection_checkpoints(tmp_path: Path) -> None:
    assert verify_pure_training_gguf(_build_q4_gguf(hidden_q6k=False))["file_type"] == 2
    with pytest.raises(LoraGateError) as e_q6:
        verify_pure_training_gguf(_build_q4_gguf(hidden_q6k=True))
    assert e_q6.value.exit_code == EXIT_PURE_Q4_FAILURE
    validate_gguf_microbatch_invariant(4096, 4096, 4096)
    with pytest.raises(LoraGateError, match="n_ctx == n_batch == n_ubatch"):
        validate_gguf_microbatch_invariant(4096, 4096, 512)

    # Item 3 + Qwen3 pre-tokenization boundaries (123, !abc, !\n, non-ASCII UTF-8)
    assert _pretok_qwen3("123") == ["1", "2", "3"] and _pretok_qwen3("!abc") == ["!abc"] and _pretok_qwen3("!\n") == ["!\n"]
    assert _pretok_qwen3("café 你好🚀") == ["café", " 你好", "🚀"]
    tok_p, tok_sha = _make_bpe_tokenizer(tmp_path / "tok_str.json", list_merges=False)
    tok_l, tok_l_sha = _make_bpe_tokenizer(tmp_path / "tok_list.json", list_merges=True)
    sft = tmp_path / "sft.jsonl"
    row_txt = "<|im_start|>user\nhello<|im_end|>\n<|im_start|>assistant\nhello<|im_end|>\n"
    sft.write_text("\n".join(json.dumps({"text": row_txt}) for _ in range(3)) + "\n", encoding="utf-8")
    with pytest.raises(LoraGateError, match="requires pinned tokenizer_path"):
        prepare_sft_dataset(sft, n_ctx=64)
    toy = tmp_path / "toy.json"
    toy.write_text(json.dumps({"model": {"vocab": {"a": 0}, "merges": []}}), encoding="utf-8")
    with pytest.raises(LoraGateError, match="256 byte-level"):
        prepare_sft_dataset(sft, n_ctx=64, tokenizer_path=toy, expected_tokenizer_sha256=hashlib.sha256(toy.read_bytes()).hexdigest())
    r_str = prepare_sft_dataset(sft, n_ctx=46, overflow_policy="pack", tokenizer_path=tok_p, expected_tokenizer_sha256=tok_sha, out_dir=tmp_path / "ds1")
    r_lst = prepare_sft_dataset(sft, n_ctx=46, overflow_policy="pack", tokenizer_path=tok_l, expected_tokenizer_sha256=tok_l_sha)
    assert r_str["histogram"]["max"] == r_lst["histogram"]["max"] == 23 and len(r_str["pack_boundaries"]) == 3

    # Item 1: No-op zero-exit trainer, missing --out-dir, and pre-existing stale adapter MUST fail closed with LoraTrainingError
    noop = tmp_path / "noop.py"
    noop.write_text(f"#!{sys.executable}\nimport sys; sys.exit(0)\n", encoding="utf-8"); noop.chmod(0o755)
    assert ck_main(["lora", "train", "--engine", "gguf-native", "--base", "qwen3-4b-q4_0", "--ctx", "2048", "--backend", "vulkan", "--vram-gib", "64", "--free-disk-gib", "50", "--finetune-bin", str(noop)]) == 2
    p_noop = plan_lora_training(engine="gguf-native", base_model="qwen3-4b-q4_0", n_ctx=2048, backend="vulkan", vram_gib=64.0, free_disk_gib=50.0, finetune_bin=str(noop))
    with pytest.raises(LoraTrainingError, match="without producing"):
        run_lora_training(p_noop, out_dir=tmp_path / "empty_out")

    # Real trainer writing paired A/B + non-zero attn_k/attn_v canary succeeds; stale dir rejected before spawn
    real_tr = tmp_path / "real_tr.py"
    real_tr.write_text(
        f"#!{sys.executable}\nimport pathlib, sys\nfrom ck_runtime.tensor_io import matrix_to_tensor, write_safetensors\n"
        f"out = pathlib.Path(sys.argv[sys.argv.index('--checkpoint-out') + 1]).parent\n"
        f"t = {{\n"
        f"  'base_model.model.model.layers.0.self_attn.k_proj.lora_A.weight': matrix_to_tensor([[0.5, 0.0], [0.0, 0.5]]),\n"
        f"  'base_model.model.model.layers.0.self_attn.k_proj.lora_B.weight': matrix_to_tensor([[0.2, 0.0], [0.0, 0.2]]),\n"
        f"  'base_model.model.model.layers.0.self_attn.v_proj.lora_A.weight': matrix_to_tensor([[0.5, 0.0], [0.0, 0.5]]),\n"
        f"  'base_model.model.model.layers.0.self_attn.v_proj.lora_B.weight': matrix_to_tensor([[0.3, 0.0], [0.0, 0.3]]),\n"
        f"}}\n(out / 'adapter_model.safetensors').write_bytes(write_safetensors(t))\n",
        encoding="utf-8",
    ); real_tr.chmod(0o755)
    od_ok = tmp_path / "trained_out"
    p_ok = plan_lora_training(engine="gguf-native", base_model="qwen3-4b-q4_0", n_ctx=2048, backend="vulkan", vram_gib=64.0, free_disk_gib=50.0, out_dir=od_ok, finetune_bin=str(real_tr))
    res = run_lora_training(p_ok, out_dir=od_ok)
    assert res["status"] == "COMPLETED" and res["canary_norms"]["blk.0.attn_k.weight.lora_b"] > 0.0 and res["canary_norms"]["blk.0.attn_v.weight.lora_b"] > 0.0
    with pytest.raises(LoraTrainingError, match="stale output artifact"):
        run_lora_training(p_noop, out_dir=od_ok)

    # Dual training artifact mismatch (valid safetensors + different valid model.gguf) MUST fail closed
    dual_bad = tmp_path / "dual_bad.py"
    dual_bad.write_text(
        f"#!{sys.executable}\nimport pathlib, sys\nfrom ck_runtime.tensor_io import GGUF_TYPE_FLOAT32, GGUF_TYPE_STRING, GGUF_TYPE_UINT32, matrix_to_tensor, write_gguf_v3, write_safetensors\n"
        f"out = pathlib.Path(sys.argv[sys.argv.index('--checkpoint-out') + 1]).parent\n"
        f"t1 = {{'base_model.model.model.layers.0.self_attn.k_proj.lora_A.weight': matrix_to_tensor([[0.5, 0.0], [0.0, 0.5]]), 'base_model.model.model.layers.0.self_attn.k_proj.lora_B.weight': matrix_to_tensor([[0.2, 0.0], [0.0, 0.2]]), 'base_model.model.model.layers.0.self_attn.v_proj.lora_A.weight': matrix_to_tensor([[0.5, 0.0], [0.0, 0.5]]), 'base_model.model.model.layers.0.self_attn.v_proj.lora_B.weight': matrix_to_tensor([[0.3, 0.0], [0.0, 0.3]])}}\n"
        f"(out / 'adapter_model.safetensors').write_bytes(write_safetensors(t1))\n"
        f"kv = {{'general.architecture': (GGUF_TYPE_STRING, 'qwen3'), 'general.type': (GGUF_TYPE_STRING, 'adapter'), 'general.file_type': (GGUF_TYPE_UINT32, 0), 'general.license': (GGUF_TYPE_STRING, 'Apache-2.0'), 'adapter.lora.alpha': (GGUF_TYPE_FLOAT32, 2.0)}}\n"
        f"gt = {{'blk.0.attn_k.weight.lora_a': (matrix_to_tensor([[0.5, 0.0], [0.0, 0.5]]), [2, 2]), 'blk.0.attn_k.weight.lora_b': (matrix_to_tensor([[0.9, 0.0], [0.0, 0.9]]), [2, 2]), 'blk.0.attn_v.weight.lora_a': (matrix_to_tensor([[0.5, 0.0], [0.0, 0.5]]), [2, 2]), 'blk.0.attn_v.weight.lora_b': (matrix_to_tensor([[0.3, 0.0], [0.0, 0.3]]), [2, 2])}}\n"
        f"(out / 'model.gguf').write_bytes(write_gguf_v3(kv, gt))\n",
        encoding="utf-8",
    ); dual_bad.chmod(0o755)
    p_dual = plan_lora_training(engine="gguf-native", base_model="qwen3-4b-q4_0", n_ctx=2048, backend="vulkan", vram_gib=64.0, free_disk_gib=50.0, finetune_bin=str(dual_bad))
    with pytest.raises(LoraTrainingError, match="canonical SHA-256 disagree"):
        run_lora_training(p_dual, out_dir=tmp_path / "dual_out")

    # Item 4 + Complete 5-RNG + strict F32 moments & strict I64 step verification
    a_v, b_v = [[0.25, -0.5, 0.75, 1.0], [-0.125, 0.5, -0.25, 0.125]], [[1.0, -0.5], [0.25, 0.75], [-1.0, 0.125], [0.5, -0.25]]
    ad_dir = _make_adapter_dir(tmp_path / "ad", a_vals=a_v, b_vals=b_v, rank=2, alpha=16.0, use_rslora=True)
    _, ad_t = read_safetensors((ad_dir / "adapter_model.safetensors").read_bytes())
    meta_in = {"engine_git_sha": "abcdef1", "grad_accum_steps": 2, "base_model_sha256": BASE_SHA_A, "dataset_merkle_blake3": "c" * 64, "seed": 42, "epoch": 0, "sample_cursor": 2, "tokens_seen": 8192, "context_length": 4096, "lora_rank": 2, "lora_alpha": 16.0, "use_rslora": True, "target_modules": ["q_proj"], "lr_scheduler": {"kind": "cosine", "lr": 1e-4}, "optimizer_loss_scale": 1.0, "last_train_loss": 1.25, "last_val_loss": 1.30}
    rng_ok = capture_rng_state_tensors(42)
    assert set(rng_ok) == {"python_rng", "numpy_rng", "torch_cpu_rng", "device_rng", "dataloader_rng"}
    # Missing any of the 5 RNG tensors, BF16 adamw_fp32 moment, or non-I64 step MUST fail closed
    with pytest.raises(LoraGateError, match="all 5 RNG tensors"):
        save_boundary_checkpoint(tmp_path / "ck_rng2", global_step=1, micro_step_in_accum=0, engine="torch-qlora", adapter_tensors=ad_t, adapter_config={"r": 2, "lora_alpha": 16.0, "use_rslora": True}, optimizer_kind="adamw_fp32", optimizer_tensors=_make_opt_state("adamw_fp32", ad_t, 1), rng_tensors={k: rng_ok[k] for k in ("python_rng", "numpy_rng")}, metadata=meta_in)
    opt_bf16 = _make_opt_state("adamw_fp32", ad_t, 1)
    first_k = next(k for k in opt_bf16 if k.endswith(".exp_avg"))
    opt_bf16[first_k] = tensor_from_floats([0.1] * opt_bf16[first_k].numel, opt_bf16[first_k].shape, "BF16")
    with pytest.raises(LoraGateError, match="shape/dtype"):
        save_boundary_checkpoint(tmp_path / "ck_bf16", global_step=1, micro_step_in_accum=0, engine="torch-qlora", adapter_tensors=ad_t, adapter_config={"r": 2, "lora_alpha": 16.0, "use_rslora": True}, optimizer_kind="adamw_fp32", optimizer_tensors=opt_bf16, rng_tensors=rng_ok, metadata=meta_in)
    opt_f32_step = _make_opt_state("adamw_fp32", ad_t, 1)
    step_k = next(k for k in opt_f32_step if k.endswith(".step"))
    opt_f32_step[step_k] = tensor_from_floats([1.0], (1,), "F32")
    with pytest.raises(LoraGateError, match="strict I64"):
        save_boundary_checkpoint(tmp_path / "ck_f32s", global_step=1, micro_step_in_accum=0, engine="torch-qlora", adapter_tensors=ad_t, adapter_config={"r": 2, "lora_alpha": 16.0, "use_rslora": True}, optimizer_kind="adamw_fp32", optimizer_tensors=opt_f32_step, rng_tensors=rng_ok, metadata=meta_in)
    ckpt_torch = save_boundary_checkpoint(tmp_path / "ck_torch", global_step=1, micro_step_in_accum=0, engine="torch-qlora", adapter_tensors=ad_t, adapter_config={"r": 2, "lora_alpha": 16.0, "use_rslora": True}, optimizer_kind="adamw_fp32", optimizer_tensors=_make_opt_state("adamw_fp32", ad_t, 1), rng_tensors=rng_ok, metadata=meta_in)
    assert len(load_boundary_checkpoint(ckpt_torch)["rng_tensors"]) == 5
    # Wrong param key bijection, wrong RNG, wrong step, all-zero moments all fail closed
    with pytest.raises(LoraGateError, match="bijection"):
        save_boundary_checkpoint(tmp_path / "ck_b1", global_step=1, micro_step_in_accum=0, engine="torch-qlora", adapter_tensors=ad_t, adapter_config={"r": 2, "lora_alpha": 16.0, "use_rslora": True}, optimizer_kind="adamw_fp32", optimizer_tensors={"blk.0.attn_k.weight.lora_a.exp_avg": tensor_from_floats([0.1] * 8, (2, 4)), "blk.0.attn_k.weight.lora_a.exp_avg_sq": tensor_from_floats([0.1] * 8, (2, 4)), "blk.0.attn_k.weight.lora_a.step": tensor_from_ints([1], (1,), "I64")}, rng_tensors=rng_ok, metadata=meta_in)
    with pytest.raises(LoraGateError, match="python_rng"):
        save_boundary_checkpoint(tmp_path / "ck_b2", global_step=1, micro_step_in_accum=0, engine="gguf-native", adapter_tensors=ad_t, adapter_config={"r": 2, "lora_alpha": 16.0, "use_rslora": True}, optimizer_kind="ggml_adamw_fp32", optimizer_tensors=_make_opt_state("ggml_adamw_fp32", ad_t, 1), rng_tensors={"bogus": tensor_from_ints([1], (1,), "U8")}, metadata=meta_in)
    with pytest.raises(LoraGateError, match="global_step"):
        save_boundary_checkpoint(tmp_path / "ck_b3", global_step=2, micro_step_in_accum=0, engine="torch-qlora", adapter_tensors=ad_t, adapter_config={"r": 2, "lora_alpha": 16.0, "use_rslora": True}, optimizer_kind="paged_adamw_8bit", optimizer_tensors=_make_opt_state("paged_adamw_8bit", ad_t, 1), rng_tensors=rng_ok, metadata=meta_in)

    ckpt_gg = save_boundary_checkpoint(tmp_path / "ck_gg", global_step=1, micro_step_in_accum=0, engine="gguf-native", adapter_tensors=ad_t, adapter_config={"r": 2, "lora_alpha": 16.0, "use_rslora": True}, optimizer_kind="ggml_adamw_fp32", optimizer_tensors=_make_opt_state("ggml_adamw_fp32", ad_t, 1), rng_tensors=rng_ok, metadata=meta_in)
    assert load_boundary_checkpoint(ckpt_gg)["metadata"]["global_step"] == 1
    assert ck_main(["lora", "resume", str(ckpt_gg), "--verify-only"]) == 0
    assert run_lora_resume(ckpt_gg, out_dir=tmp_path / "resumed_out", finetune_bin=str(real_tr))["status"] == "RESUMED"
    with pytest.raises(LoraTrainingError, match="without producing"):
        run_lora_resume(ckpt_gg, out_dir=tmp_path / "resumed_noop", finetune_bin=str(noop))
    assert validate_rpc_endpoints(["127.0.0.1:50052"], allow_loopback_rpc_tunnel=True) == ["127.0.0.1:50052"]


def test_merge_hmt_golden_cross_format_sha_streaming_merged_gguf_and_dequant(tmp_path: Path) -> None:
    layer = "blk.0.attn_q.weight"
    xof32 = blake3.blake3(b"common-knowledge-svd-v1\x00" + SEED_HEX.encode() + b"\x00" + layer.encode()).digest(length=32)
    assert xof32.hex() == "cd7f7daf0c2cf676f02d4879edea98a1dc46dd7bdedc89d661a0e8454216c7eb"
    assert [hmt_u_from_u64(w).hex() for w in struct.unpack("<4Q", xof32)] == ["0x1.dbd8b032bdf5ep-2", "0x1.4331d5daf2905p-1", "0x1.ad13b9bcf7ba9p-1", "0x1.d78e2c848bd15p-1"]
    assert hmt_u_from_u64(0).hex() == "0x1.0000000000000p-53" and hmt_u_from_u64(0xFFFFFFFFFFFFFFFF).hex() == "0x1.fffffffffffffp-1"
    omega = generate_hmt_omega(2, 4, SEED_HEX, layer)
    assert all(abs(g - float.fromhex(h)) <= 1e-15 for g, h in zip(omega[0], ("-0x1.ae4ec5bafa1e6p-1", "-0x1.d17173497b706p-1", "0x1.0ba2a613cb264p-1", "-0x1.21dfd25ccbb3bp-2")))
    assert os.environ["OPENBLAS_NUM_THREADS"] == "1" and kbn_sum([1e16, 1.0, -1e16]) == 1.0 and ties_trim_f64([[1.0, -1.0], [1.0, 1.0]], 0.5) == [[1.0, -1.0], [0.0, 0.0]]
    delta = contract_lora_delta_f64([[1.2, -0.3], [-0.4, 0.9], [0.7, 0.5], [-0.8, -0.6]], [[0.6, -0.2, 0.8, 0.1], [0.3, 0.7, -0.4, 0.9]], 1.5)
    assert all(abs(a - b) < 1e-11 for a, b in zip(exact_svd_lapack_f64(delta)[1][:2], hmt_randomized_svd_f64(delta, 2, SEED_HEX, layer)[1][:2]))
    with pytest.raises(EnergyFloorError) as e_tiny:
        refactor_delta_to_lora_f64([[1e-200, 0.0], [0.0, 1e-200]], out_rank=1, min_energy=0.95, merge_seed_hex=SEED_HEX, layer_name=layer)
    assert e_tiny.value.exit_code == EXIT_ENERGY_FLOOR
    with pytest.raises(MergeConfigError):
        parse_min_energy(0.94)
    assert subprocess.run([sys.executable, "-m", "ck_core.cli", "merge", "--adapters", "a,b", "--out", str(tmp_path / "m"), "--min-energy", "0.94"], capture_output=True, check=False).returncode == 2
    assert ck_main(["merge", "--adapters", "a,b", "--out", str(tmp_path / "m"), "--weights", "bad"]) == 2

    # Item 6: Cross-format safetensors vs GGUF canonical adapter_sha256 equality & duplicate rejection
    eye4 = [[1.0 if r == c else 0.0 for c in range(4)] for r in range(4)]
    hf_base_bytes = write_safetensors({"model.layers.0.self_attn.q_proj.weight": matrix_to_tensor(eye4), "model.norm.weight": tensor_from_floats([1.0, 1.0], (2,))})
    hf_base_path = tmp_path / "hf_base.safetensors"
    hf_base_path.write_bytes(hf_base_bytes)
    real_base_sha = hashlib.sha256(hf_base_bytes).hexdigest()

    ad1 = _make_adapter_dir(tmp_path / "ad1", a_vals=[[0.5, -0.25, 0.75, 0.1], [-0.2, 0.4, 0.1, -0.6]], b_vals=[[0.8, 0.2], [-0.3, 0.7], [0.5, -0.4], [0.1, 0.9]], rank=2, alpha=4.0, base_sha=real_base_sha, use_rslora=True)
    ad1_gguf = tmp_path / "ad1.gguf"
    export_lora_to_gguf(ad1, ad1_gguf, base_model_sha256=real_base_sha)
    ad2 = _make_adapter_dir(tmp_path / "ad2", a_vals=[[0.3, 0.6, -0.2, 0.5], [0.4, -0.3, 0.8, 0.2]], b_vals=[[-0.2, 0.9], [0.6, -0.1], [0.3, 0.4], [-0.5, 0.7]], rank=2, alpha=4.0, base_sha=real_base_sha)
    # Same logical adapter in safetensors + GGUF MUST collide as duplicate adapter_sha256!
    with pytest.raises(MergeConfigError, match="duplicate adapter_sha256"):
        merge_adapters([ad1, ad1_gguf], tmp_path / "dup_cross")
    r_st = merge_adapters([ad1, ad2], tmp_path / "m_st", weights=[0.5, 0.5], method="dare_ties", out_rank=4, density=0.75, drop_rate=0.1, merge_seed_hex=SEED_HEX)
    r_gg = merge_adapters([ad1_gguf, ad2], tmp_path / "m_gg", weights=[0.5, 0.5], method="dare_ties", out_rank=4, density=0.75, drop_rate=0.1, merge_seed_hex=SEED_HEX)
    assert r_st["sorted_adapters"] == r_gg["sorted_adapters"] and r_st["outputs"] == r_gg["outputs"]

    # Fresh subprocess verifies OPENBLAS_NUM_THREADS=1 overrides pre-set 8 BEFORE numpy loads via ck_runtime.lora
    clean_env = {**os.environ, "OPENBLAS_NUM_THREADS": "8", "MKL_NUM_THREADS": "8", "PYTHONPATH": str(Path(__file__).resolve().parent.parent / "python")}
    blas_probe = subprocess.run([sys.executable, "-c", "import os, sys\nseen=[]\nclass H:\n def find_spec(self, n, p, t=None):\n  if n=='numpy': seen.append((os.environ.get('OPENBLAS_NUM_THREADS'), os.environ.get('MKL_NUM_THREADS')))\n  return None\nsys.meta_path.insert(0, H())\nimport ck_runtime.lora, ck_runtime.cli\nck_runtime.lora.capture_rng_state_tensors(1)\nassert seen == [('1', '1')], seen\n"], env=clean_env, capture_output=True, text=True, check=False)
    assert blas_probe.returncode == 0, blas_probe.stderr

    # Strict non-coercive adapter_config.json types (reject stringified bool "false" & non-numeric alpha)
    bad_ad = _make_adapter_dir(tmp_path / "bad_ad", a_vals=[[0.5, 0.0, 0.0, 0.0]], b_vals=[[0.5], [0.0], [0.0], [0.0]], rank=1, alpha=1.0, base_sha=real_base_sha)
    (bad_ad / "adapter_config.json").write_text(json.dumps({"peft_type": "LORA", "r": 1, "lora_alpha": 1.0, "use_rslora": "false", "base_model_sha256": real_base_sha}), encoding="utf-8")
    with pytest.raises(LoraGateError, match="non-boolean"):
        export_lora_to_gguf(bad_ad, tmp_path / "bad_ad.gguf", base_model_sha256=real_base_sha)
    with pytest.raises(MergeConfigError, match="non-boolean"):
        merge_adapters([bad_ad], tmp_path / "bad_m")

    # Item 5: Safetensors base directory with config.json + tokenizer.json emits complete {arch}.* & tokenizer.ggml.* GGUF measurable by ck fit!
    hf_dir = tmp_path / "hf_model_dir"; hf_dir.mkdir()
    hf_dir_st = hf_dir / "model.safetensors"; hf_dir_st.write_bytes(hf_base_bytes)
    (hf_dir / "config.json").write_text(json.dumps({"model_type": "qwen3", "hidden_size": 2560, "num_hidden_layers": 36, "num_attention_heads": 32, "num_key_value_heads": 8, "head_dim": 128, "intermediate_size": 9728, "vocab_size": 262, "max_position_embeddings": 40960, "rope_theta": 1000000.0, "rms_norm_eps": 1e-6}), encoding="utf-8")
    _make_bpe_tokenizer(hf_dir / "tokenizer.json", list_merges=True)
    r_mm = merge_adapters([ad1, ad2], tmp_path / "mm_st", method="linear", out_rank=4, output_kind="merged-model", base_safetensors_path=hf_dir_st)
    mm_raw = (tmp_path / "mm_st" / "model.gguf").read_bytes()
    mm_meta, mm_t = read_gguf_tensors(mm_raw, require_v3=True)
    assert mm_meta["general.type"] == "model" and r_mm["svd_algorithm"] == "none_full_rank" and mm_meta["qwen3.embedding_length"] == 2560 and mm_meta["qwen3.block_count"] == 36 and mm_meta["tokenizer.ggml.model"] == "gpt2" and len(mm_meta["tokenizer.ggml.tokens"]) == 262 and "h e" in mm_meta["tokenizer.ggml.merges"]
    assert fit_mod._arch_from_gguf_header(parse_gguf_header(mm_raw, require_v3=True, skip_large_arrays=True))[0].hidden_size == 2560
    assert evaluate_fit(str(tmp_path / "mm_st" / "model.gguf"), mode="infer-gguf", context_length=2048, backend="cpu", vram_gib=16.0, free_disk_gib=50.0)["arch"] == "qwen3"
    assert {"blk.0.attn_q.weight", "output_norm.weight"} == set(mm_t.keys()) and tensor_to_f64_matrix(mm_t["blk.0.attn_q.weight"][0]) != eye4

    # Q4_0 GGUF base with GGUF_TYPE_ARRAY metadata (tokenizer.ggml.tokens + scores): rejected without --allow-dequant-merge, succeeds with --allow-dequant-merge
    q4_raw = _build_q4_gguf(dims_2d=(32, 2), include_array_meta=True)
    q4_path, q4_sha = tmp_path / "base_q4.gguf", hashlib.sha256(q4_raw).hexdigest()
    q4_path.write_bytes(q4_raw)
    ad_q4 = _make_adapter_dir(tmp_path / "ad_q4", a_vals=[[0.1] * 32], b_vals=[[0.5], [-0.5]], rank=1, alpha=1.0, base_sha=q4_sha)
    with pytest.raises(MergeConfigError, match="allow-dequant-merge"):
        merge_adapters([ad_q4], tmp_path / "mm_q4_fail", method="linear", out_rank=1, output_kind="merged-model", base_gguf_path=q4_path)
    r_q4 = merge_adapters([ad_q4], tmp_path / "mm_q4_ok", method="linear", out_rank=1, output_kind="merged-model", base_gguf_path=q4_path, allow_dequant_merge=True)
    q4_meta, q4_t = read_gguf_tensors((tmp_path / "mm_q4_ok" / "model.gguf").read_bytes(), require_v3=True)
    assert q4_meta["general.type"] == "model" and q4_meta["general.file_type"] == 0 and q4_meta["tokenizer.ggml.tokens"] == ["<unk>", "hello", "world"] and q4_meta["tokenizer.ggml.scores"] == [0.0, -1.5, -2.5]
    assert set(q4_t.keys()) == {"blk.0.attn_q.weight", "output_norm.weight"} and "model.gguf" in r_q4["outputs"]
    # Mixed F16+BF16 safetensors base normalizes cleanly to ALL_F32 model.gguf
    mix_b = write_safetensors({"model.layers.0.self_attn.q_proj.weight": matrix_to_tensor(eye4, "F16"), "model.norm.weight": tensor_from_floats([1.0, 1.0], (2,), "BF16")})
    mix_p = tmp_path / "mix_base.safetensors"; mix_p.write_bytes(mix_b)
    ad_mix = _make_adapter_dir(tmp_path / "ad_mix", a_vals=[[0.1, 0.2, 0.3, 0.4]], b_vals=[[0.5], [-0.5], [0.2], [0.1]], rank=1, alpha=1.0, base_sha=hashlib.sha256(mix_b).hexdigest())
    merge_adapters([ad_mix], tmp_path / "mm_mix", method="linear", out_rank=1, output_kind="merged-model", base_safetensors_path=mix_p)
    assert validate_gguf_bytes((tmp_path / "mm_mix" / "model.gguf").read_bytes(), require_v3=True)["file_type"] == 0
    assert dare_mask_and_rescale_f64([[1.0, 2.0]], 0.25, SEED_HEX, BASE_SHA_A, layer) == dare_mask_and_rescale_f64([[1.0, 2.0]], 0.25, SEED_HEX, BASE_SHA_A, layer)
