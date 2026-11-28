import argparse
import csv
import gc
import json
import platform
from pathlib import Path

import torch
import transformers
from transformers import AutoConfig, AutoModel


def kv_cache_bytes(
    num_layers,
    batch_size,
    seq_len,
    num_kv_heads,
    head_dim,
    bytes_per_element=2,
):
    return (
        2 * num_layers * batch_size * seq_len
        * num_kv_heads * head_dim * bytes_per_element
    )


def read_dimensions(config):
    query_heads = config.num_attention_heads

    kv_heads = getattr(config, "num_key_value_heads", None)
    if kv_heads is None:
        kv_heads = query_heads

    head_dim = getattr(config, "head_dim", None)
    if head_dim is None:
        assert config.hidden_size % query_heads == 0
        head_dim = config.hidden_size // query_heads

    return {
        "layers": config.num_hidden_layers,
        "query_heads": query_heads,
        "kv_heads": kv_heads,
        "head_dim": head_dim,
    }


def cache_pairs(cache):
    # Transformers DynamicCache.
    if hasattr(cache, "layers"):
        return [(layer.keys, layer.values) for layer in cache.layers]

    # Older DynamicCache interface.
    if hasattr(cache, "key_cache"):
        return list(zip(cache.key_cache, cache.value_cache))

    # Legacy tuple cache.
    return [(layer[0], layer[1]) for layer in cache]


def unique_storage_bytes(tensors):
    storages = {}
    for tensor in tensors:
        storage = tensor.untyped_storage()
        key = (str(tensor.device), storage.data_ptr())
        storages[key] = storage.nbytes()
    return sum(storages.values())


def cleanup():
    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()


def measure(model, config, dims, batch, length, repeat):
    inputs = outputs = cache = pairs = tensors = None

    row = {
        "model_id": model.name_or_path,
        **dims,
        "attention_type": (
            "MHA" if dims["kv_heads"] == dims["query_heads"] else "GQA"
        ),
        "batch_size": batch,
        "seq_len": length,
        "repeat": repeat,
        "dtype": "float16",
        "attention_backend": config._attn_implementation,
        "formula_bytes": kv_cache_bytes(
            dims["layers"], batch, length,
            dims["kv_heads"], dims["head_dim"],
        ),
        "status": "pending",
        "error_type": "",
        "error_message": "",
        "stage": "input",
    }

    try:
        cleanup()

        # Deterministic synthetic valid tokens; memory-only experiment.
        torch.manual_seed(42)
        inputs = torch.randint(
            low=3,
            high=config.vocab_size,
            size=(batch, length),
            device="cuda",
        )

        torch.cuda.synchronize()
        baseline = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()

        row["baseline_allocated_bytes"] = baseline
        row["stage"] = "prefill"

        with torch.inference_mode():
            outputs = model(
                input_ids=inputs,
                use_cache=True,
                output_attentions=False,
                output_hidden_states=False,
                return_dict=True,
            )

        torch.cuda.synchronize()
        peak = torch.cuda.max_memory_allocated()

        cache = outputs.past_key_values
        pairs = cache_pairs(cache)
        assert len(pairs) == dims["layers"]

        expected_shape = (
            batch, dims["kv_heads"], length, dims["head_dim"]
        )

        for key, value in pairs:
            assert tuple(key.shape) == expected_shape, (
                tuple(key.shape), expected_shape
            )
            assert tuple(value.shape) == expected_shape
            assert key.dtype == value.dtype == torch.float16

        tensors = [tensor for pair in pairs for tensor in pair]
        payload = sum(t.numel() * t.element_size() for t in tensors)
        storage = unique_storage_bytes(tensors)

        # Drop last_hidden_state and the output container, keeping only cache.
        del outputs
        outputs = None

        gc.collect()
        torch.cuda.synchronize()
        retained = torch.cuda.memory_allocated()

        row.update({
            "status": "ok",
            "stage": "complete",
            "cache_tensor_bytes": payload,
            "cache_storage_bytes": storage,
            "retained_allocated_bytes": retained,
            "retained_delta_bytes": retained - baseline,
            "peak_allocated_bytes": peak,
            "peak_delta_bytes": peak - baseline,
            "formula_error_bytes": payload - row["formula_bytes"],
        })

    except torch.cuda.OutOfMemoryError as exc:
        row.update({
            "status": "oom",
            "error_type": type(exc).__name__,
            "error_message": str(exc)[:1000],
        })

    finally:
        inputs = outputs = cache = pairs = tensors = None
        cleanup()

    return row


def append_row(path, row):
    fields = [
        "model_id", "attention_type",
        "layers", "query_heads", "kv_heads", "head_dim",
        "batch_size", "seq_len", "repeat", "dtype",
        "attention_backend", "status", "stage",
        "formula_bytes", "cache_tensor_bytes", "cache_storage_bytes",
        "baseline_allocated_bytes", "retained_allocated_bytes",
        "retained_delta_bytes", "peak_allocated_bytes",
        "peak_delta_bytes", "formula_error_bytes",
        "error_type", "error_message",
    ]

    exists = path.exists() and path.stat().st_size > 0
    with path.open("a", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--mode", choices=["smoke", "sweep", "stress"], required=True
    )
    parser.add_argument("--length", type=int, default=2048)
    args = parser.parse_args()

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)

    config = AutoConfig.from_pretrained(args.model)
    dims = read_dimensions(config)

    print(args.model, dims, flush=True)

    # No automatic CPU offload; all parameters must be on this GPU.
    model = AutoModel.from_pretrained(
        args.model,
        dtype=torch.float16,
        attn_implementation="sdpa",
    ).to("cuda").eval()

    config = model.config
    assert all(p.device.type == "cuda" for p in model.parameters())
    assert config._attn_implementation == "sdpa"

    metadata = {
        "model_id": args.model,
        "revision": getattr(config, "_commit_hash", None),
        "dimensions": dims,
        "max_position_embeddings": config.max_position_embeddings,
        "weight_bytes": unique_storage_bytes(model.parameters()),
        "dtype": "float16",
        "attention_backend": config._attn_implementation,
        "forward_path": "AutoModel backbone; no vocabulary logits",
        "python": platform.python_version(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "gpu": torch.cuda.get_device_name(0),
    }
    output.with_suffix(".metadata.json").write_text(
        json.dumps(metadata, indent=2)
    )

    # One warm-up forward before collecting measurements.
    warmup = torch.ones((1, 64), dtype=torch.long, device="cuda")
    with torch.inference_mode():
        warmup_output = model(
            input_ids=warmup,
            use_cache=True,
            return_dict=True,
        )
    torch.cuda.synchronize()
    del warmup_output, warmup
    cleanup()

    if args.mode == "smoke":
        settings = [(1, 512)]
        repeats = 1
    elif args.mode == "sweep":
        settings = [
            (1, length) for length in [512, 1024, 2048, 4096, 8192]
        ]
        repeats = 3
    else:
        settings = [
            (batch, args.length) for batch in [1, 2, 4, 8, 16, 32]
        ]
        repeats = 1

    for batch, length in settings:
        if length > config.max_position_embeddings:
            raise ValueError("Requested length exceeds configured context limit.")

        for repeat in range(repeats):
            row = measure(model, config, dims, batch, length, repeat)
            append_row(output, row)

            print(
                f"B={batch}, T={length}, repeat={repeat}, "
                f"status={row['status']}, "
                f"formula={row['formula_bytes']}, "
                f"payload={row.get('cache_tensor_bytes')}, "
                f"retained_delta={row.get('retained_delta_bytes')}",
                flush=True,
            )

            if row["status"] == "oom":
                # End this worker after OOM. The next job gets a new process.
                if args.mode == "stress":
                    return
                break


if __name__ == "__main__":
    main()
