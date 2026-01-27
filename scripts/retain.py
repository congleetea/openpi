import dataclasses
import tyro
import numpy as np
import jax
import jax.numpy as jnp
from flax import traverse_util
import orbax.checkpoint as ocp
import pathlib

import openpi.models.model as _model

@dataclasses.dataclass
class Args:
    pretrained_weights: str
    fine_tuned_weights: str
    result_weights: str

def add_value_wrapper(params):
    flat = traverse_util.flatten_dict(params)
    flat = {k + ("value",): v for k, v in flat.items()}
    return traverse_util.unflatten_dict(flat)

def print_unique_dtypes(name, params):
    flat = traverse_util.flatten_dict(params)
    dtypes = {v.dtype for v in flat.values()}
    print(f"{name} unique dtypes:", dtypes)

def print_param_dtypes(name, params, max_rows=100):
    flat = traverse_util.flatten_dict(params)
    print(f"\n{name} parameter dtypes (showing up to {max_rows}):")
    for i, (k, v) in enumerate(flat.items()):
        if i >= max_rows:
            break
        # print(str(i) + "  " + "/".join(k) + f": dtype={v.dtype}")
        print(str(i) + "  " + "/".join(k) + f": dtype={v.shape}")


def compare_weights_strict(w_p, w_f):
    flat_p = traverse_util.flatten_dict(w_p)
    flat_f = traverse_util.flatten_dict(w_f)

    # ---- key comparison ----
    keys_p = set(flat_p.keys())
    keys_f = set(flat_f.keys())

    only_p = keys_p - keys_f
    only_f = keys_f - keys_p

    if only_p:
        print("\nKeys only in w_p:")
        for k in sorted(only_p):
            print("  " + "/".join(k))

    if only_f:
        print("\nKeys only in w_f:")
        for k in sorted(only_f):
            print("  " + "/".join(k))

    common_keys = sorted(keys_p & keys_f)

    print("Common keys:")
    for k in sorted(common_keys):
        print("  " + "/".join(k))

    # ---- value comparison ----
    diff_count = 0

    for k in common_keys:
        vp = flat_p[k]
        vf = flat_f[k]

        header_printed = False

        # dtype
        if vp.dtype != vf.dtype:
            print("" + "/".join(k))
            # print(f"  dtype mismatch: {vp.dtype} vs {vf.dtype}")
            header_printed = True
            diff_count += 1

        # shape
        elif vp.shape != vf.shape:
            if not header_printed:
                print("" + "/".join(k))
                header_printed = True
            # print(f"  shape mismatch: {vp.shape} vs {vf.shape}")
            diff_count += 1
            continue  # cannot compare values

        # value (exact)
        elif not np.array_equal(vp, vf):
            if not header_printed:
                print("" + "/".join(k))
            diff = vp - vf
            # print("  value mismatch:")
            # print(f"    max abs diff : {np.max(np.abs(diff))}")
            # print(f"    mean abs diff: {np.mean(np.abs(diff))}")
            # print(f"    exact equal  : False")
            diff_count += 1
        else:
            print("EQUAL " + "/".join(k))


    print(f"\nTotal differing parameters: {diff_count}")

def align_trees(w_base, w_lora):
    flat_base = traverse_util.flatten_dict(w_base)
    flat_lora = traverse_util.flatten_dict(w_lora)

    aligned_base = {}
    aligned_lora = {}

    for k in flat_lora:
        if k in flat_base:
            aligned_base[k] = flat_base[k]
        else:
            # missing in pretrained → zeros
            aligned_base[k] = np.zeros_like(flat_lora[k])

        aligned_lora[k] = flat_lora[k]

    return (
        traverse_util.unflatten_dict(aligned_base),
        traverse_util.unflatten_dict(aligned_lora),
    )

def main(args: Args) -> None:
    pret_dir = pathlib.Path(args.pretrained_weights)
    fine_dir = pathlib.Path(args.fine_tuned_weights)

    w_p = _model.restore_params(pret_dir / "params", restore_type=np.ndarray, dtype=jnp.bfloat16)
    w_f = _model.restore_params(fine_dir / "params", restore_type=np.ndarray, dtype=jnp.bfloat16)
    print("read checkpoints")

    alpha = 0.3

    # print_param_dtypes("w_p", w_p)
    # print_param_dtypes("w_f", w_f)
    # compare_weights_strict(w_p, w_f)

    # w_p_aligned, w_f_aligned = align_trees(w_p, w_f)
    
    flat_p = traverse_util.flatten_dict(w_p)
    flat_f = traverse_util.flatten_dict(w_f)
    print("convert weights")

    flat_out = {}
    for k, v_f in flat_f.items():
        print(k)
        if k in flat_p:
            flat_out[k] = (1 - alpha) * flat_p[k] + alpha * v_f
        else:
            flat_out[k] = v_f  # LoRA params
    print("interpolate weights")

    w_interp = traverse_util.unflatten_dict(flat_out)

    w_interp_ckpt = add_value_wrapper(w_interp)

    ckpt_dir = pathlib.Path(args.result_weights)
    # ckpt_dir.mkdir(parents=True, exist_ok=True)
    
    with ocp.PyTreeCheckpointer() as ckptr:
        ckptr.save(ckpt_dir, {"params": w_interp_ckpt},)
    print("write weights")

if __name__ == "__main__":
    main(tyro.cli(Args))
