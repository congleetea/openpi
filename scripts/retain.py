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

def main(args: Args) -> None:
    pret_dir = pathlib.Path(args.pretrained_weights)
    fine_dir = pathlib.Path(args.fine_tuned_weights)
    w_p = _model.restore_params(pret_dir / "params", dtype=jnp.bfloat16)
    w_f = _model.restore_params(fine_dir / "params", dtype=jnp.bfloat16)

    alpha = 0.3

    w_interp = jax.tree.map(
        lambda wp, wf: (1.0 - alpha) * wp + alpha * wf,
        w_p,
        w_f,
    )

    w_interp_ckpt = add_value_wrapper(w_interp)

    ckpt_dir = pathlib.Path(args.result_weights)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    
    with ocp.PyTreeCheckpointer() as ckptr:
        ckptr.save(ckpt_dir, {"params": w_interp_ckpt},)

if __name__ == "__main__":
    main(tyro.cli(Args))
