"""RoboArena baseline policy configs."""

from typing import TypeAlias

import openpi.models.model as _model
import openpi.models.pi0_config as pi0_config
import openpi.models.pi0_fast as pi0_fast
import openpi.models.tokenizer as _tokenizer
import openpi.policies.droid_policy as droid_policy
import openpi.transforms as _transforms

ModelType: TypeAlias = _model.ModelType


def get_ubx_lxc_configs():
    # Import here to avoid circular imports.
    from openpi.training.config import AssetsConfig
    from openpi.training.config import DataConfig
    from openpi.training.config import SimpleDataConfig
    from openpi.training.config import TrainConfig
    from openpi.training.config import LeRobotUbxDataConfig
    import openpi.training.weight_loaders as weight_loaders

    return [
        TrainConfig(
            name="lixc_pi05_tianyi_pickup_apple_with_hands",
            # exp_name="lixc_apple_in_basket_simple_30hz_v21",
            # exp_name="lixc_apple_in_basket_simple_60hz_v21",
            exp_name="lixc_apple_in_basket_simple_60hz_v30",
            checkpoint_base_dir="/hard_disk/OPENPI/openpi-assets/checkpoints",
            model=pi0_config.Pi0Config(
                pi05=True,
                paligemma_variant="gemma_2b_lora",
                action_expert_variant="gemma_300m_lora",
                action_dim=32,  
                action_horizon=50,
            ),
            data=LeRobotUbxDataConfig(
                # repo_id="/hard_disk/lerobot/dataset/tianyi/test_20260119/apple_in_basket_simple_30hz_v21",  
                # repo_id="/hard_disk/lerobot/dataset/tianyi/test_20260114/apple_in_basket_20260112_simple_v21",
                repo_id="/hard_disk/lerobot/dataset/tianyi/test_20260114/apple_in_basket_20260112_simple_cleaned",
                base_config=DataConfig(prompt_from_task=True),
                assets=AssetsConfig(
                    assets_dir="/hard_disk/OPENPI/openpi-assets/checkpoints/pi05_droid/assets",
                    asset_id="lixc_tianyi_with_hands",
                ),
                # default_prompt="pick up the apple on the table into the basket.",
                repack_transforms=_transforms.Group(
                    inputs=[
                        _transforms.RepackTransform({
                            "images": {
                                "cam_high": "observation.images.head_color",
                            },
                            "state": "observation.state",  
                            "actions": "action", 
                            "prompt": "task",
                        }),
                    ]
                ),
                action_sequence_keys = ("action",),
            ),
            freeze_filter=pi0_config.Pi0Config(
                paligemma_variant="gemma_2b_lora", action_expert_variant="gemma_300m_lora"
            ).get_freeze_filter(),
            # Turn off EMA for LoRA finetuning.
            ema_decay=None,
            # Load pre-trained Pi0.5 base model
            weight_loader=weight_loaders.CheckpointWeightLoader("/hard_disk/OPENPI/openpi-assets/checkpoints/pi05_droid/params"),
            num_train_steps=30000,
            batch_size=4,
        ), 
        TrainConfig(
            name="lixc_pi05_tianyi_pickup_apple_with_hands_v30",
            exp_name="lixc_apple_in_basket_simple_60hz_v30",
            checkpoint_base_dir="/hard_disk/OPENPI/openpi-assets/checkpoints",
            model=pi0_config.Pi0Config(
                pi05=True,
                paligemma_variant="gemma_2b_lora",
                action_expert_variant="gemma_300m_lora",
                action_dim=32,  
                action_horizon=50,
            ),
            data=LeRobotUbxDataConfig(
                repo_id="/hard_disk/lerobot/dataset/tianyi/test_20260114/apple_in_basket_20260112_simple_cleaned",
                base_config=DataConfig(prompt_from_task=True),
                assets=AssetsConfig(
                    assets_dir="/hard_disk/OPENPI/openpi-assets/checkpoints/pi05_droid/assets",
                    asset_id="lixc_tianyi_with_hands",
                ),
                # default_prompt="pick up the apple on the table into the basket.",
                repack_transforms=_transforms.Group(
                    inputs=[
                        _transforms.RepackTransform({
                            "images": {
                                "cam_high": "observation.images.head_color",
                            },
                            "state": "observation.state",  
                            "actions": "action", 
                            "prompt": "task",
                        }),
                    ]
                ),
                action_sequence_keys = ("action",),
            ),
            freeze_filter=pi0_config.Pi0Config(
                paligemma_variant="gemma_2b_lora", action_expert_variant="gemma_300m_lora"
            ).get_freeze_filter(),
            # Turn off EMA for LoRA finetuning.
            ema_decay=None,
            # Load pre-trained Pi0.5 base model
            weight_loader=weight_loaders.CheckpointWeightLoader("/hard_disk/OPENPI/openpi-assets/checkpoints/pi05_droid/params"),
            num_train_steps=30000,
            batch_size=4,
        ), 
    ]
