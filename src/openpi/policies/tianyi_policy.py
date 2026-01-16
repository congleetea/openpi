import dataclasses
from typing import ClassVar

import einops
import numpy as np

from openpi import transforms


@dataclasses.dataclass(frozen=True)
class TianyiInputs(transforms.DataTransformFn):
    """Inputs for the Tianyi policy.

    Expected inputs:
    - images: dict[name, img] where img is [channel, height, width]. name must be in EXPECTED_CAMERAS.
    - state: [14]
    - actions: [action_horizon, 14]
    """

    # The expected cameras names. All input cameras must be in this set. Missing cameras will be
    # replaced with black images and the corresponding `image_mask` will be set to False.
    EXPECTED_CAMERAS: ClassVar[tuple[str, ...]] = ("cam_high", "cam_low", "cam_left_wrist", "cam_right_wrist")

    def __call__(self, data: dict) -> dict:
        data = _decode_tianyi(data)

        in_images = data["images"]
        if set(in_images) - set(self.EXPECTED_CAMERAS):
            raise ValueError(f"Expected images to contain {self.EXPECTED_CAMERAS}, got {tuple(in_images)}")

        # Assume that base image always exists.
        base_image = in_images["cam_high"]
        images = {
            "base_0_rgb": base_image,
        }
        image_masks = {
            "base_0_rgb": np.True_,
        }

        # Add the extra images.
        extra_image_names = {
            "left_wrist_0_rgb": "cam_left_wrist",
            "right_wrist_0_rgb": "cam_right_wrist",
        }
        for dest, source in extra_image_names.items():
            if source in in_images:
                images[dest] = in_images[source]
                image_masks[dest] = np.True_
            else:
                images[dest] = np.zeros_like(base_image)
                image_masks[dest] = np.False_

        inputs = {
            "image": images,
            "image_mask": image_masks,
            "state": data["state"],
        }

        # Actions are only available during training.
        if "actions" in data:
            actions = np.asarray(data["actions"])
            inputs["actions"] = actions

        if "prompt" in data:
            inputs["prompt"] = data["prompt"]
        # print(f"input>>>>>>>>>>>>>>> prompt: {inputs.get('prompt', None)}")
        # print(f"input>>>>>>>>>>>>>>> state : {inputs['state']}")
        # print(f"input>>>>>>>>>>>>>>> action: {inputs['actions']}")
        # i = 0
        # for action in inputs['actions']:
        #     i += 1
        #     diff = action - inputs['state']
        #     max = np.max(np.abs(diff))
        #     print(f"  step {i}, action diff: {action - inputs['state']}")
        #     if max > 0.5:
        #         print(f"  !!!!! step {i}, max action diff too large: {max} !!!!!")
        #         print(f"input>>>>>>>>>>>>>>> action: {action}")

        return inputs


@dataclasses.dataclass(frozen=True)
class TianyiOutputs(transforms.DataTransformFn):
    """Outputs for the Tianyi policy."""
    def __call__(self, data: dict) -> dict:
        actions = np.asarray(data["actions"][:, :26])
        return {"actions": actions}


def _decode_tianyi(data: dict) -> dict:
    state = np.asarray(data["state"])
    def convert_image(img):
        img = np.asarray(img)
        # Convert to uint8 if using float images.
        if np.issubdtype(img.dtype, np.floating):
            img = (255 * img).astype(np.uint8)
        if img.shape[0] == 3:
            img = einops.rearrange(img, "c h w -> h w c")
        return img

    images = data["images"]
    images_dict = {name: convert_image(img) for name, img in images.items()}

    data["images"] = images_dict
    data["state"] = state[:26]
    return data