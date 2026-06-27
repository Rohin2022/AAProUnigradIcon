import logging
import os
import random

import itk
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

logger = logging.getLogger(__name__)

# Maximum number of consecutive load attempts before giving up entirely.
_MAX_RETRIES = 10


class AAProHybridDataset(torch.utils.data.Dataset):
    def __init__(
        self,
        data_path,
        ids_csv,                  # list of bdmap ids
        num_datapoints=100000,
        paired_csv=None,          # optional: ct0_bdmap, ct1_bdmap
        paired_ratio=0.3,         # probability of using paired sample
        desired_shape=None,
        device="cpu",
        clip_min=-1000,
        clip_max=1000,
    ):
        """
        data_path/
            bdmap_id/
                ct.nii.gz
        """
        self.data_path = data_path
        self.desired_shape = desired_shape
        self.device = device
        self.paired_ratio = paired_ratio
        self.clip_min = clip_min
        self.clip_max = clip_max
        self.num_datapoints = num_datapoints

        # -----------------------
        # Load single IDs
        # -----------------------
        df_ids = pd.read_csv(ids_csv)
        self.ids = df_ids["BDMAP_ID"].tolist()

        # -----------------------
        # Optional paired dataset
        # -----------------------
        self.has_pairs = paired_csv is not None
        self.pairs = []

        if self.has_pairs:
            df_pairs = pd.read_csv(paired_csv)
            self.pairs = list(
                zip(
                    df_pairs["ct0_bdmap"].tolist(),
                    df_pairs["ct1_bdmap"].tolist(),
                )
            )

    def __len__(self):
        return self.num_datapoints

    # -----------------------
    # IO + preprocessing
    # -----------------------
    def load_ct(self, bdmap_id):
        path = os.path.join(self.data_path, bdmap_id, "ct.nii.gz")
        img = itk.imread(path)
        img = torch.tensor(np.asarray(img))[None, None]  # (1,1,D,H,W)
        return self.process(img)

    def process(self, img):
        img = img.to(self.device)
        img = torch.clip(img.float(), self.clip_min, self.clip_max)
        img = (img - self.clip_min) / (self.clip_max - self.clip_min)

        if self.desired_shape is not None:
            img = F.interpolate(
                img, self.desired_shape, mode="trilinear", align_corners=False
            )

        return img.cpu()

    # -----------------------
    # Sampling helpers
    # -----------------------
    def sample_random_id(self):
        return random.choice(self.ids)

    def sample_pair(self):
        if (not self.has_pairs) or (len(self.pairs) == 0):
            return self.sample_random_id(), self.sample_random_id()
        return random.choice(self.pairs)

    # -----------------------
    # Main
    # -----------------------
    def __getitem__(self, idx):
        for attempt in range(_MAX_RETRIES):
            use_pair = self.has_pairs and random.random() < self.paired_ratio

            if use_pair:
                id_a, id_b = self.sample_pair()
            else:
                id_a = self.sample_random_id()
                id_b = self.sample_random_id()

            try:
                img_a = self.load_ct(id_a)
                img_b = self.load_ct(id_b)
                return img_a, img_b

            except Exception as e:
                # Log at WARNING so it shows up without drowning the console,
                # then draw a completely fresh sample on the next attempt.
                if use_pair:
                    logger.warning(
                        "Failed to load pair (%s, %s) on attempt %d/%d: %s. "
                        "Sampling a new pair.",
                        id_a, id_b, attempt + 1, _MAX_RETRIES, e,
                    )
                else:
                    logger.warning(
                        "Failed to load (%s, %s) on attempt %d/%d: %s. "
                        "Sampling new IDs.",
                        id_a, id_b, attempt + 1, _MAX_RETRIES, e,
                    )

        raise RuntimeError(
            f"Could not load a valid sample after {_MAX_RETRIES} attempts "
            f"(last tried: {id_a!r}, {id_b!r}). "
            "Check your data path and CSV for corrupt / missing files."
        )