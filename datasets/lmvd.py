
"""
This file contains the LMVD dataset class and dataloader.
"""

from pathlib import Path
from typing import Union

import torch
from torch.utils import data
from torch.nn.utils.rnn import pad_sequence
import numpy as np
import random


def seed_worker(worker_id):
    worker_seed = 42 + worker_id
    np.random.seed(worker_seed)
    random.seed(worker_seed)


class LMVD(data.Dataset):
    def __init__(self, root: Union[str, Path]):
        self.root = root if isinstance(root, Path) else Path(root)

        self.features = []
        self.labels = []
with open(self.root / "labels.csv", "r") as f:
            for line in f:
                sample = line.strip().split(",")

                if len(sample) < 2:
                    continue

                s_id = sample[0].strip()

                # Exclude invalid samples.
                if not s_id or "index" in s_id or s_id in excluded_ids:
                    continue

                s_label = int(sample[1].strip())
                self.labels.append(s_label)

                # Load visual and audio features.
                v_feature_path = (
                    self.root / "Visual_feature" / f"{s_id}_visual.npy"
                )
                a_feature_path = (
                    self.root / "Audio_feature" / f"{s_id}.npy"
                )

                v_feature = np.load(v_feature_path)
                a_feature = np.load(a_feature_path)

                # Align audio and visual sequence lengths.
                T_v, T_a = v_feature.shape[0], a_feature.shape[0]

                if T_v == T_a:
                    feature = np.concatenate(
                        (v_feature, a_feature), axis=1
                    ).astype(np.float32)
                else:
                    T = min(T_v, T_a)

                    feature = np.concatenate(
                        (v_feature[:T], a_feature[:T]), axis=1
                    ).astype(np.float32)

                self.features.append(feature)

        print(
            f"Samples: {len(self.labels)}, "
            f"positive: {np.sum(self.labels)}, "
            f"negative: {len(self.labels) - np.sum(self.labels)}"
        )

    def __getitem__(self, i: int):
        feature = self.features[i]
        label = self.labels[i]
        return feature, label

    def __len__(self):
        return len(self.labels)


def _collate_fn(batch):
    features, labels = zip(*batch)

    padded_features = pad_sequence(
        [torch.from_numpy(f) for f in features],
        batch_first=True
    )

    padding_mask = (padded_features.sum(dim=-1) != 0).long()

    labels = torch.tensor(labels)

    return padded_features, labels, padding_mask


def get_lmvd_dataloader(
    root: Union[str, Path],
    batch_size: int = 16,
    shuffle: bool = True
):
    """
    Get the dataloader for the LMVD dataset.

    Args:
        root: Path to the LMVD dataset.
        batch_size: Batch size. Default is 16.
        shuffle: Whether to shuffle the samples. Default is True.

    Returns:
        dataloader: DataLoader containing all valid LMVD samples.
    """

    dataset = LMVD(root)

    g = torch.Generator()
    g.manual_seed(42)

    dataloader = data.DataLoader(
        dataset,
        batch_size=batch_size,
        collate_fn=_collate_fn,
        shuffle=shuffle,
        generator=g,
        num_workers=0,
        worker_init_fn=seed_worker
    )

    return dataloader
