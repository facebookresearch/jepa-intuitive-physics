# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#

import unittest
from unittest.mock import Mock, patch

import torch
from torch.utils.data import DataLoader, TensorDataset

from evals.intphys_test import eval as intphys


class TestIntPhysMAE(unittest.TestCase):
    @patch.object(intphys.dist, 'all_reduce')
    @patch.object(intphys, 'get_dataset_paths', return_value=['.'])
    def test_loss_uses_decoder_predictions(self, _paths, _reduce):
        clip = torch.zeros(1, 3, 4, 224, 224)
        dataset = TensorDataset(clip, torch.tensor([0]))
        dataset.tasks = ['example']
        # Two temporal tokens, one visible and one masked. The full pass
        # gives a target of 1, and the masked pass predicts 3.
        encoder = Mock(side_effect=[
            torch.ones(1, 2, 1),
            torch.full((1, 1, 1), 3.0),
        ])
        data = DataLoader(dataset), None
        with patch.object(intphys, 'init_data', return_value=data):
            losses, _, _ = intphys.extract_losses(
                device='cpu',
                encoder=encoder,
                target_encoder=None,
                predictor=None,
                transform=None,
                dataset='intphys-test',
                frames_per_clip=4,
                patch_size=224,
                is_mae=True,
                mae_decoder_blocks=1,
            )

        self.assertEqual(losses.item(), 2.0)
