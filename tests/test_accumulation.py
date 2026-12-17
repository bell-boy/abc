"""A resumed update must consume exactly the same sample stream on every rank."""

import unittest
from unittest.mock import patch

import torch

from abc_minimal.config import TrainConfig
from abc_minimal.dataloader import DataParallelScope, build_train_loader


class AccumulationTest(unittest.TestCase):
    @patch("abc_minimal.dataloader.EpisodeDataset", return_value=range(100))
    def test_loader_resume_and_batch_size(self, _dataset):
        config = TrainConfig(batch_size=2, accumulation_steps=4, train_steps=5, num_workers=0)
        self.assertEqual(config.update_batch_size, 8)
        for rank in range(3):
            scope = DataParallelScope(rank, 3, "shared", rank == 0)
            loader, _ = build_train_loader(
                config, config.resolve_mixture(), {}, scope, 2, config.vla_model
            )
            self.assertEqual(len(loader), 12)
            self.assertEqual(loader.batch_size, 2)
            self.assertEqual(list(loader.sampler), list(range(48 + rank, 120 + rank, 3)))

    def test_accumulated_update_matches_full_batch(self):
        from abc_minimal.train_loop import _backward_microbatch

        def run(parts):
            model = torch.nn.Linear(1, 1, bias=False)
            torch.nn.init.constant_(model.weight, 0.5)
            optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
            batches = torch.arange(8.).view(-1, 1).chunk(parts)
            for i, batch in enumerate(batches):
                _backward_microbatch(lambda x: (model(x) - 1).square().mean(),
                                     batch, {}, parts, i == parts - 1)
            optimizer.step()
            return model.weight.detach()

        torch.testing.assert_close(run(4), run(1))
