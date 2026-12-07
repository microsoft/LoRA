#  ------------------------------------------------------------------------------------------
#  Copyright (c) Microsoft Corporation. All rights reserved.
#  Licensed under the MIT License (MIT). See LICENSE in the repo root for license information.
#  ------------------------------------------------------------------------------------------
import copy
import io
import unittest

import torch
import torch.nn as nn

import loralib as lora


class CheckpointTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        torch.set_num_threads(2)

    def test_full_checkpoint_roundtrip(self):
        factories = [
            lambda: lora.Linear(4, 3, r=2),
            lambda: lora.Linear(4, 3, r=2, fan_in_fan_out=True),
            lambda: lora.Embedding(8, 4, r=2),
            lambda: lora.MergedLinear(4, 6, r=2, enable_lora=[True, False, True]),
            lambda: lora.Conv2d(2, 3, 3, r=2),
        ]
        inputs = [
            torch.randn(2, 4),
            torch.randn(2, 4),
            torch.tensor([[1, 2], [3, 4]]),
            torch.randn(2, 4),
            torch.randn(2, 2, 5, 5),
        ]
        for factory, x in zip(factories, inputs):
            for eval_mode in (False, True):
                with self.subTest(layer=factory().__class__.__name__, eval=eval_mode):
                    source = factory()
                    with torch.no_grad():
                        source.lora_A.normal_(std=0.2)
                        source.lora_B.normal_(std=0.2)
                    source.train(not eval_mode)
                    expected = source(x).detach()
                    original = copy.deepcopy(source.state_dict())
                    checkpoint = lora.unmerged_state_dict(source)
                    for key, value in source.state_dict().items():
                        torch.testing.assert_close(value, original[key], rtol=0, atol=0)
                    self.assertEqual(source.merged, eval_mode)
                    self.assertEqual(source.training, not eval_mode)

                    buffer = io.BytesIO()
                    torch.save(checkpoint, buffer)
                    buffer.seek(0)
                    restored = factory()
                    restored.load_state_dict(torch.load(buffer, weights_only=True))
                    torch.testing.assert_close(restored(x), expected)
                    restored.eval()
                    torch.testing.assert_close(restored(x), expected)

    def test_snapshot_preserves_mixed_modes_and_does_not_alias_model(self):
        model = nn.Sequential(
            lora.Linear(4, 4, r=2, lora_dropout=0.5),
            nn.BatchNorm1d(4),
            lora.Linear(4, 3, r=2, merge_weights=False),
        )
        with torch.no_grad():
            model[0].lora_B.fill_(0.25)
        model[0].eval()
        model[0].lora_dropout.train()
        before = copy.deepcopy(model.state_dict())
        modes = [module.training for module in model.modules()]
        checkpoint = lora.unmerged_state_dict(model)
        self.assertEqual([module.training for module in model.modules()], modes)
        self.assertTrue(model[0].merged)
        self.assertFalse(model[2].merged)
        self.assertEqual(checkpoint._metadata, before._metadata)
        for name, value in model.state_dict().items():
            torch.testing.assert_close(value, before[name], rtol=0, atol=0)
        frozen = copy.deepcopy(checkpoint)
        with torch.no_grad():
            model[0].lora_A.add_(1)
            model[1].running_mean.add_(1)
        for name, value in checkpoint.items():
            torch.testing.assert_close(value, frozen[name], rtol=0, atol=0)

    def test_snapshot_failure_restores_model(self):
        model = lora.Linear(4, 3, r=2, lora_dropout=0.5)
        with torch.no_grad():
            model.lora_B.fill_(0.25)
        model.eval()
        before = model.weight.detach().clone()

        def fail(module, prefix, keep_vars):
            raise RuntimeError('checkpoint hook failed')

        handle = model.register_state_dict_pre_hook(fail)
        try:
            with self.assertRaisesRegex(RuntimeError, 'checkpoint hook failed'):
                lora.unmerged_state_dict(model)
        finally:
            handle.remove()
        torch.testing.assert_close(model.weight, before, rtol=0, atol=0)
        self.assertTrue(model.merged)
        self.assertFalse(model.training)
        self.assertFalse(model.lora_dropout.training)

    def test_snapshot_preserves_pending_input_gradient(self):
        model = lora.Linear(4, 3, r=2)
        with torch.no_grad():
            model.lora_B.fill_(0.25)
        model.eval()
        reference = copy.deepcopy(model)
        x = torch.randn(2, 4, requires_grad=True)
        reference_x = x.detach().clone().requires_grad_()
        loss = model(x).square().sum()
        lora.unmerged_state_dict(model)
        loss.backward()
        reference(reference_x).square().sum().backward()
        torch.testing.assert_close(x.grad, reference_x.grad, rtol=0, atol=0)


if __name__ == '__main__':
    unittest.main()
