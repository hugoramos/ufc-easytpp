import unittest

import numpy as np
import torch
import os
import sys

# Get the directory of the current file
current_file_path = os.path.abspath(__file__)
sys.path.append(os.path.dirname(os.path.dirname(current_file_path)))

from easy_tpp.model import TorchALiTHP as ALiTHP
from easy_tpp.model.torch_model.torch_alithp import alibi_slopes
from easy_tpp.preprocess.dataset import get_data_loader
from easy_tpp.config_factory import DataSpecConfig, ModelConfig
from easy_tpp.utils import load_json
from easy_tpp.preprocess.dataset import TPPDataset, EventTokenizer


class TestALiTHP(unittest.TestCase):
    def setUp(self):
        """Set up the test environment."""
        torch.manual_seed(0)
        self.data_file = 'synthetic_data.json'
        self.batch_size = 4
        self.input_data = self._make_json_2_dict(self.data_file)
        self.dataset = TPPDataset(self.input_data)

        config = DataSpecConfig.parse_from_yaml_config({'num_event_types': 3,
                                                        'batch_size': self.batch_size,
                                                        'pad_token_id': 3})

        self.tokenizer = EventTokenizer(config)

        self.data_loader = get_data_loader(self.dataset, 'torch', self.tokenizer, batch_size=self.batch_size)

        model_config = ModelConfig.parse_from_yaml_config({'hidden_size': 32,
                                                           'num_heads': 4,
                                                           'num_layers': 2,
                                                           'loss_integral_num_sample_per_step': 20,
                                                           'num_event_types': 3,
                                                           'num_event_types_pad': 4,
                                                           'event_pad_index': 3,
                                                           'model_specs': {'alibi_time_scale': 1.0}})
        self.model = ALiTHP(model_config)
        self.model.eval()

    def _make_json_2_dict(self, json_dir):
        json_data = load_json(json_dir)
        res = dict()
        res['time_seqs'] = [x['time_since_start'] for x in json_data]
        res['time_delta_seqs'] = ([np.array(x['time_since_last_event'], dtype=np.float32) for x in json_data])
        res['type_seqs'] = [x['type_event'] for x in json_data]
        return res

    def _causal_inputs(self, batch_size=2, seq_len=10, time_mult=1.0):
        time_seqs = torch.cumsum(torch.rand(batch_size, seq_len), dim=-1) * time_mult
        type_seqs = torch.randint(0, 3, (batch_size, seq_len))
        attention_mask = torch.triu(torch.ones(seq_len, seq_len), diagonal=1).bool()
        attention_mask = attention_mask.unsqueeze(0).expand(batch_size, -1, -1)
        return time_seqs, type_seqs, attention_mask

    def test_model_initialization(self):
        """Sem encoding temporal; slopes fixos (buffer) seguindo a sequência geométrica do artigo."""
        self.assertIsInstance(self.model, ALiTHP)
        self.assertFalse(hasattr(self.model, 'layer_temporal_encoding'))
        self.assertNotIn('slopes', dict(self.model.named_parameters()))
        self.assertTrue(torch.allclose(self.model.slopes, torch.tensor([1 / 4, 1 / 16, 1 / 64, 1 / 256])))
        self.assertTrue(torch.allclose(alibi_slopes(8), torch.tensor([2.0 ** -h for h in range(1, 9)])))

    def test_alibi_bias(self):
        """bias[b, h, i, j] = -m_h * (t_i - t_j) para j <= i."""
        time_seqs = torch.tensor([[0.0, 1.0, 3.0]])
        bias = self.model._compute_alibi_bias(time_seqs)
        self.assertEqual(bias.shape, (1, 4, 3, 3))
        delta = torch.tensor([[0.0, 0.0, 0.0],
                              [1.0, 0.0, 0.0],
                              [3.0, 2.0, 0.0]])
        expected = -self.model.slopes.view(-1, 1, 1) * delta
        self.assertTrue(torch.allclose(bias[0], expected))

    def test_forward_pass(self):
        """Test the forward pass of the model."""
        time_seqs, _, type_seqs, _, attention_mask = next(iter(self.data_loader)).values()
        output = self.model(time_seqs, type_seqs, attention_mask)
        self.assertIsInstance(output, torch.Tensor)
        self.assertEqual(output.shape, (*time_seqs.shape, 32))
        self.assertTrue(torch.isfinite(output).all())

    def test_causality_with_large_time(self):
        """Alterar eventos futuros não muda a saída do passado (com tempos grandes, m_h * Δt >> 1e4)."""
        time_seqs, type_seqs, attention_mask = self._causal_inputs(time_mult=1e6)
        k = 5
        out = self.model(time_seqs, type_seqs, attention_mask)

        time_seqs_2, type_seqs_2 = time_seqs.clone(), type_seqs.clone()
        time_seqs_2[:, k + 1:] += 1e6
        type_seqs_2[:, k + 1:] = (type_seqs_2[:, k + 1:] + 1) % 3
        out_2 = self.model(time_seqs_2, type_seqs_2, attention_mask)

        self.assertTrue(torch.isfinite(out).all())
        self.assertTrue(torch.allclose(out[:, :k + 1], out_2[:, :k + 1]))

    def test_translation_invariance(self):
        """Só Δt entra no modelo: deslocar todos os tempos não muda a saída."""
        time_seqs, type_seqs, attention_mask = self._causal_inputs()
        out = self.model(time_seqs, type_seqs, attention_mask)
        out_shift = self.model(time_seqs + 100.0, type_seqs, attention_mask)
        self.assertTrue(torch.allclose(out, out_shift, atol=1e-5))

    def test_loss_computation(self):
        """Test if the model computes a finite loss."""
        batch = next(iter(self.data_loader)).values()
        loss, num_events = self.model.loglike_loss(batch)
        self.assertTrue(torch.isfinite(loss))
        self.assertGreater(num_events, 0)

    def test_backward_pass(self):
        """Test if the model can perform a backward pass."""
        batch = next(iter(self.data_loader)).values()
        loss = self.model.loglike_loss(batch)
        loss[0].backward()
        for param in self.model.parameters():
            self.assertIsNotNone(param.grad)  # Ensure gradients are computed

    def test_training_step(self):
        """Test a single training step."""
        optimizer = torch.optim.Adam(self.model.parameters(), lr=0.001)
        self.model.train()
        for batch in self.data_loader:
            optimizer.zero_grad()
            loss = self.model.loglike_loss(batch.values())
            loss[0].backward()
            optimizer.step()
            self.assertIsNotNone(loss[0])  # Ensure loss is computed
            break  # Only run one step for the test


if __name__ == '__main__':
    unittest.main()
