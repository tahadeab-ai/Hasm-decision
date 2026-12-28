"""Zero-download synthetic ModernBERT dynamic-shape ONNX export regression test.

Verifies that exporting a tiny ModernBertModel wrapper with dummy sequence length 105
produces an ONNX graph that runs cleanly on variable (batch, seq_len) shapes
(1, 17), (1, 109), (1, 133), and (2, 63) with bool marker_mask and max_abs_diff < 1e-4.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
ort = pytest.importorskip("onnxruntime")

from hasm_decision.export.onnx_exporter import configure_encoder_for_onnx_export  # noqa: E402
from hasm_decision.packs.core_onnx import cast_feed_for_session  # noqa: E402


class _TinyLayaCoreWrap(torch.nn.Module):
    """Minimal ModernBERT + marker scorer matching hasm-decision-core ONNX signature."""

    def __init__(self, hidden_size: int = 64, num_layers: int = 2, num_heads: int = 4) -> None:
        super().__init__()
        cfg = transformers.ModernBertConfig(
            vocab_size=256,
            hidden_size=hidden_size,
            num_hidden_layers=num_layers,
            num_attention_heads=num_heads,
            intermediate_size=hidden_size * 2,
            pad_token_id=0,
            bos_token_id=1,
            eos_token_id=2,
            cls_token_id=1,
            sep_token_id=2,
            reference_compile=False,
            attn_implementation="eager",
        )
        self.encoder = transformers.ModernBertModel(cfg)
        configure_encoder_for_onnx_export(self.encoder)
        self.qtype_emb = torch.nn.Embedding(4, hidden_size)
        self.scorer = torch.nn.Linear(hidden_size, 1)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        marker_pos: torch.Tensor,
        marker_mask: torch.Tensor,
        qtype: torch.Tensor,
    ) -> torch.Tensor:
        hidden = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        bsz, k = marker_pos.shape
        gather_idx = marker_pos.unsqueeze(-1).expand(bsz, k, hidden.size(-1))
        gathered = torch.gather(hidden, dim=1, index=gather_idx)
        qt = self.qtype_emb(qtype).unsqueeze(1)
        logits = self.scorer(gathered + qt).squeeze(-1)
        return logits.masked_fill(~marker_mask.bool(), -1e4)


def _make_inputs(bsz: int, seq_len: int, k: int = 5) -> tuple[torch.Tensor, ...]:
    rng = torch.Generator().manual_seed(42 + bsz * 1000 + seq_len)
    input_ids = torch.randint(1, 200, (bsz, seq_len), generator=rng, dtype=torch.long)
    attention_mask = torch.ones((bsz, seq_len), dtype=torch.long)
    pos = torch.arange(1, 1 + k, dtype=torch.long).unsqueeze(0).expand(bsz, k).clone()
    marker_mask = torch.ones((bsz, k), dtype=torch.bool)
    if bsz > 1:
        marker_mask[1, -1] = False
    qtype = torch.zeros((bsz,), dtype=torch.long)
    return input_ids, attention_mask, pos, marker_mask, qtype


def test_modernbert_dynamic_onnx_variable_shapes(tmp_path: Path) -> None:
    torch.manual_seed(7)
    model = _TinyLayaCoreWrap().eval()
    onnx_path = tmp_path / "tiny_core_fp32.onnx"

    # Intentionally export with dummy length 105 (the exact length frozen in v0.3.1!)
    dummy = _make_inputs(1, 105, k=5)
    torch.onnx.export(
        model,
        dummy,
        str(onnx_path),
        input_names=["input_ids", "attention_mask", "marker_pos", "marker_mask", "qtype"],
        output_names=["logits"],
        dynamic_axes={
            "input_ids": {0: "bs", 1: "s"},
            "attention_mask": {0: "bs", 1: "s"},
            "marker_pos": {0: "bs", 1: "k"},
            "marker_mask": {0: "bs", 1: "k"},
            "qtype": {0: "bs"},
            "logits": {0: "bs", 1: "k"},
        },
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])

    for bsz, seq_len in ((1, 17), (1, 109), (1, 133), (2, 63)):
        inputs = _make_inputs(bsz, seq_len, k=5)
        with torch.no_grad():
            pt_out = model(*inputs).numpy()
        feed = cast_feed_for_session(
            sess,
            {
                "input_ids": inputs[0].numpy(),
                "attention_mask": inputs[1].numpy(),
                "marker_pos": inputs[2].numpy(),
                "marker_mask": inputs[3].numpy(),
                "qtype": inputs[4].numpy(),
            },
        )
        ort_out = sess.run(["logits"], feed)[0]
        assert ort_out.shape == pt_out.shape
        max_diff = float(np.max(np.abs(ort_out - pt_out)))
        assert max_diff < 1e-4, f"Shape ({bsz}, {seq_len}) max_abs_diff={max_diff:.6f}"
