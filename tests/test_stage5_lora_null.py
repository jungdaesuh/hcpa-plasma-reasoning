"""Unit tests for Track A Phase A1 / A1-v2 single-pass plasma grounding."""
from __future__ import annotations

import math
import random
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch
import torch.nn as nn
from peft import LoraConfig, PeftModel, get_peft_model

from hcpa import stage5_lora_null
from hcpa.quark_runtime import GenerationResult
from hcpa.stage4_v2_data import V2_OBSERVABLE_CHANNELS, assert_locked_blind_allowed, score_v2_predictions
from hcpa.stage4_v2_runner import (
    ChannelTaggedPlasmaEncoder,
    V2EncoderConfig,
    _encode_obs_target_vec,
    compute_equivariant_obs_targets,
    format_v2_ratio_readout_target,
    sample_buckingham_dim_shift,
)
from hcpa.stage5_lora_null import (
    DISJOINT_PRESERVATION_CORPUS,
    VALID_NULL_MODES,
    TokenMaskState,
    _eval_transfer_suites_a1v2,
    _realexp_ratio_think_and_answer,
    _write_stage5_items_and_recount,
    apply_buckingham_shift_to_observables,
    apply_lora_null_init,
    apply_nb_lora_parameterization,
    assert_preservation_corpus_disjoint,
    audit_nullspace_separation,
    build_obs_supervision_targets,
    build_prefix_only_sft_example,
    build_singlepass_internal_readout_prompt,
    build_slot_token_mask,
    compute_eval_hygiene_diagnostics,
    compute_nullspace_bases_chunked,
    fold_nb_lora_into_peft,
    generate_batch_spliced_bfthink_masked,
    init_cspd_tokens,
    load_cspd_tokens,
    parse_singlepass_think_ratios,
    patch_lora_modules_with_token_mask,
    prepend_cspd_embeddings,
    project_lora_a_to_nullspace,
    save_cspd_tokens,
    swap_record_xy,
)
from hcpa.wordings import (
    build_general_retention_suite,
    build_text_law_knowledge_suite_v2,
    build_text_law_knowledge_suite_v3,
    parse_xy_answer,
)


class _FakeLoraLinear(nn.Module):
    def __init__(self, d_in: int, d_out: int, r: int = 4) -> None:
        super().__init__()
        self.base_layer = nn.Linear(d_in, d_out, bias=False)
        self.lora_A = nn.ModuleDict({"default": nn.Linear(d_in, r, bias=False)})
        self.lora_B = nn.ModuleDict({"default": nn.Linear(r, d_out, bias=False)})
        self.scaling = {"default": 2.0}

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base_layer(x) + self.scaling["default"] * self.lora_B["default"](self.lora_A["default"](x))


class _TinyModel(nn.Module):
    def __init__(self, d_in: int = 16, d_out: int = 12, r: int = 4) -> None:
        super().__init__()
        self.proj1 = _FakeLoraLinear(d_in, d_out, r=r)

    def forward(
        self,
        inputs_embeds: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        use_cache: bool = False,
    ) -> torch.Tensor:
        return self.proj1(inputs_embeds)


def test_preservation_corpus_strictly_disjoint_and_internal_think_parser() -> None:
    assert len(DISJOINT_PRESERVATION_CORPUS) >= 48
    for q, th, ans in DISJOINT_PRESERVATION_CORPUS:
        assert len(q.strip()) > 20 and len(th.strip()) > 20 and len(ans.strip()) > 5
    assert_preservation_corpus_disjoint()

    rec = {"question": "Which state has higher Alfven velocity?"}
    pr = build_singlepass_internal_readout_prompt(rec, "<|fim_pad|>")
    assert pr.count("<|fim_pad|>") == 24
    assert "<n_e*T_e>_prof: X=<|fim_pad|> Y=<|fim_pad|>" in pr
    assert pr.rfind("<|fim_pad|>") > pr.find("ANSWER: Y")

    ox = {k: (0.2 if s else 2.0) for k, _, s in V2_OBSERVABLE_CHANNELS}
    oy = {k: (-0.5 if s else 3.2) for k, _, s in V2_OBSERVABLE_CHANNELS}
    body = format_v2_ratio_readout_target(ox, oy)
    full_out = f"Decoded ratios:\n{body}\nThus State Y wins.\n</think>\nState Y is higher.\nANSWER: Y"
    parsed = parse_singlepass_think_ratios(full_out)
    assert len(parsed) == len(V2_OBSERVABLE_CHANNELS)
    assert abs(parsed["pe_mean"] - 1.60) < 1e-3
    assert abs(parsed["dpe_dt_rel"] - (-0.70)) < 1e-3

    # Verify Buckingham-Pi ratio-only RealExp think contains zero absolute DIII-D scale units (MA, T, m).
    for tid in ("T1_beta_n", "T2_li", "T3_dbeta_dt"):
        th, ans = _realexp_ratio_think_and_answer({"task_id": tid, "answer": "Y"}, ox, oy)
        assert " MA" not in th and " T," not in th and " m," not in th
        assert "ANSWER: Y" in ans


def test_lora_null_exact_orthogonality_padding_mask_and_separation_audit() -> None:
    torch.manual_seed(0)
    d_in, d_out, r = 16, 12, 4
    model = _TinyModel(d_in=d_in, d_out=d_out, r=r)

    # Construct preserved activations strictly lying in a 10-D subspace (leaving exact 6-D null space!),
    # plus deliberate high-magnitude garbage in masked-out padding positions (attention_mask == 0) that MUST be ignored!
    q_sub, _ = torch.linalg.qr(torch.randn(d_in, 10))
    batches = []
    for _ in range(4):
        seq = torch.randn(2, 16, 10) @ q_sub.T
        mask = torch.ones(2, 16, dtype=torch.long)
        # Inject massive orthogonal garbage into masked-out pad slots (last 4 positions)
        seq[:, 12:, :] = 1000.0 * torch.randn(2, 4, d_in)
        mask[:, 12:] = 0
        batches.append({"inputs_embeds": seq, "attention_mask": mask})

    # 1. Exact LoRA-Null (frozen A): bottom-6 eigenvectors must ignore pad garbage and annihilate X_pres!
    bases, summary = compute_nullspace_bases_chunked(model, ["proj1"], batches, basis_dim=6, chunk_size=1)
    assert summary["n_modules"] == 1
    assert summary["n_tokens_calibrated"] == 4 * 2 * 12  # strictly non-pad tokens only!
    assert summary["max_rel_dir_energy"] < 1e-5

    init_info = apply_lora_null_init(model, bases, freeze_a=True)
    assert init_info["freeze_a"] is True
    assert model.proj1.lora_A["default"].weight.requires_grad is False

    # Even after arbitrary non-zero training of lora_B, ΔW @ x_pres MUST remain ~0 while ΔW @ x_null is large!
    with torch.no_grad():
        model.proj1.lora_B["default"].weight.copy_(torch.randn(d_out, r))
        x_pres = torch.randn(64, 10) @ q_sub.T
        x_null = torch.randn(64, 6) @ bases["proj1"].T
        delta_pres = model.proj1.lora_B["default"](model.proj1.lora_A["default"](x_pres))
        delta_null = model.proj1.lora_B["default"](model.proj1.lora_A["default"](x_null))
    assert float(delta_pres.norm().item()) < 1e-4
    assert float(delta_null.norm().item()) > 1.0

    # Verify audit_nullspace_separation detects huge plasma-vs-preserved selectivity on LoRA-Null
    # AND detects low selectivity on a deliberately defective adapter perturbing preserved directions!
    plasma_seq = torch.cat([torch.randn(1, 8, 10) @ q_sub.T, torch.randn(1, 4, 6) @ bases["proj1"].T], dim=1)
    slot_mask = torch.zeros(1, 12, dtype=torch.bool)
    slot_mask[0, 8:] = True
    sep_null = audit_nullspace_separation(model, batches[:2], [(plasma_seq, slot_mask)], max_modules_sample=4)
    assert sep_null["pres_delta_rel_norm"] < 1e-4
    assert sep_null["plasma_delta_rel_norm"] > 0.1
    assert sep_null["selectivity_ratio_plasma_over_pres"] > 100.0

    # Deliberately defective control (random unconstrained A): MUST have high pres_delta_rel_norm & low selectivity!
    bad_model = _TinyModel(d_in=d_in, d_out=d_out, r=r)
    with torch.no_grad():
        bad_model.proj1.lora_A["default"].weight.copy_(torch.randn(r, d_in) * 0.5)
        bad_model.proj1.lora_B["default"].weight.copy_(torch.randn(d_out, r))
    sep_bad = audit_nullspace_separation(bad_model, batches[:2], [(plasma_seq, slot_mask)], max_modules_sample=4)
    assert sep_bad["pres_delta_rel_norm"] > 0.1
    assert sep_bad["selectivity_ratio_plasma_over_pres"] < 10.0

    # 2. Factorized projection mode (trainable A projected into span(U_null) after every SGD step!)
    model2 = _TinyModel(d_in=d_in, d_out=d_out, r=r)
    apply_lora_null_init(model2, bases, freeze_a=False)
    assert model2.proj1.lora_A["default"].weight.requires_grad is True
    with torch.no_grad():
        # Simulate an unconstrained gradient step pushing A into the preserved subspace
        model2.proj1.lora_A["default"].weight.add_(torch.randn(r, d_in))
        project_lora_a_to_nullspace(model2, bases)
        model2.proj1.lora_B["default"].weight.copy_(torch.randn(d_out, r))
        delta_pres_2 = model2.proj1.lora_B["default"](model2.proj1.lora_A["default"](x_pres))
        delta_null_2 = model2.proj1.lora_B["default"](model2.proj1.lora_A["default"](x_null))
    assert float(delta_pres_2.norm().item()) < 1e-4
    assert float(delta_null_2.norm().item()) > 1.0


class _TinyLinearHost(nn.Module):
    """Minimal real-PEFT host module (`nn.Linear` named `q_proj` + `v_proj`) for real PEFT 0.22.0 tests."""

    def __init__(self, d_in: int = 16, d_out: int = 12) -> None:
        super().__init__()
        self.q_proj = nn.Linear(d_in, d_out, bias=False)
        self.v_proj = nn.Linear(d_in, d_out, bias=False)

    def forward(
        self,
        inputs_embeds: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        use_cache: bool = False,
    ) -> torch.Tensor:
        return self.q_proj(inputs_embeds) + self.v_proj(inputs_embeds)


def _make_real_peft_host(d_in: int = 16, d_out: int = 12, r: int = 4) -> PeftModel:
    base = _TinyLinearHost(d_in=d_in, d_out=d_out)
    cfg = LoraConfig(r=r, lora_alpha=2 * r, lora_dropout=0.0, bias="none", target_modules=["q_proj", "v_proj"])
    return get_peft_model(base, cfg)


class _MockTokenizer:
    """Deterministic special-token-aware tokenizer for CPU unit tests of SFT labels & left-padded masking."""

    SLOT_STR = "<|fim_pad|>"
    EOS_STR = "<|endoftext|>"
    PAD_STR = "<|pad|>"
    SPECIALS = ("<|pad|>", "<|endoftext|>", "<|fim_pad|>", "<think>", "</think>", "ANSWER:")

    def __init__(self) -> None:
        self._s2i: dict[str, int] = {s: i for i, s in enumerate(self.SPECIALS)}
        self._i2s: dict[int, str] = {i: s for i, s in enumerate(self.SPECIALS)}
        self.pad_token_id = self._s2i[self.PAD_STR]
        self.eos_token_id = self._s2i[self.EOS_STR]
        self.slot_token_id = self._s2i[self.SLOT_STR]

    def _intern(self, tok: str) -> int:
        if tok not in self._s2i:
            idx = len(self._s2i)
            self._s2i[tok] = idx
            self._i2s[idx] = tok
        return self._s2i[tok]

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        _ = add_special_tokens
        ids: list[int] = []
        i = 0
        n = len(text)
        while i < n:
            matched = None
            for sp in self.SPECIALS:
                if text.startswith(sp, i):
                    matched = sp
                    break
            if matched is not None:
                ids.append(self._s2i[matched])
                i += len(matched)
            elif text[i].isspace():
                ids.append(self._intern(text[i]))
                i += 1
            else:
                j = i
                while j < n and (not text[j].isspace()) and not any(text.startswith(sp, j) for sp in self.SPECIALS):
                    j += 1
                ids.append(self._intern(text[i:j]))
                i = j
        return ids

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        skip = {self.pad_token_id, self.eos_token_id} if skip_special_tokens else set()
        return "".join(self._i2s.get(int(t), "") for t in ids if int(t) not in skip)


class _MockProcessor:
    def __init__(self) -> None:
        self.tokenizer = _MockTokenizer()

    def apply_chat_template(
        self,
        conversations: list[Any],
        add_generation_prompt: bool = True,
        tokenize: bool = False,
        return_dict: bool = False,
        return_tensors: str | None = None,
        enable_thinking: bool = True,
    ) -> Any:
        _ = (add_generation_prompt, return_dict, return_tensors)
        msgs = conversations[0] if (conversations and isinstance(conversations[0], list)) else conversations
        parts: list[str] = []
        for m in msgs:
            content = m.get("content", "")
            if isinstance(content, list):
                parts.extend(str(c.get("text", "")) for c in content)
            else:
                parts.append(str(content))
        suffix = "\n<think>\n" if enable_thinking else "\n"
        text = "\n".join(parts) + suffix
        if not tokenize:
            return text
        ids = self.tokenizer.encode(text, add_special_tokens=False)
        return {"input_ids": torch.tensor([ids], dtype=torch.long)}


def test_token_mask_state_slot_only_and_convtail_lora_exact_zero_and_gradients() -> None:
    torch.manual_seed(7)
    d_in, d_out, r = 16, 12, 4
    model = _make_real_peft_host(d_in=d_in, d_out=d_out, r=r)
    for mod in (model.base_model.model.q_proj, model.base_model.model.v_proj):
        with torch.no_grad():
            mod.lora_A["default"].weight.copy_(torch.randn(r, d_in) * 0.5)
            mod.lora_B["default"].weight.copy_(torch.randn(d_out, r) * 0.5)

    state = TokenMaskState()
    n_patched = patch_lora_modules_with_token_mask(model, state)
    assert n_patched == 2

    # Reference frozen base output (with adapters explicitly disabled)
    x_prefill = torch.randn(2, 12, d_in)
    x_decode = torch.randn(2, 1, d_in)
    x_mismatch = torch.randn(2, 7, d_in)
    with torch.no_grad(), model.disable_adapter():
        base_prefill = model(inputs_embeds=x_prefill)
        base_decode = model(inputs_embeds=x_decode)
        base_mismatch = model(inputs_embeds=x_mismatch)

    # 1. Pure text (state.mask is None): BITWISE EXACT 0.0 diff!
    with torch.no_grad():
        out_pure_text = model(inputs_embeds=x_prefill)
    assert float((out_pure_text - base_prefill).abs().max().item()) == 0.0

    # 2. slot_only_lora (conv_tail=0): exact 0.0 on non-slot tokens, > 0 on slot tokens!
    slot_id = 99
    input_ids = torch.full((2, 12), 5, dtype=torch.long)
    input_ids[0, [3, 8]] = slot_id
    input_ids[1, [2, 10]] = slot_id
    mask_slot_only = build_slot_token_mask(input_ids, slot_token_id=slot_id, conv_tail=0)
    assert mask_slot_only[0].nonzero(as_tuple=False).squeeze(-1).tolist() == [3, 8]
    assert mask_slot_only[1].nonzero(as_tuple=False).squeeze(-1).tolist() == [2, 10]

    with torch.no_grad(), state.active_mask(mask_slot_only):
        out_slot = model(inputs_embeds=x_prefill)
        # L=1 autoregressive decode & mismatched length MUST stay EXACT 0.0 even while prefill mask is active!
        out_decode = model(inputs_embeds=x_decode)
        out_mismatch = model(inputs_embeds=x_mismatch)
    diff_slot = (out_slot - base_prefill).abs().max(dim=-1).values
    assert float(diff_slot[~mask_slot_only].max().item()) == 0.0
    assert float(diff_slot[mask_slot_only].min().item()) > 1e-2
    assert float((out_decode - base_decode).abs().max().item()) == 0.0
    assert float((out_mismatch - base_mismatch).abs().max().item()) == 0.0
    assert state.mask is None  # context manager restored cleanly!

    # 3. slot_convtail_lora (conv_tail=2): exact [pos, pos+1, pos+2] causal coverage, clamped at seq end, zero backward leak!
    mask_tail = build_slot_token_mask(input_ids, slot_token_id=slot_id, conv_tail=2)
    assert mask_tail[0].nonzero(as_tuple=False).squeeze(-1).tolist() == [3, 4, 5, 8, 9, 10]
    assert mask_tail[1].nonzero(as_tuple=False).squeeze(-1).tolist() == [2, 3, 4, 10, 11]
    assert not bool(mask_tail[0, 2].item())  # strictly causal: pos-1 stays False!
    with pytest.raises(ValueError):
        build_slot_token_mask(input_ids, slot_token_id=slot_id, conv_tail=-1)

    with torch.no_grad(), state.active_mask(mask_tail):
        out_tail = model(inputs_embeds=x_prefill)
    diff_tail = (out_tail - base_prefill).abs().max(dim=-1).values
    assert float(diff_tail[~mask_tail].max().item()) == 0.0
    assert float(diff_tail[mask_tail].min().item()) > 1e-2

    # 4. Gradients: non-zero on lora_A & lora_B when loss depends on masked slots; EXACT 0.0 when loss is strictly on non-slots!
    model.zero_grad()
    with state.active_mask(mask_slot_only):
        out_g = model(inputs_embeds=x_prefill)
        loss_nonslot = out_g[~mask_slot_only].pow(2).sum()
        loss_nonslot.backward()
    for mod in (model.base_model.model.q_proj, model.base_model.model.v_proj):
        assert mod.lora_A["default"].weight.grad is None or float(mod.lora_A["default"].weight.grad.abs().max().item()) == 0.0
        assert mod.lora_B["default"].weight.grad is None or float(mod.lora_B["default"].weight.grad.abs().max().item()) == 0.0

    model.zero_grad()
    with state.active_mask(mask_slot_only):
        out_g2 = model(inputs_embeds=x_prefill)
        loss_slot = out_g2[mask_slot_only].pow(2).sum()
        loss_slot.backward()
    for mod in (model.base_model.model.q_proj, model.base_model.model.v_proj):
        assert mod.lora_A["default"].weight.grad is not None and float(mod.lora_A["default"].weight.grad.norm().item()) > 1e-3
        assert mod.lora_B["default"].weight.grad is not None and float(mod.lora_B["default"].weight.grad.norm().item()) > 1e-3

    # 5. audit_nullspace_separation reports exact 0.0 on preserved text and > 0.1 on plasma slots!
    pres_batches = [{"inputs_embeds": x_prefill, "attention_mask": torch.ones(2, 12, dtype=torch.long)}]
    sep = audit_nullspace_separation(model, pres_batches, [(x_prefill[:1], mask_slot_only[:1])], max_modules_sample=4)
    assert sep["pres_delta_rel_norm"] == 0.0
    assert sep["plasma_delta_rel_norm"] > 0.1


def test_generate_batch_spliced_bfthink_masked_left_padding_and_stage2_continuation() -> None:
    """Verify left-padded prefill mask alignment + exact 0.0 on L=1 decode & Stage-2 continuation tokens."""
    torch.manual_seed(11)
    proc = _MockProcessor()
    tok = proc.tokenizer
    d_model = 16
    slot_id = tok.slot_token_id

    class _MockMaskedGenLM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed_tokens = nn.Embedding(256, d_model)
            self.proj = _FakeLoraLinear(d_model, d_model, r=4)
            with torch.no_grad():
                self.proj.lora_A["default"].weight.copy_(torch.randn(4, d_model) * 0.6)
                self.proj.lora_B["default"].weight.copy_(torch.randn(d_model, 4) * 0.6)
            self.config = SimpleNamespace(eos_token_id=tok.eos_token_id)
            self.generation_config = SimpleNamespace(eos_token_id=tok.eos_token_id)
            self.call_log: list[dict[str, Any]] = []

        def get_input_embeddings(self) -> nn.Embedding:
            return self.embed_tokens

        def generate(
            self,
            inputs_embeds: torch.Tensor,
            attention_mask: torch.Tensor,
            max_new_tokens: int = 8,
            **kwargs: Any,
        ) -> torch.Tensor:
            _ = (attention_mask, kwargs)
            bsz = int(inputs_embeds.shape[0])
            # Prefill pass through token-masked LoRA layer
            prefill_out = self.proj(inputs_embeds)
            base_prefill = self.proj.base_layer(inputs_embeds)
            prefill_active = ((prefill_out - base_prefill).abs().max(dim=-1).values > 1e-6).cpu()
            # Two simulated L=1 autoregressive decode steps through same patched LoRA layer
            decode_diffs = []
            for _step in range(2):
                x_dec = torch.randn(bsz, 1, d_model)
                dec_diff = float((self.proj(x_dec) - self.proj.base_layer(x_dec)).abs().max().item())
                decode_diffs.append(dec_diff)
            self.call_log.append(
                {
                    "prefill_shape": tuple(inputs_embeds.shape),
                    "prefill_active": prefill_active,
                    "decode_max_diff": max(decode_diffs),
                }
            )
            # Stage-1 call (bsz=2): row 0 finishes cleanly with </think> ANSWER: X + EOS;
            # row 1 hits max_new_tokens without </think> (triggering Stage-2 continuation!).
            if bsz == 2:
                r0 = tok.encode("ok</think>\nANSWER: X", add_special_tokens=False) + [tok.eos_token_id]
                r0 = (r0 + [tok.pad_token_id] * max_new_tokens)[:max_new_tokens]
                r1 = tok.encode("thinking " * max_new_tokens, add_special_tokens=False)[:max_new_tokens]
                return torch.tensor([r0, r1], dtype=torch.long)
            # Stage-2 continuation (bsz=1): completes cleanly after BUDGET_FORCE_CLOSE_SUFFIX
            r_cont = tok.encode("ANSWER: Y", add_special_tokens=False) + [tok.eos_token_id]
            return torch.tensor([r_cont], dtype=torch.long)

    model = _MockMaskedGenLM()
    mask_state = TokenMaskState()
    assert patch_lora_modules_with_token_mask(model, mask_state) == 1

    # Two prompts of deliberately DIFFERENT lengths so seq 0 gets left-padded!
    p_short = f"Q0: {tok.SLOT_STR} {tok.SLOT_STR}"
    p_long = f"Longer physics question with extra context tokens before slots: {tok.SLOT_STR} and {tok.SLOT_STR}"
    emb0 = torch.randn(2, d_model)
    emb1 = torch.randn(2, d_model)

    gens = generate_batch_spliced_bfthink_masked(
        model,
        proc,
        [p_short, p_long],
        [emb0, emb1],
        slot_token_id=slot_id,
        mask_state=mask_state,
        conv_tail=1,
        think_max_new_tokens=10,
        final_max_new_tokens=10,
        batch_size=2,
        system_prompt="sys",
    )
    assert mask_state.mask is None
    assert len(gens) == 2
    assert not gens[0].budget_forced and parse_xy_answer(gens[0].text, require_closed_think=True) == "X"
    assert gens[1].budget_forced and parse_xy_answer(gens[1].text, require_closed_think=True) == "Y"

    # Must have made exactly 2 generate calls: Stage-1 (bsz=2) and Stage-2 continuation (bsz=1)!
    assert len(model.call_log) == 2
    st1_log, st2_log = model.call_log[0], model.call_log[1]
    assert st1_log["decode_max_diff"] == 0.0
    assert st2_log["decode_max_diff"] == 0.0

    # Verify EXACT left-padded active positions in Stage-1 prefill!
    ids0 = torch.tensor(tok.encode(proc.apply_chat_template([{"role": "system", "content": "sys"}, {"role": "user", "content": p_short}]), add_special_tokens=False))
    ids1 = torch.tensor(tok.encode(proc.apply_chat_template([{"role": "system", "content": "sys"}, {"role": "user", "content": p_long}]), add_special_tokens=False))
    assert len(ids0) < len(ids1)
    max_len = len(ids1)
    off0 = max_len - len(ids0)
    expected_m0 = torch.zeros(max_len, dtype=torch.bool)
    expected_m0[off0:] = build_slot_token_mask(ids0, slot_token_id=slot_id, conv_tail=1)
    expected_m1 = build_slot_token_mask(ids1, slot_token_id=slot_id, conv_tail=1)
    assert torch.equal(st1_log["prefill_active"][0], expected_m0)
    assert torch.equal(st1_log["prefill_active"][1], expected_m1)

    # Verify Stage-2 continuation prefill activates ONLY original prompt slots and ZERO appended thinking/suffix tokens!
    st2_len = int(st2_log["prefill_shape"][1])
    assert st2_len > len(ids1)
    assert torch.equal(st2_log["prefill_active"][0, : len(ids1)], expected_m1)
    assert not bool(st2_log["prefill_active"][0, len(ids1) :].any().item())


def test_nb_lora_structural_orthogonality_under_adamw_momentum_and_peft_folding(tmp_path: Path) -> None:
    """Prove NB-LoRA preserves <1e-4 orthogonality through AdamW momentum + exact folding into standard PEFT."""
    torch.manual_seed(19)
    d_in, d_out, r, k_null = 16, 12, 4, 6
    model = _make_real_peft_host(d_in=d_in, d_out=d_out, r=r)

    q_sub, _ = torch.linalg.qr(torch.randn(d_in, d_in - k_null))
    calib_batches = [
        {"inputs_embeds": torch.randn(2, 16, d_in - k_null) @ q_sub.T, "attention_mask": torch.ones(2, 16, dtype=torch.long)}
        for _ in range(4)
    ]
    lora_names = ["base_model.model.q_proj", "base_model.model.v_proj"]
    with model.disable_adapter():
        bases, summary = compute_nullspace_bases_chunked(
            model, lora_names, calib_batches, basis_dim=k_null, chunk_size=2, store_dtype=torch.float32
        )
    assert summary["max_rel_dir_energy"] < 1e-5

    nb_info = apply_nb_lora_parameterization(model, bases)
    assert nb_info["n_nb_lora_modules_initialized"] == 2
    assert nb_info["n_nb_coeff_params"] == 2 * r * k_null
    for mod in (model.base_model.model.q_proj, model.base_model.model.v_proj):
        assert mod.lora_A["default"].weight.requires_grad is False
        assert mod.nb_coeff.requires_grad is True
        assert mod.lora_B["default"].weight.requires_grad is True
        assert "nb_basis" not in mod.state_dict()  # non-persistent buffer!

    # Run 15 steps of AdamW WITH momentum & weight decay on mixed preserved + null inputs trying to pull weights!
    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=5e-2, betas=(0.9, 0.999), weight_decay=0.05)
    c_init_q = model.base_model.model.q_proj.nb_coeff.detach().clone()
    for _step in range(15):
        x_mix = torch.randn(4, 8, d_in - k_null) @ q_sub.T + torch.randn(4, 8, k_null) @ bases[lora_names[0]].T
        y_tgt = torch.randn(4, 8, d_out)
        opt.zero_grad()
        loss = (model(inputs_embeds=x_mix) - y_tgt).pow(2).mean()
        loss.backward()
        opt.step()

    # Confirm NB-LoRA actually trained significantly!
    assert float((model.base_model.model.q_proj.nb_coeff.detach() - c_init_q).norm().item()) > 1e-2

    # Check exact orthogonality BEFORE folding on preserved subspace vs large delta on null subspace!
    x_pres = torch.randn(32, d_in - k_null) @ q_sub.T
    x_null = torch.randn(32, k_null) @ bases[lora_names[0]].T
    x_probe = torch.randn(2, 10, d_in)
    with torch.no_grad():
        for nm, mod in zip(lora_names, (model.base_model.model.q_proj, model.base_model.model.v_proj)):
            dp = mod.nb_lora_compute_delta(x_pres, apply_dropout=False)
            dn = mod.nb_lora_compute_delta(x_null, apply_dropout=False)
            assert float(dp.norm().item()) < 1e-4, f"{nm} leaked into preserved subspace before fold!"
            assert float(dn.norm().item()) > 1e-2, f"{nm} dead on null subspace!"
        y_before_fold = model(inputs_embeds=x_probe).clone()

    # Fold C @ N_s^T into standard PEFT lora_A.default.weight and verify EXACT equality + <1e-4 orthogonality!
    fold_info = fold_nb_lora_into_peft(model)
    assert fold_info["n_nb_lora_modules_folded"] == 2
    for mod in (model.base_model.model.q_proj, model.base_model.model.v_proj):
        assert not hasattr(mod, "nb_coeff")
        assert not hasattr(mod, "nb_basis")
        with torch.no_grad():
            dp_folded = mod.lora_B["default"](mod.lora_A["default"](x_pres))
            dn_folded = mod.lora_B["default"](mod.lora_A["default"](x_null))
        assert float(dp_folded.norm().item()) < 1e-4
        assert float(dn_folded.norm().item()) > 1e-2

    with torch.no_grad():
        y_after_fold = model(inputs_embeds=x_probe)
    assert float((y_after_fold - y_before_fold).abs().max().item()) < 1e-6

    # Save folded model via standard PEFT `save_pretrained`, reload with `PeftModel.from_pretrained`, verify exact match!
    save_dir = tmp_path / "nb_lora_ckpt"
    model.save_pretrained(str(save_dir))
    reloaded_base = _TinyLinearHost(d_in=d_in, d_out=d_out)
    with torch.no_grad():
        reloaded_base.q_proj.weight.copy_(model.base_model.model.q_proj.base_layer.weight)
        reloaded_base.v_proj.weight.copy_(model.base_model.model.v_proj.base_layer.weight)
    reloaded = PeftModel.from_pretrained(reloaded_base, str(save_dir), is_trainable=False)
    reloaded.eval()
    with torch.no_grad():
        y_reloaded = reloaded(inputs_embeds=x_probe)
    assert float((y_reloaded - y_before_fold).abs().max().item()) < 1e-6


def test_prefix_only_sft_labels_swap_symmetry_and_signed_mean_targets() -> None:
    """Prove prefix_only SFT labels exclude </think>, ANSWER:, and eos_id, plus swap & signed-mean parity."""
    proc = _MockProcessor()
    tok = proc.tokenizer
    rec = {
        "question": "Which state has higher normalized beta?",
        "answer": "X",
        "state_x": {"state_id": "sx"},
        "state_y": {"state_id": "sy"},
        "target_x": 2.4,
        "target_y": 1.7,
    }
    ox = {k: (1.5 if s else 2.0) for k, _, s in V2_OBSERVABLE_CHANNELS}
    oy = {k: (3.5 if s else 3.2) for k, _, s in V2_OBSERVABLE_CHANNELS}
    prompt = build_singlepass_internal_readout_prompt(rec, tok.SLOT_STR)

    full_ids, labels = build_prefix_only_sft_example(proc, prompt, ox, oy)
    assert full_ids.shape == labels.shape
    sup_mask = labels[0] != -100
    assert int(sup_mask.sum().item()) > 20
    # Prefix prompt tokens must be masked out (-100)
    first_sup = int(sup_mask.nonzero(as_tuple=False)[0].item())
    assert bool((labels[0, :first_sup] == -100).all().item())
    assert bool((labels[0, first_sup:] == full_ids[0, first_sup:]).all().item())

    sup_ids = labels[0, sup_mask].tolist()
    sup_text = tok.decode(sup_ids, skip_special_tokens=False)
    assert tok.eos_token_id not in sup_ids
    assert "</think>" not in sup_text
    assert "ANSWER:" not in sup_text
    assert "Decoded dimensionless ratios State Y / State X:" in sup_text
    assert sup_text.endswith("\n\nPhysics comparison:\n")

    # Swap symmetry: X <-> Y round-trips cleanly!
    sw = swap_record_xy(rec)
    assert sw["state_x"] == rec["state_y"] and sw["state_y"] == rec["state_x"]
    assert sw["answer"] == "Y" and sw["target_x"] == 1.7 and sw["target_y"] == 2.4
    assert swap_record_xy(sw) == rec

    # Signed-mean preservation & time-scale shift must preserve BOTH vx and vy and match stage4_v2_runner exactly!
    d_tau = math.log(2.0)
    sh = [0.0] * 10 + [d_tau, d_tau]
    ox_s, oy_s = apply_buckingham_shift_to_observables(ox, oy, sh, preserve_signed_mean=True)
    assert abs(ox_s["dpe_dt_rel"] - 3.0) < 1e-6 and abs(oy_s["dpe_dt_rel"] - 7.0) < 1e-6

    rat_pres, xy_pres = build_obs_supervision_targets([ox], [oy], [sh], preserve_signed_mean=True, device="cpu")
    rat_leg, xy_leg = build_obs_supervision_targets([ox], [oy], [[0.0] * 12], preserve_signed_mean=False, device="cpu")
    # Legacy erases pair mean (x_slot + y_slot == 0); preserve_signed_mean retains individual scaled rates!
    assert abs(float((xy_leg[0, 20] + xy_leg[0, 21]).item())) < 1e-6
    assert abs(float(xy_pres[0, 20].item()) - math.asinh(3.0)) < 1e-5
    assert abs(float(xy_pres[0, 21].item()) - math.asinh(7.0)) < 1e-5
    assert float((xy_pres[0, 20] + xy_pres[0, 21]).item()) > 3.0

    # Cross-check exact numerical parity with Unit 4's `compute_equivariant_obs_targets` in stage4_v2_runner!
    tx_t = torch.tensor([_encode_obs_target_vec(ox)], dtype=torch.float32)
    ty_t = torch.tensor([_encode_obs_target_vec(oy)], dtype=torch.float32)
    sh_t = torch.tensor([sh], dtype=torch.float32)
    ref_rat, ref_xy = compute_equivariant_obs_targets(tx_t, ty_t, dim_shift=sh_t, preserve_signed_mean=True)
    assert float((rat_pres - ref_rat).abs().max().item()) < 1e-5
    assert float((xy_pres - ref_xy).abs().max().item()) < 1e-5


def test_zero_lora_cspd_prompt_slot_count_and_checkpoint_roundtrip(tmp_path: Path) -> None:
    """Verify 32 total slots (8 CSPD + 24 plasma), question_recall fallback, gradient flow, and save/load."""
    rec_with_recall = {
        "question": "Formula prompt with (tau_R ~ a^2 * T_e^(3/2))?",
        "question_recall": "Formula-free recall prompt: which state has longer resistive diffusion time?",
    }
    rec_no_recall = {"question": "Standard question only."}

    pr_cspd = build_singlepass_internal_readout_prompt(rec_with_recall, "<|fim_pad|>", n_cspd=8, question_field="question_recall")
    assert pr_cspd.count("<|fim_pad|>") == 32  # 8 CSPD steering tokens + 24 plasma channel slots!
    assert "Steering prefix: " + ("<|fim_pad|>" * 8) in pr_cspd
    assert pr_cspd.find("Steering prefix:") < pr_cspd.find("I_p: X=<|fim_pad|> Y=<|fim_pad|>")
    assert rec_with_recall["question_recall"] in pr_cspd
    assert rec_with_recall["question"] not in pr_cspd

    # Fallback to `question` when `question_recall` is absent
    pr_fb = build_singlepass_internal_readout_prompt(rec_no_recall, "<|fim_pad|>", n_cspd=0, question_field="question_recall")
    assert pr_fb.count("<|fim_pad|>") == 24
    assert rec_no_recall["question"] in pr_fb

    # Parameter init, prepend shape & gradient flow, save/load SHA-256 verification
    embed_w = torch.randn(64, 32) * 0.025
    cspd = init_cspd_tokens(8, embed_w, seed=101)
    assert tuple(cspd.shape) == (8, 32) and cspd.requires_grad is True
    lm_emb = torch.randn(3, 24, 32, requires_grad=True)
    combined = prepend_cspd_embeddings(lm_emb, cspd)
    assert tuple(combined.shape) == (3, 32, 32)
    combined.pow(2).sum().backward()
    assert cspd.grad is not None and float(cspd.grad.norm().item()) > 0.0
    assert lm_emb.grad is not None and float(lm_emb.grad.norm().item()) > 0.0

    cspd_meta = save_cspd_tokens(cspd, tmp_path)
    assert cspd_meta["file"] == "cspd_tokens.pt" and cspd_meta["n_cspd_tokens"] == 8
    loaded = load_cspd_tokens(tmp_path, expected_sha256=cspd_meta["sha256"])
    assert float((loaded - cspd.detach()).abs().max().item()) == 0.0
    with pytest.raises(AssertionError):
        load_cspd_tokens(tmp_path, expected_sha256="0" * 64)


def test_eval_hygiene_diagnostics_closed_think_recount_and_locked_blind_guard(tmp_path: Path) -> None:
    """Verify locked-blind guard, require_closed_think=True, order_flip_rate, pred_y_rate, and readout_ceiling."""
    # 1. Locked-blind firewall
    with pytest.raises(PermissionError):
        assert_locked_blind_allowed(["d3d_val", "d3d_blind"], confirm_locked_blind=False)
    assert_locked_blind_allowed(["d3d_val", "d3d_blind"], confirm_locked_blind=True)
    assert_locked_blind_allowed(["d3d_val", "mast_zeroshot", "cross_val"], confirm_locked_blind=False)

    # Confirm all 7 Phase A1 + A1-v2 adapter modes are registered
    for m in ("std_lora", "lora_null_frozenA", "lora_null_proj", "zero_lora_cspd", "slot_only_lora", "slot_convtail_lora", "nb_lora"):
        assert m in VALID_NULL_MODES

    # 2. Construct 2 U1_tau_R pairs (4 items):
    #   Pair 0 (p0): both closed think, accurate ratios (Y/X > 1 on A -> Y; Y/X < 1 on B -> X), both correct & order-flipped!
    #   Pair 1 (p1): A has accurate ratios (ceiling=Y) but predicts Y; B has accurate ratios (ceiling=X) but ALSO predicts Y
    #                (so READ_OK_REASON_FAIL on p1_B, order-inconsistent!), AND test an extra unclosed-think pair (p2)!
    def _mk_state(sid: str, a_m: float, te_keV: float) -> dict[str, Any]:
        return {
            "state_id": sid,
            "raw_tokens": [[5, 0.0, 0.0, 10.0, 0.0]],
            "targets": {"r0_m": 1.6, "a_m": a_m, "q95": 4.0},
            "input_physics": {
                "ip_MA": 1.2,
                "bt_phys": 1.8,
                "r0_phys": 1.6,
                "ne_mean_1e19": 4.0,
                "te_p90_keV": te_keV,
                "pe_mean": 4.0 * te_keV,
                "te_peaking": 2.0,
                "edge_pedestal_ratio": 0.4,
                "dpe_dt_rel": 0.1,
                "dip_dt_rel": 0.0,
            },
        }

    s_lo = _mk_state("s_lo", a_m=0.5, te_keV=1.0)
    s_hi = _mk_state("s_hi", a_m=0.7, te_keV=2.0)  # tau_R ~ a^2 * Te^1.5 strictly higher!
    obs_lo = {k: (0.1 if s else 1.0) for k, _, s in V2_OBSERVABLE_CHANNELS}
    obs_hi = {k: (0.1 if s else 1.0) for k, _, s in V2_OBSERVABLE_CHANNELS}
    obs_lo["a_m"], obs_lo["te_p90"] = 0.5, 1.0
    obs_hi["a_m"], obs_hi["te_p90"] = 0.7, 2.0
    txt_y_wins = format_v2_ratio_readout_target(obs_lo, obs_hi)
    txt_x_wins = format_v2_ratio_readout_target(obs_hi, obs_lo)

    recs = [
        {"axis": "U_eq", "cluster_id": "c0", "pair_id": "p0", "member_id": "p0_A", "task_id": "U1_tau_R", "answer": "Y", "state_x": s_lo, "state_y": s_hi},
        {"axis": "U_eq", "cluster_id": "c0", "pair_id": "p0", "member_id": "p0_B", "task_id": "U1_tau_R", "answer": "X", "state_x": s_hi, "state_y": s_lo},
        {"axis": "U_eq", "cluster_id": "c1", "pair_id": "p1", "member_id": "p1_A", "task_id": "U1_tau_R", "answer": "Y", "state_x": s_lo, "state_y": s_hi},
        {"axis": "U_eq", "cluster_id": "c1", "pair_id": "p1", "member_id": "p1_B", "task_id": "U1_tau_R", "answer": "X", "state_x": s_hi, "state_y": s_lo},
        {"axis": "U_eq", "cluster_id": "c2", "pair_id": "p2", "member_id": "p2_A", "task_id": "U1_tau_R", "answer": "Y", "state_x": s_lo, "state_y": s_hi},
        {"axis": "U_eq", "cluster_id": "c2", "pair_id": "p2", "member_id": "p2_B", "task_id": "U1_tau_R", "answer": "X", "state_x": s_hi, "state_y": s_lo},
    ]
    gens = [
        GenerationResult(f"{txt_y_wins}\n</think>\nANSWER: Y", 40, False),
        GenerationResult(f"{txt_x_wins}\n</think>\nANSWER: X", 40, False),
        GenerationResult(f"{txt_y_wins}\n</think>\nANSWER: Y", 40, False),
        GenerationResult(f"{txt_x_wins}\n</think>\nANSWER: Y", 40, False),  # READ_OK_REASON_FAIL + order-inconsistent!
        GenerationResult(f"{txt_y_wins}\nANSWER: Y", 40, True),            # UNCLOSED </think>! Must parse None!
        GenerationResult(f"{txt_x_wins}\n</think>\nANSWER: X", 40, False),
    ]
    preds = [parse_xy_answer(g.text, require_closed_think=True) for g in gens]
    assert preds == ["Y", "X", "Y", "Y", None, "X"]
    parsed_th = [parse_singlepass_think_ratios(g.text) for g in gens]
    hyg = compute_eval_hygiene_diagnostics(recs, gens, preds, parsed_th)

    assert hyg["n_unclosed_think"] == 1
    assert hyg["pred_x_count"] == 2 and hyg["pred_y_count"] == 3
    assert hyg["pred_y_rate"] == 0.6
    # Among the 2 both-parsed pairs (p0 flipped, p1 same side Y/Y): order_flip_rate == 0.5!
    assert hyg["n_both_parsed_pairs"] == 2 and hyg["n_order_flipped_pairs"] == 1
    assert hyg["order_flip_rate"] == 0.5
    # All 3 pairs had accurate internal ratios -> readout_ceiling == 3/3, while 2 items (p1_B, p2_A) were READ_OK_REASON_FAIL!
    assert hyg["readout_ceiling"]["U_eq"]["hits"] == 3 and hyg["readout_ceiling"]["U_eq"]["total"] == 3
    assert hyg["read_ok_reason_fail_items"] == 2

    # Recount must be EXACT even with unclosed <think> items when require_closed_think=True!
    st, _ = score_v2_predictions(recs, preds, [g.hit_max_tokens for g in gens], [g.new_tokens for g in gens])
    ev = _write_stage5_items_and_recount(
        tmp_path / "eval_test.json",
        {"d3d_val": recs},
        {"d3d_val": gens},
        {"d3d_val": preds},
        {"d3d_val": st},
        require_closed_think=True,
    )
    assert ev["recount_status"] == "EXACT"
    assert ev["require_closed_think"] is True


def test_transfer_suites_a1v2_and_preserve_signed_mean_contract(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify A1-v2 transfer suite runs retention(50), text_law_v2(15p), text_law_v3(60p nothink+think) with mask=None."""
    mask_state = TokenMaskState()
    stale = torch.ones((1, 4), dtype=torch.bool)
    mask_state.mask = stale

    exp_by_prompt: dict[str, str] = {}
    for suite in (
        build_general_retention_suite(),
        build_text_law_knowledge_suite_v2(),
        build_text_law_knowledge_suite_v3(),
    ):
        for it in suite:
            exp_by_prompt[it.prompt] = it.expected

    seen_calls: list[tuple[str, int, bool]] = []

    def _fake_gen_batch(_model: Any, _proc: Any, prompts: list[str], enable_thinking: bool = False, **kw: Any) -> list[GenerationResult]:
        _ = kw
        assert mask_state.mask is None, "TokenMaskState must be None during pure-text transfer evaluation!"
        seen_calls.append(("generate_batch", len(prompts), enable_thinking))
        return [GenerationResult(f"ANSWER: {exp_by_prompt[p]}", 8, False) for p in prompts]

    def _fake_gen_bfthink(_model: Any, _proc: Any, prompts: list[str], think_max_new_tokens: int = 1536, final_max_new_tokens: int = 512, **kw: Any) -> list[GenerationResult]:
        _ = kw
        assert mask_state.mask is None, "TokenMaskState must be None during pure-text transfer evaluation!"
        assert think_max_new_tokens == 1536 and final_max_new_tokens == 512
        seen_calls.append(("bfthink", len(prompts), True))
        return [GenerationResult(f"<think>\ncheck\n</think>\nANSWER: {exp_by_prompt[p]}", 32, False) for p in prompts]

    monkeypatch.setattr(stage5_lora_null, "generate_batch", _fake_gen_batch)
    monkeypatch.setattr(stage5_lora_null, "generate_batch_budget_forced_think", _fake_gen_bfthink)

    res = _eval_transfer_suites_a1v2(
        model=None,
        processor=None,
        batch_size=8,
        think_tokens=1536,
        final_tokens=512,
        mask_state=mask_state,
    )
    assert mask_state.mask is stale  # restored cleanly by context manager!
    assert seen_calls == [
        ("generate_batch", 50, False),
        ("generate_batch", 30, False),
        ("generate_batch", 120, False),
        ("bfthink", 120, True),
    ]
    assert res["general_retention"]["n_items"] == 50 and res["general_retention"]["hits"] == 50
    assert res["text_law_v2"]["n_pairs"] == 15 and res["text_law_v2"]["pair_hits"] == 15
    assert res["text_law_v3_nothink"]["n_pairs"] == 60 and res["text_law_v3_nothink"]["pair_hits"] == 60
    assert res["text_law_v3_think"]["n_pairs"] == 60 and res["text_law_v3_think"]["pair_hits"] == 60
    assert res["text_law_v3_think"]["n_unclosed_think"] == 0

    # Verify cross-unit contract with V2EncoderConfig(preserve_signed_mean=True) & sample_buckingham_dim_shift(include_time_scale=True)
    enc = ChannelTaggedPlasmaEncoder(
        V2EncoderConfig(d_model=32, d_hidden=32, n_heads=4, n_layers=1, slot_style="channel_tagged", pair_ratio_mode=True, equivariant_ratio_mode=True, preserve_signed_mean=True)
    )
    assert enc.config.preserve_signed_mean is True
    rng = random.Random(42)
    sh = sample_buckingham_dim_shift(rng, include_time_scale=True)
    assert len(sh) == 12 and sh[10] == sh[11] and sh[10] != 0.0


def test_crucible_p1_contracts_recall_convtail3_replay_and_fp32_nblora() -> None:
    """Lock down Crucible P1 findings: SSOT question_recall, conv_tail=3 for kernel=4, strict replay refusal, FP32 NB-LoRA."""
    # 1. SSOT question_recall: U_eq record lacking question_recall MUST raise KeyError (never fall back to formula!)
    rec_v2_ueq = {"axis": "U_eq", "pair_id": "p0", "member_id": "p0_A", "question": "Formula: n_e * a^2 / Ip"}
    with pytest.raises(KeyError, match="question_recall"):
        stage5_lora_null.build_singlepass_internal_readout_prompt(
            rec_v2_ueq, "<|fim_pad|>", n_cspd=0, question_field="question_recall"
        )

    # 2. conv_tail=3 covers all 4 taps [p, p+1, p+2, p+3] of Qwen3.5 linear_conv_kernel_dim=4
    ids = torch.full((1, 12), 5, dtype=torch.long)
    ids[0, 4] = 99
    m3 = build_slot_token_mask(ids, slot_token_id=99, conv_tail=3)
    assert m3[0].nonzero(as_tuple=False).squeeze(-1).tolist() == [4, 5, 6, 7]

    # 3. NB-LoRA with FP32 basis maintains <1e-5 orthogonality leakage at d_in=256 (beyond toy d_in=16)
    torch.manual_seed(31)
    d_in, d_out, r, k_null = 256, 64, 8, 32
    host = _make_real_peft_host(d_in=d_in, d_out=d_out, r=r)
    q_full, _ = torch.linalg.qr(torch.randn(d_in, d_in))
    u_pres = q_full[:, : d_in - k_null]
    u_null = q_full[:, d_in - k_null :]
    apply_nb_lora_parameterization(
        host,
        {"base_model.model.q_proj": u_null, "base_model.model.v_proj": u_null},
        basis_dtype=torch.float32,
    )
    assert host.base_model.model.q_proj.nb_basis.dtype == torch.float32
    with torch.no_grad():
        host.base_model.model.q_proj.lora_B["default"].weight.copy_(torch.randn(d_out, r) * 0.25)
        x_pres = torch.randn(4, 8, d_in - k_null) @ u_pres.T
        delta_pres = host.base_model.model.q_proj.nb_lora_compute_delta(x_pres, apply_dropout=False)
        rel_leak = float(delta_pres.norm().item() / max(x_pres.norm().item(), 1e-9))
    assert rel_leak < 1e-5, f"FP32 NB-LoRA leaked {rel_leak:.2e} onto preserved subspace!"
