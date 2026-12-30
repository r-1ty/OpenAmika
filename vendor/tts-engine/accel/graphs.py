"""Generic CUDA-graph extensions for the upstream GPT-SoVITS AR decoder."""
from __future__ import annotations

import __future__

import inspect
import logging
import textwrap
from typing import Any

LOG = logging.getLogger("voice")


def install_eos_floor(min_tokens: int) -> str:
    """Give upstream's CUDA-graph GPT loop the EOS floor of its plain loop (see MIN_GPT_TOKENS). Its
    ModelRunner.decode_step forbids EOS while a sequence has 0 tokens; the same method, compiled from its own source
    with "< min_tokens" in that one comparison, replaces it (the files on disk are not changed, and tracebacks keep
    upstream's line numbers). Upstream is left as it is when that line is not found (another upstream version).
    Returns a note for /api/health."""
    min_tokens = int(min_tokens)
    try:
        from GPT_SoVITS.Accel.PyTorch.AR import runner
        current = runner.ModelRunner.decode_step
        if getattr(current, "_eos_floor", None) is not None:
            return f"{current._eos_floor} tokens"
        lines, first = inspect.getsourcelines(current)
    except Exception as e:  # noqa: BLE001  (no CUDA-graph loop in this upstream, or no source)
        return f"not installed ({type(e).__name__})"
    src = textwrap.dedent("".join(lines))
    old = "first_step_mask = (self.step_buf[idx_tensor] == 0).bool()"
    if src.count(old) != 1:
        LOG.warning("upstream's CUDA-graph GPT loop is not the expected one; a short sentence may end after 1-2 tokens")
        return "not installed (decode_step changed)"
    src = "\n" * (first - 1) + src.replace(old, f"first_step_mask = (self.step_buf[idx_tensor] < {min_tokens}).bool()")
    ns = dict(vars(runner))
    exec(compile(src, runner.__file__, "exec", flags=__future__.annotations.compiler_flag, dont_inherit=True), ns)
    patched = ns["decode_step"]
    patched.__qualname__, patched._eos_floor = current.__qualname__, min_tokens
    runner.ModelRunner.decode_step = patched
    return f"{min_tokens} tokens"


def install_full_step_graph(min_tokens: int) -> str:
    """Capture the GPT token step (predict, sample, embed, state update) in CUDA graphs by batch size.

    Upstream's CUDA graph covers only the transformer forward. Prediction, sampling, the audio embedding and all
    bookkeeping stay in Python and launch ~140 kernels per token with several host synchronizations, which is a
    large part of the remaining GPT time on Pascal after the attention fix. For steady-state single-sentence and
    multi-sentence batches this replaces that work with one combined graph replay per token, one graph for each
    runner batch bucket (1, 2, 4, ...). The sampler inside the graph is the same GPU-only equivalent of upstream's
    sample_naive (no host-side torch.any branches, one fused top-k/top-p sort over the server's top-100 shortlist).
    The first bound token and unbound/prefill slots keep upstream's path. Returns a note for /api/health; failure
    leaves upstream's loop for that batch size untouched.
    """
    try:
        import torch
        from GPT_SoVITS.Accel.PyTorch.AR import runner as ar_runner
        if getattr(ar_runner.ModelRunner, "_openamika_full_step", False):
            return "installed"
    except Exception as e:  # noqa: BLE001
        return f"not installed ({type(e).__name__})"
    min_tokens = int(min_tokens)

    def step_body(self: Any, bsz: int, hidden: Any = None, noise: Any = None) -> None:
        # All eager PyTorch ops here are recorded only during capture; replay runs the captured kernels. Eager ops
        # are used rather than upstream's TorchScript sampler helpers because scripted calls are not capturable.
        decoder = self.decoder
        b = int(bsz)
        if hidden is None:
            hidden = self.xy_dec_buf[:b]
        logits = decoder.ar_predict_layer(hidden.squeeze(1))
        floor = torch.zeros_like(logits, dtype=torch.bool)
        floor[:, -1] = self.step_buf[:b] < min_tokens
        logits = logits.masked_fill(floor, float("-inf"))
        # Upstream sample_naive's repetition penalty, temperature, top-k and top-p, one row per active batch slot,
        # in one GPU-only sequence.
        valid_lens = (self.prompt_len_buf[:b] + self.step_buf[:b]).long()
        previous = self.y_buf[:b].long()
        valid_mask = torch.arange(previous.shape[1], device=previous.device).unsqueeze(0) < valid_lens.unsqueeze(1)
        safe_tokens = torch.where(valid_mask, previous, torch.zeros_like(previous))
        score = torch.gather(logits, dim=1, index=safe_tokens)
        rp = self.repetition_penalty_buf[:b].to(logits.dtype).unsqueeze(1)
        adjusted = torch.where(score < 0, score * rp, score / rp)
        score = torch.where(valid_mask, adjusted, score)
        logits = logits.scatter(1, safe_tokens, score)
        greedy = self.temperature_buf[:b] <= 1e-5
        safe_temperature = torch.where(greedy, torch.ones_like(self.temperature_buf[:b]),
                                       self.temperature_buf[:b])
        logits = logits / safe_temperature.to(logits.dtype).unsqueeze(1).clamp_min(1e-5)
        # top_k is capped at 100 by the server, so only the best 100 candidates can ever be kept. Sorting that
        # shortlist (and gathering sampler noise at those indices) is equivalent to sorting all 1025 vocabulary
        # entries for any top_k/top_p, without the full-vocabulary sort/softmax/scatter kernels.
        shortlist = 100
        sorted_logits, sorted_indices = torch.topk(logits, shortlist, dim=1)
        positions = torch.arange(shortlist, device=logits.device).unsqueeze(0)
        keep = positions < self.top_k_buf[:b].long().unsqueeze(1)
        masked = torch.where(keep, sorted_logits, torch.full_like(sorted_logits, -float("Inf")))
        cum_probs = torch.cumsum(torch.softmax(masked, dim=-1), dim=-1)
        sorted_remove = cum_probs > self.top_p_buf[:b].unsqueeze(1)
        sorted_remove[:, 0] = False
        sorted_remove = sorted_remove | (~keep)
        masked = masked.masked_fill(sorted_remove, -float("Inf"))
        # Same distribution as upstream's apply_sampling, with the uniform noise filled outside the graph.
        probs = torch.softmax(masked, dim=-1)
        if noise is None:
            noise = self._openamika_noise[b]
        noise = torch.gather(noise, 1, sorted_indices)
        q = -torch.log(noise)
        sample_index = torch.argmax(probs / q, dim=-1, keepdim=True)
        sampled = torch.gather(sorted_indices, 1, sample_index).to(torch.int32)
        greedy_samples = sorted_indices[:, :1].to(torch.int32)
        samples = torch.where(greedy.unsqueeze(1), greedy_samples, sampled)
        argmax_token = sorted_indices[:, 0]
        eos = (argmax_token == decoder.EOS) | (samples.squeeze(1) == decoder.EOS)
        y_emb = decoder.ar_audio_embedding(samples.clamp_max_(decoder.vocab_size - 2))
        pos_offset = self.step_buf[:b] + self.prompt_len_buf[:b] + 1
        # Inline SinePositionalEmbedding for all rows: its __call__ indexes with a CPU arange, not capturable.
        position = decoder.ar_audio_position
        pe_values = position.pe[0, (pos_offset - 1).long()].unsqueeze(1)
        next_xy = y_emb * position.x_scale + position.alpha * pe_values
        sample_vals = samples.squeeze(1)
        write_pos = (self.prompt_len_buf[:b] + self.step_buf[:b]).long()
        write_pos = write_pos.clamp(max=decoder.max_seq_length - 1).unsqueeze(1)
        self.y_buf[:b].scatter_(1, write_pos, sample_vals.unsqueeze(1))
        write_mask = (~self.completed_buf[:b]) & (~eos)
        new_step = self.step_buf[:b] + write_mask.to(torch.int32)
        self.step_buf[:b] = new_step
        completed = self.completed_buf[:b] | eos | (new_step >= self.max_step_buf[:b])
        self.completed_buf[:b] = completed
        self.input_pos_buf[:b] = torch.where(completed, torch.ones_like(self.input_pos_buf[:b]),
                                             self.input_pos_buf[:b] + 1)
        self.xy_pos_buf[:b] = torch.where((~completed).view(b, 1, 1), next_xy, self.xy_pos_buf[:b])
        controls = self._openamika_controls[b]
        controls[:, 0].copy_(new_step)
        controls[:, 1].copy_(completed.to(torch.int32))

    def capture_step_graph(runner: Any) -> None:
        if not runner.graph_applicable or not runner._should_use_graph():
            return
        device = runner.device
        runner._openamika_controls = {}
        runner._openamika_noise = {}
        runner._openamika_combined_graphs = {}
        names = ("xy_pos_buf", "xy_dec_buf", "input_pos_buf", "step_buf", "prompt_len_buf", "max_step_buf",
                 "completed_buf", "y_buf", "top_k_buf", "top_p_buf", "temperature_buf", "repetition_penalty_buf")
        snapshot = {name: getattr(runner, name).clone() for name in names}
        attention = runner.decoder.h.layers[0].attention
        attention_cls = type(attention)
        kv0 = runner.kv_cache_buf[0][0]
        fast_attention = (
            bool(getattr(attention_cls, "_openamika_fast_attention", False))
            and int(attention.head_dim) <= 128
            and int(attention.hidden_dim) == int(attention.n_head) * int(attention.head_dim)
            and kv0.dim() == 4 and int(kv0.shape[1]) == int(attention.n_head)
            and int(kv0.shape[3]) == int(attention.head_dim)
        )
        positions = torch.arange(runner.decoder.max_seq_length, device=device)
        for raw_bsz in list(runner.target_bsz):
            if raw_bsz not in runner.graph_cache:
                continue
            b = int(raw_bsz)
            fast_attention_b = fast_attention and b <= 8
            runner._openamika_controls[b] = torch.zeros((b, 2), device=device, dtype=torch.int32)
            runner._openamika_noise[b] = torch.rand((b, runner.decoder.vocab_size), device=device,
                                                    dtype=runner.dtype)
            try:
                with torch.no_grad():
                    # Valid steady-state dummy values for the capture warm-up and capture itself.
                    runner.input_pos_buf[:b] = 2
                    runner.step_buf[:b] = 1
                    runner.prompt_len_buf[:b] = 5
                    runner.max_step_buf[:b] = 10
                    runner.completed_buf[:b] = False
                    runner.y_buf[:b].fill_(runner.decoder.EOS)
                    runner.xy_pos_buf[:b].zero_()
                    runner.xy_dec_buf[:b].zero_()
                    runner.top_k_buf[:b] = 15
                    runner.top_p_buf[:b] = 1.0
                    runner.temperature_buf[:b] = 1.0
                    runner.repetition_penalty_buf[:b] = 1.35
                # One graph for both transformer forward and token step, for this batch bucket. Fast Triton
                # attention reads input_pos directly and does not need the shared bool mask; without it, update the
                # mask in-graph before the forward.
                mask = runner.extra_buffers["attn_mask"][:b]
                kv = [(k[:b], v[:b]) for k, v in runner.kv_cache_buf]

                def combined_body(bsz: int = b, mask: Any = mask, kv: Any = kv,
                                  fast_attention_b: bool = fast_attention_b) -> None:
                    if not fast_attention_b:
                        mask.copy_((positions[None, :] < runner.input_pos_buf[:bsz, None])[:, None, None, :])
                    hidden = runner.decoder.h(runner.xy_pos_buf[:bsz], runner.input_pos_buf[:bsz], kv,
                                              attn_mask=mask)
                    step_body(runner, bsz, hidden)

                stream = torch.cuda.Stream()
                stream.wait_stream(torch.cuda.current_stream())
                with torch.inference_mode(), torch.cuda.stream(stream):
                    for _ in range(3):
                        combined_body()
                torch.cuda.current_stream().wait_stream(stream)
                graph = torch.cuda.CUDAGraph()
                with torch.inference_mode(), torch.cuda.graph(graph):
                    combined_body()
                torch.cuda.synchronize()
                runner._openamika_combined_graphs[b] = graph
            except Exception as e:  # noqa: BLE001
                LOG.warning("combined GPT CUDA graph capture failed for batch %d (%s: %s); using upstream's loop "
                            "for that batch size", b, type(e).__name__, e)
                runner._openamika_combined_graphs.pop(b, None)
            finally:
                with torch.no_grad():
                    for name, saved in snapshot.items():
                        getattr(runner, name).copy_(saved)
                    controls = runner._openamika_controls.get(b)
                    if controls is not None:
                        controls.zero_()
                    torch.cuda.synchronize()

    original_init = ar_runner.ModelRunner.__init__

    def patched_init(self: Any, *args: Any, **kwargs: Any) -> None:
        original_init(self, *args, **kwargs)
        capture_step_graph(self)

    original_decode_step = ar_runner.ModelRunner.decode_step

    def patched_decode_step(self: Any) -> list[Any]:
        graphs = getattr(self, "_openamika_combined_graphs", None)
        if graphs and self._should_use_graph() and self.bound_sessions and not self.waiting_bind:
            sessions = list(self.bound_sessions)
            slots: list[int] = []
            usable = True
            for session in sessions:
                session_slots = self.session_slots.get(session.id, [])
                if session.bsz != 1 or len(session_slots) != 1 or session.step_count <= 0:
                    usable = False
                    break
                slots.append(int(session_slots[0]))
            if usable and len(set(slots)) == len(slots):
                model_len = self._select_bsz(max(slots) + 1)
                graph = graphs.get(model_len)
                if graph is not None:
                    # Fresh sampler noise, matched to upstream's draw order: only active rows, in ascending slot
                    # order, so the same seed gives the same tokens as upstream's token loop when all rows are active.
                    noise = self._openamika_noise[model_len]
                    active = sorted(slots)
                    if len(active) == model_len and active == list(range(model_len)):
                        noise.uniform_()
                    else:
                        fresh = torch.empty((len(active), noise.shape[1]), device=noise.device, dtype=noise.dtype)
                        fresh.uniform_()
                        slot_tensor = torch.tensor(active, device=noise.device, dtype=torch.long)
                        noise.index_copy_(0, slot_tensor, fresh)
                    graph.replay()
                    rows = self._openamika_controls[model_len].tolist()  # one GPU->CPU sync for the whole batch
                    finished: list[Any] = []
                    for session, slot in zip(sessions, slots):
                        new_step, done = rows[slot]
                        new_step = int(new_step)
                        done = bool(done)
                        session.output_lengths = [new_step]
                        session.step_count = new_step
                        session.total_tokens = new_step
                        if done:
                            session.completed = self.completed_buf[slot:slot + 1].clone()
                            session.y_results = [
                                self.y_buf[slot, session.prompt_len:session.prompt_len + new_step].clone()
                            ]
                            self.unbind_session(session)
                            finished.append(session)
                    return finished
        return original_decode_step(self)

    ar_runner.ModelRunner.__init__ = patched_init
    ar_runner.ModelRunner.decode_step = patched_decode_step
    ar_runner.ModelRunner._openamika_full_step = True
    return "installed"
