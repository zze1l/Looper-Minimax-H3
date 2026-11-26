"""
MiniMax H3 Core Integration Module
Encapsulates direct execution of MiniMax H3 reference-to-video and guide injection
from comfy_extras, ensuring decoupled architecture across all node implementations.
Also provides Flow-Matching diffusion context padding (`pad_clips`) for seamless bridge
and circular loop transitions.
"""

import math
import torch
from .looper_utils import (
    extract_video_audio_latents,
    minimax_temporal_to_frames,
    minimax_audio_span,
    wrap_pad_periodic,
    MINIMAX_CLIP_LATENTS,
    MINIMAX_VIDEO_TAIL
)


def format_minimax_loop_prompt(
    prompt: str,
    auto_format: bool = True,
    use_dual_pictures: bool = False,
    use_ref_pictures: bool = True
) -> str:
    """
    Formats a user transition/loop prompt into the native MiniMax H3 Qwen3-VL multimodal structure
    (inspired by ComfyUI-MiniMaxH3-Loop PROMPTING.md):
    - When `use_ref_pictures=True`, ensures explicit `<Picture 1>` (and optional `<Picture 2>`) visual
      subject anchor so Qwen3-VL links the reference image without treating it as a hard shot cut
    - When `use_ref_pictures=False` (e.g. `mode_reference="add_guide_first_last"`), omits `<Picture *>`
      tags so conditioning relies strictly on timeline `MiniMaxH3AddGuide` keyframes and text
    - Appends continuous state reinforcement ('Continuous, smooth, unbroken motion throughout.')
    - Appends `overall_soundscape:` and `non_diegetic_music: N/A` when missing to stabilize
      joint audio-video DiT attention tokens and prevent garbled audio hallucinations.
    """
    clean = (prompt or "").strip()
    if not auto_format:
        return clean

    if not clean:
        if not use_ref_pictures:
            base_visual = "The scene continues in steady, natural motion."
        elif use_dual_pictures:
            base_visual = "The scene in <Picture 1> flows smoothly into <Picture 2> in steady, natural motion."
        else:
            base_visual = "The scene in <Picture 1> continues in steady, natural motion."
        return (
            f"{base_visual} Continuous, smooth, unbroken motion throughout. Steady, natural pace.\n\n"
            "overall_soundscape: steady ambient room tone, natural background atmosphere\n\n"
            "non_diegetic_music: N/A"
        )

    # Separate visual prose from existing audio directives if present
    parts = clean.split("overall_soundscape:", 1)
    visual_part = parts[0].strip()
    sound_part = ("overall_soundscape:" + parts[1]) if len(parts) > 1 else ""

    # 1. Inject <Picture 1> / <Picture 2> subject reference only when ref_images are active
    if use_ref_pictures:
        if "<Picture 1>" not in visual_part:
            if use_dual_pictures and "<Picture 2>" not in visual_part:
                visual_part = f"In <Picture 1> transitioning smoothly toward <Picture 2>, {visual_part}"
            else:
                visual_part = f"In <Picture 1>, {visual_part}"
        elif use_dual_pictures and "<Picture 2>" not in visual_part:
            visual_part = f"{visual_part} Flowing seamlessly into <Picture 2>."

    # 2. Reinforce continuous cyclic state at steady pace if not already present
    lower_vis = visual_part.lower()
    if "continuous, smooth, unbroken" not in lower_vis and "unbroken motion" not in lower_vis:
        if not visual_part.endswith((".", "!", "?")):
            visual_part += "."
        visual_part += " Continuous, smooth, unbroken motion throughout. Steady, natural pace."

    # 3. Ensure steady soundscape directives for the AV DiT stream
    if not sound_part:
        sound_part = (
            "overall_soundscape: steady ambient atmosphere, smooth continuous background tone\n\n"
            "non_diegetic_music: N/A"
        )
    elif "non_diegetic_music:" not in sound_part:
        sound_part = sound_part.strip() + "\n\nnon_diegetic_music: N/A"

    return f"{visual_part}\n\n{sound_part.strip()}"


def apply_minimax_h3_guide(positive, latent, vae, image, frame_idx: int, audio=None, audio_vae=None):
    """Applies MiniMaxH3AddGuide directly from comfy_extras with optional audio."""
    try:
        from comfy_extras.nodes_minimax_h3 import MiniMaxH3AddGuide
        res = MiniMaxH3AddGuide.execute(
            positive=positive,
            latent=latent,
            frame_idx=frame_idx,
            vae=vae,
            audio_vae=audio_vae,
            image=image,
            audio=audio
        )
        if hasattr(res, "args") and len(res.args) > 0:
            return res.args[0]
        elif hasattr(res, "result") and res.result is not None:
            return res.result[0]
        elif isinstance(res, (tuple, list)):
            return res[0]
        return res
    except Exception as e:
        print(f"[LooperMinimaxH3] Warning applying MiniMaxH3AddGuide (frame_idx={frame_idx}): {e}")
        import traceback
        traceback.print_exc()
    return positive


def apply_minimax_h3_continuation_guides(
    positive,
    trans_empty_latent: dict,
    chunk_latent_b: dict,
    chunk_latent_a: dict,
    vae=None,
    audio_vae=None,
    guide_b_audio=None,
    guide_a_audio=None,
    decoded_guide_b=None,
    decoded_guide_a=None,
    k_tokens: int = 7,
    guide_mode: str = "native_latent"
):
    """
    Applies continuation keyframes into MiniMax H3 positive conditioning.
    Supports three strategies (`guide_mode`):
    - `native_latent`: Extracts raw uncompressed latent tokens directly from chunk_latent_b (tail)
      and chunk_latent_a (head) and injects them into 'minimax_keyframes' with causal alignment diagnostics.
    - `add_guide_vae`: Delegates directly to ComfyUI's native `MiniMaxH3AddGuide.execute` using decoded guides.
    - `none`: Skips keyframe injection so diffusion relies on dual reference anchors and asymmetric context padding.
    """
    if positive is None:
        return positive

    mode = (guide_mode or "native_latent").strip().lower()
    k_tokens = int(k_tokens)
    if mode == "none" or k_tokens <= 0:
        print(f"[LooperMinimaxH3] Guide mode '{mode}' (k_tokens={k_tokens}): skipping keyframe injection.")
        return positive

    guide_frames_default = minimax_temporal_to_frames(k_tokens)

    if mode == "add_guide_vae" and decoded_guide_a is not None and decoded_guide_b is not None:
        positive = apply_minimax_h3_guide(
            positive=positive,
            latent=trans_empty_latent,
            vae=vae,
            image=decoded_guide_a[:guide_frames_default],
            frame_idx=-guide_frames_default,
            audio=guide_a_audio if audio_vae is not None else None,
            audio_vae=audio_vae
        )
        positive = apply_minimax_h3_guide(
            positive=positive,
            latent=trans_empty_latent,
            vae=vae,
            image=decoded_guide_b[-guide_frames_default:],
            frame_idx=0,
            audio=guide_b_audio if audio_vae is not None else None,
            audio_vae=audio_vae
        )
        print(f"[LooperMinimaxH3] >>> Applied MiniMaxH3AddGuide (VAE mode, guide_frames={guide_frames_default}f)")
        return positive

    try:
        video_b, audio_b_lat = extract_video_audio_latents(chunk_latent_b)
        video_a, audio_a_lat = extract_video_audio_latents(chunk_latent_a)
        trans_v, trans_a_lat = extract_video_audio_latents(trans_empty_latent)

        if trans_v is None or video_b is None or video_a is None:
            raise ValueError("Invalid latent tensors for continuation keyframing")

        T_trans = trans_v.shape[2]
        total_frames = minimax_temporal_to_frames(T_trans)

        eff_k_b = min(k_tokens, video_b.shape[2])
        eff_k_a = min(k_tokens, video_a.shape[2])
        guide_frames_a = minimax_temporal_to_frames(eff_k_a)

        # Slice pure raw latent tokens (bit-exact from source, zero VAE re-encode loss)
        b_start_idx = video_b.shape[2] - eff_k_b
        raw_b_tail = video_b[:, :, b_start_idx:, :, :].clone()
        raw_a_head = video_a[:, :, :eff_k_a, :, :].clone()

        # Build native keyframes
        keyframe_b = {
            "resolved_frame_index": 0,
            "latent": raw_b_tail
        }

        resolved_a = max(0, total_frames - guide_frames_a)
        keyframe_a = {
            "resolved_frame_index": resolved_a,
            "latent": raw_a_head
        }

        # Attach audio latents if present (converting video tokens -> frames -> 40Hz audio latent tokens)
        if audio_b_lat is not None and audio_a_lat is not None:
            audio_k_b = int(round(minimax_temporal_to_frames(eff_k_b) * (40 / 24)))
            audio_k_a = int(round(minimax_temporal_to_frames(eff_k_a) * (40 / 24)))
            if audio_k_b > 0 and audio_b_lat.shape[-1] >= audio_k_b:
                keyframe_b["audio_latent"] = audio_b_lat[..., -audio_k_b:].clone()
            if audio_k_a > 0 and audio_a_lat.shape[-1] >= audio_k_a:
                keyframe_a["audio_latent"] = audio_a_lat[..., :audio_k_a].clone()

        import node_helpers
        if isinstance(positive, list) and len(positive) > 0 and isinstance(positive[0], (tuple, list)) and len(positive[0]) > 1:
            keyframes = list(positive[0][1].get("minimax_keyframes", []))
        else:
            keyframes = []

        keyframes.append(keyframe_b)
        keyframes.append(keyframe_a)

        positive = node_helpers.conditioning_set_values(positive, {"minimax_keyframes": keyframes})
        b_phase_ok = (b_start_idx % MINIMAX_CLIP_LATENTS) == 0
        a_clip_ok = (resolved_a % 17) == 0
        print(f"[LooperMinimaxH3] >>> Injected Native Latent Continuation Keyframes (k_tokens={k_tokens}):")
        print(f"[LooperMinimaxH3]   - Keyframe B (tail context): resolved_frame_index=0, shape={raw_b_tail.shape}, causal_aligned={b_phase_ok}")
        print(f"[LooperMinimaxH3]   - Keyframe A (head context): resolved_frame_index={resolved_a}, shape={raw_a_head.shape}, clip_aligned={a_clip_ok}")
        return positive
    except Exception as e:
        print(f"[LooperMinimaxH3] Notice: Native latent keyframe injection fell back to AddGuide: {e}")
        if decoded_guide_a is not None and decoded_guide_b is not None:
            positive = apply_minimax_h3_guide(
                positive=positive,
                latent=trans_empty_latent,
                vae=vae,
                image=decoded_guide_a[:guide_frames_default],
                frame_idx=-guide_frames_default,
                audio=guide_a_audio if audio_vae is not None else None,
                audio_vae=audio_vae
            )
            positive = apply_minimax_h3_guide(
                positive=positive,
                latent=trans_empty_latent,
                vae=vae,
                image=decoded_guide_b[-guide_frames_default:],
                frame_idx=0,
                audio=guide_b_audio if audio_vae is not None else None,
                audio_vae=audio_vae
            )
    return positive


def _detect_autogrow_start_index(ref_node_cls, input_name: str, default: int = 0) -> int:
    """Detects whether a ComfyUI AUTOGROW input uses 0-indexed or 1-indexed keys without external scans."""
    try:
        schema_fn = getattr(ref_node_cls, "define_schema", None)
        if callable(schema_fn):
            schema = schema_fn()
            for inp in getattr(schema, "inputs", []) or []:
                if getattr(inp, "id", None) == input_name:
                    template = getattr(inp, "template", None)
                    if template is not None and hasattr(template, "start_index"):
                        return int(template.start_index)
    except Exception:
        pass
    return int(default)


def _build_autogrow_dict(values: list, prefix: str, start_index: int = 0) -> dict:
    """Builds a clean indexed dictionary for ComfyUI autogrow inputs (e.g. ref_image_0/ref_image_1)."""
    return {f"{prefix}{start_index + idx}": val for idx, val in enumerate(values) if val is not None}


def apply_minimax_h3_first_last_guides(
    positive,
    latent: dict,
    vae,
    first_frame,
    last_frame,
    start_frame_idx: int = 0,
    end_frame_idx: int = -1,
):
    """
    Injects single-frame MiniMaxH3AddGuide anchors at the first and last frames of the transition
    (`start_frame_idx` and `end_frame_idx`) without overlapping multi-frame continuation guides.
    """
    if positive is None:
        return positive

    if first_frame is not None:
        f0 = first_frame[:1] if isinstance(first_frame, torch.Tensor) and first_frame.ndim == 4 else first_frame
        positive = apply_minimax_h3_guide(
            positive=positive,
            latent=latent,
            vae=vae,
            image=f0,
            frame_idx=int(start_frame_idx),
            audio=None,
            audio_vae=None
        )

    if last_frame is not None:
        f1 = last_frame[:1] if isinstance(last_frame, torch.Tensor) and last_frame.ndim == 4 else last_frame
        positive = apply_minimax_h3_guide(
            positive=positive,
            latent=latent,
            vae=vae,
            image=f1,
            frame_idx=int(end_frame_idx),
            audio=None,
            audio_vae=None
        )

    print(
        f"[LooperMinimaxH3] >>> Applied First/Last Transition AddGuide "
        f"(first frame_idx={int(start_frame_idx)}, last frame_idx={int(end_frame_idx)})"
    )
    return positive


def call_minimax_h3_reference(
    clip,
    vae,
    image_0,
    image_1,
    width: int,
    height: int,
    length: int,
    prompt: str = "",
    audio_vae=None,
    ref_audios=None,
    auto_format_prompt: bool = True,
    use_dual_ref: bool = False,
    use_ref_images: bool = True
):
    """
    Directly executes MiniMaxH3ReferenceToVideo from comfy_extras.
    - When `use_ref_images=True`: sends `<Picture 1>` (and `<Picture 2>` if `use_dual_ref=True` or
      `<Picture 2>` is in prompt) via `ref_images`.
    - When `use_ref_images=False` (`mode_reference="add_guide_first_last"`): sends empty `ref_images={}`
      and omits `<Picture *>` tags so the transition is anchored exclusively via `MiniMaxH3AddGuide`
      keyframes on the timeline.
    """
    try:
        from comfy_extras.nodes_minimax_h3 import MiniMaxH3ReferenceToVideo
        has_pic2_in_prompt = "<Picture 2>" in (prompt or "")
        effective_dual = bool(use_ref_images and (use_dual_ref or has_pic2_in_prompt) and image_1 is not None)

        formatted_prompt = format_minimax_loop_prompt(
            prompt=prompt,
            auto_format=auto_format_prompt,
            use_dual_pictures=effective_dual,
            use_ref_pictures=use_ref_images
        )

        if use_ref_images:
            img_start = _detect_autogrow_start_index(MiniMaxH3ReferenceToVideo, "ref_images", default=0)
            img_list = [image_0, image_1] if effective_dual else [image_0]
            ref_images = _build_autogrow_dict(img_list, "ref_image_", start_index=img_start)
        else:
            ref_images = {}

        kwargs = {
            "clip": clip,
            "prompt": formatted_prompt,
            "width": width,
            "height": height,
            "length": length,
            "ref_image_size": "match",
            "vae": vae,
            "audio_vae": audio_vae,
            "ref_images": ref_images
        }
        if ref_audios and audio_vae is not None:
            aud_start = _detect_autogrow_start_index(MiniMaxH3ReferenceToVideo, "ref_audios", default=0)
            aud_list = []
            if "ref_audio_0" in ref_audios:
                aud_list.append(ref_audios["ref_audio_0"])
            if effective_dual and "ref_audio_1" in ref_audios:
                aud_list.append(ref_audios["ref_audio_1"])
            if aud_list:
                kwargs["ref_audios"] = _build_autogrow_dict(aud_list, "ref_audio_", start_index=aud_start)

        res = MiniMaxH3ReferenceToVideo.execute(**kwargs)
        
        pos = None
        lat = None
        if hasattr(res, "args") and len(res.args) >= 2:
            pos, lat = res.args[0], res.args[1]
        elif hasattr(res, "result") and res.result is not None and len(res.result) >= 2:
            pos, lat = res.result[0], res.result[1]
        elif isinstance(res, (tuple, list)) and len(res) >= 2:
            pos, lat = res[0], res[1]

        if pos is not None and lat is not None:
            print(
                f"[LooperMinimaxH3] MiniMaxH3ReferenceToVideo executed successfully "
                f"(ref_anchors={len(ref_images)}, use_ref_images={use_ref_images}, dual={effective_dual}, length={length}f)!"
            )
            return pos, lat
    except Exception as e:
        print(f"[LooperMinimaxH3] Error calling MiniMaxH3ReferenceToVideo: {e}")
        import traceback
        traceback.print_exc()
    return None, None


def _edge_pad_temporal(tensor: torch.Tensor, target_len: int, dim: int, side: str) -> torch.Tensor:
    """Extends a tensor along `dim` to `target_len` by repeating its boundary slice (no circular wrap)."""
    cur_len = tensor.shape[dim]
    if cur_len >= target_len:
        return tensor
    pad_len = target_len - cur_len
    if side == "left":
        edge = tensor.narrow(dim, 0, 1)
        reps = [1] * tensor.ndim
        reps[dim] = pad_len
        return torch.cat([edge.repeat(*reps), tensor], dim=dim)
    edge = tensor.narrow(dim, cur_len - 1, 1)
    reps = [1] * tensor.ndim
    reps[dim] = pad_len
    return torch.cat([tensor, edge.repeat(*reps)], dim=dim)


def _extract_bridge_context_slice(
    video: torch.Tensor,
    audio: torch.Tensor,
    side: str,
    pv: int,
    pa: int,
    guide_offset_v: int = 0,
    guide_offset_a: int = 0
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """
    Extracts non-overlapping pre-guide (Chunk B tail, side='left') or post-guide (Chunk A head, side='right')
    context tensors of exact length `pv` (video) and `pa` (audio) for asymmetric Flow-Matching bridge padding.
    """
    ctx_v = None
    if isinstance(video, torch.Tensor) and video.ndim == 5 and video.shape[2] > 0 and pv > 0:
        t_len = video.shape[2]
        off = max(0, int(guide_offset_v))
        if side == "left":
            end_v = max(1, t_len - off) if t_len > off else t_len
            # Align left context start to causal 5-token block boundary (t % 5 == 0) when available
            if end_v >= pv:
                aligned_start = ((end_v - pv) // MINIMAX_CLIP_LATENTS) * MINIMAX_CLIP_LATENTS
                start_v = max(0, aligned_start)
                end_v = start_v + pv
            else:
                start_v = 0
            ctx_v = _edge_pad_temporal(video[:, :, start_v:end_v, :, :].clone(), pv, dim=2, side="left")
        else:
            start_v = off if t_len > off else 0
            end_v = min(t_len, start_v + pv)
            ctx_v = _edge_pad_temporal(video[:, :, start_v:end_v, :, :].clone(), pv, dim=2, side="right")

    ctx_a = None
    if isinstance(audio, torch.Tensor) and audio.ndim >= 3 and audio.shape[-1] > 0 and pa > 0:
        a_len = audio.shape[-1]
        off_a = max(0, int(guide_offset_a))
        if side == "left":
            end_a = max(1, a_len - off_a) if a_len > off_a else a_len
            start_a = max(0, end_a - pa)
            ctx_a = _edge_pad_temporal(audio[..., start_a:end_a].clone(), pa, dim=-1, side="left")
        else:
            start_a = off_a if a_len > off_a else 0
            end_a = min(a_len, start_a + pa)
            ctx_a = _edge_pad_temporal(audio[..., start_a:end_a].clone(), pa, dim=-1, side="right")

    return ctx_v, ctx_a


def _resolve_sigma_tensor(
    sigmas,
    timestep,
    batch_size: int,
    ndim: int,
    device,
    dtype
) -> torch.Tensor:
    """Resolves a broadcastable Flow-Matching sigma tensor in [0.0, 1.0] for context noising."""
    src = sigmas if isinstance(sigmas, torch.Tensor) and sigmas.numel() > 0 else None
    if src is None and isinstance(timestep, torch.Tensor) and timestep.numel() > 0:
        src = timestep.to(device=device, dtype=torch.float32)
        if float(src.max().item()) > 1.0:
            src = src / 1000.0
    if src is None:
        shape = [1] * ndim
        return torch.zeros(shape, device=device, dtype=dtype)

    flat = src.to(device=device, dtype=dtype).reshape(-1).clamp(0.0, 1.0)
    if flat.numel() == batch_size:
        shape = [batch_size] + [1] * (ndim - 1)
        return flat.view(*shape)
    shape = [1] * ndim
    return flat[:1].view(*shape)


def _match_batch(tensor: torch.Tensor, batch_size: int, device, dtype) -> torch.Tensor:
    """Aligns batch dimension, device, and dtype of a context/noise tensor to match active latent."""
    t = tensor.to(device=device, dtype=dtype)
    if t.shape[0] == batch_size:
        return t
    if t.shape[0] == 1:
        return t.expand(batch_size, *([-1] * (t.ndim - 1)))
    rep = (batch_size + t.shape[0] - 1) // t.shape[0]
    return t.repeat(rep, *([1] * (t.ndim - 1)))[:batch_size]


def minimax_loop_sampler_wrapper(executor, guider, sigmas, extra_args, callback, noise, *args, **kwargs):
    """
    ComfyUI WrappersMP.SAMPLER_SAMPLE wrapper (inspired by ComfyUI-MiniMaxH3-Loop):
    - Generates orthogonal `minimax_h3_loop_noise_swap` for circular loop padding
    - Generates fixed per-run Flow-Matching noise (`minimax_h3_bridge_noise`) for asymmetric bridge context padding
    - Resets step counter (`minimax_h3_loop_step = 0`) for per-step circular wrap rolling.
    """
    try:
        import comfy.utils
        shapes = getattr(guider.inner_model, "latent_shapes", None)
        video_noise = comfy.utils.unpack_latents(noise, shapes)[0] if shapes else noise
        t_opts = extra_args.setdefault("model_options", {}).setdefault("transformer_options", {})
        t_opts["minimax_h3_loop_step"] = 0

        base_seed = int(extra_args.get("seed") or 0)
        pad_mode = t_opts.get("minimax_h3_loop_pad_mode", "circular_loop")
        if pad_mode != "bridge_context":
            if torch.count_nonzero(video_noise) == 0:
                swap = video_noise
            else:
                seed = (base_seed + 1) % (2 ** 64)
                generator = torch.Generator(device=video_noise.device).manual_seed(seed)
                swap = torch.randn(
                    video_noise.shape,
                    generator=generator,
                    device=video_noise.device,
                    dtype=video_noise.dtype
                ) - video_noise
            t_opts["minimax_h3_loop_noise_swap"] = swap
        else:
            t_opts.pop("minimax_h3_loop_noise_swap", None)

        # Deterministic per-run Flow-Matching noise for asymmetric bridge context (Chunk B left / Chunk A right)
        bridge_ctx = t_opts.get("minimax_h3_bridge_context")
        if isinstance(bridge_ctx, dict):
            bridge_noise = {}
            for offset, key in ((1, "left_video"), (2, "right_video"), (3, "left_audio"), (4, "right_audio")):
                ref_t = bridge_ctx.get(key)
                if isinstance(ref_t, torch.Tensor):
                    gen = torch.Generator(device=video_noise.device).manual_seed((base_seed + offset) % (2 ** 64))
                    bridge_noise[key] = torch.randn(
                        ref_t.shape,
                        generator=gen,
                        device=video_noise.device,
                        dtype=video_noise.dtype
                    )
            t_opts["minimax_h3_bridge_noise"] = bridge_noise
    except Exception as e:
        print(f"[LooperMinimaxH3] Warning in minimax_loop_sampler_wrapper: {e}")
    return executor(guider, sigmas, extra_args, callback, noise, *args, **kwargs)


def _normalize_bridge_context_for_model(patched_model, left_v, right_v, left_a, right_a):
    """
    Converts VAE-space context latents (`chunk_latent["samples"]`) into the DiT's normalized
    DIFFUSION_MODEL latent space via `model.process_latent_in` / `latent_format.process_in`.
    Prevents catastrophic exposure blowout and glitches from mixing unnormalized VAE latents
    with normalized DiT latents during self-attention.
    Returns: (left_v, right_v, left_a, right_a, is_normalized)
    """
    inner_model = getattr(patched_model, "model", None)
    if inner_model is None:
        # Headless unit test mock without ComfyUI inner model
        return left_v, right_v, left_a, right_a, True

    process_in = getattr(inner_model, "process_latent_in", None)
    if not callable(process_in):
        latent_fmt = getattr(inner_model, "latent_format", None)
        process_in = getattr(latent_fmt, "process_in", None) if latent_fmt is not None else None

    if not callable(process_in):
        return left_v, right_v, left_a, right_a, False

    def _norm_pair(v_t, a_t):
        if a_t is not None:
            try:
                import comfy.nested_tensor
                nt = comfy.nested_tensor.NestedTensor((v_t, a_t))
                out = process_in(nt)
                if hasattr(out, "is_nested") and out.is_nested:
                    tensors = out.tensors if hasattr(out, "tensors") else out.unbind()
                    return tensors[0], (tensors[1] if len(tensors) > 1 else a_t)
            except Exception:
                pass
        return process_in(v_t), a_t

    try:
        lv, la = _norm_pair(left_v, left_a)
        rv, ra = _norm_pair(right_v, right_a)
        return lv, rv, la, ra, True
    except Exception as e:
        print(f"[LooperMinimaxH3] Warning normalizing bridge context via process_latent_in: {e}")
        return left_v, right_v, left_a, right_a, False


def _run_bridge_context_diffusion(executor, x, timestep, context, transformer_options, kwargs, pad: int):
    """
    Asymmetric bridge context padding for open transitions (Chunk B -> Trans -> Chunk A):
    Prepends `pad` clips of DiT-normalized Chunk B tail and appends `pad` clips of DiT-normalized Chunk A head
    noised at current sigma:
        x_t = (1 - sigma) * x_0_dit + sigma * eps
    Preserves exact 5K + 2 token structure and linearly shifts keyframe indices by `+ pad * 17`.
    """
    video, audio = x[0], x[1]
    bridge_ctx = transformer_options.get("minimax_h3_bridge_context")
    if not isinstance(bridge_ctx, dict) or not bridge_ctx.get("normalized", False):
        return executor(x, timestep, context, transformer_options, **kwargs)

    x0_left_v = bridge_ctx.get("left_video")
    x0_right_v = bridge_ctx.get("right_video")
    if not isinstance(x0_left_v, torch.Tensor) or not isinstance(x0_right_v, torch.Tensor):
        return executor(x, timestep, context, transformer_options, **kwargs)

    if x0_left_v.shape[1] != video.shape[1] or x0_left_v.shape[3:] != video.shape[3:]:
        return executor(x, timestep, context, transformer_options, **kwargs)
    if x0_right_v.shape[1] != video.shape[1] or x0_right_v.shape[3:] != video.shape[3:]:
        return executor(x, timestep, context, transformer_options, **kwargs)

    pv = x0_left_v.shape[2]
    B = video.shape[0]
    sigmas = transformer_options.get("sigmas")
    sigma_v = _resolve_sigma_tensor(sigmas, timestep, B, video.ndim, video.device, video.dtype)

    bridge_noise = transformer_options.get("minimax_h3_bridge_noise") or {}
    eps_left_v = bridge_noise.get("left_video")
    eps_right_v = bridge_noise.get("right_video")
    if not isinstance(eps_left_v, torch.Tensor) or eps_left_v.shape != x0_left_v.shape:
        gen_l = torch.Generator(device=video.device).manual_seed(101)
        eps_left_v = torch.randn(x0_left_v.shape, generator=gen_l, device=video.device, dtype=video.dtype)
    if not isinstance(eps_right_v, torch.Tensor) or eps_right_v.shape != x0_right_v.shape:
        gen_r = torch.Generator(device=video.device).manual_seed(202)
        eps_right_v = torch.randn(x0_right_v.shape, generator=gen_r, device=video.device, dtype=video.dtype)

    x0_l = _match_batch(x0_left_v, B, video.device, video.dtype)
    x0_r = _match_batch(x0_right_v, B, video.device, video.dtype)
    n_l = _match_batch(eps_left_v, B, video.device, video.dtype)
    n_r = _match_batch(eps_right_v, B, video.device, video.dtype)

    left_v_t = (1.0 - sigma_v) * x0_l + sigma_v * n_l
    right_v_t = (1.0 - sigma_v) * x0_r + sigma_v * n_r
    padded_video = torch.cat([left_v_t, video, right_v_t], dim=2)

    pa = minimax_audio_span(pad)
    padded_audio = audio
    if isinstance(audio, torch.Tensor) and audio.ndim >= 3 and pa > 0:
        x0_left_a = bridge_ctx.get("left_audio")
        x0_right_a = bridge_ctx.get("right_audio")
        if (isinstance(x0_left_a, torch.Tensor) and isinstance(x0_right_a, torch.Tensor)
                and x0_left_a.shape[1:-1] == audio.shape[1:-1] and x0_right_a.shape[1:-1] == audio.shape[1:-1]):
            pa = x0_left_a.shape[-1]
            sigma_a = _resolve_sigma_tensor(sigmas, timestep, audio.shape[0], audio.ndim, audio.device, audio.dtype)
            eps_la = bridge_noise.get("left_audio")
            eps_ra = bridge_noise.get("right_audio")
            if not isinstance(eps_la, torch.Tensor) or eps_la.shape != x0_left_a.shape:
                gen_la = torch.Generator(device=audio.device).manual_seed(303)
                eps_la = torch.randn(x0_left_a.shape, generator=gen_la, device=audio.device, dtype=audio.dtype)
            if not isinstance(eps_ra, torch.Tensor) or eps_ra.shape != x0_right_a.shape:
                gen_ra = torch.Generator(device=audio.device).manual_seed(404)
                eps_ra = torch.randn(x0_right_a.shape, generator=gen_ra, device=audio.device, dtype=audio.dtype)
            left_a_t = (1.0 - sigma_a) * _match_batch(x0_left_a, audio.shape[0], audio.device, audio.dtype) + sigma_a * _match_batch(eps_la, audio.shape[0], audio.device, audio.dtype)
            right_a_t = (1.0 - sigma_a) * _match_batch(x0_right_a, audio.shape[0], audio.device, audio.dtype) + sigma_a * _match_batch(eps_ra, audio.shape[0], audio.device, audio.dtype)
            padded_audio = torch.cat([left_a_t, audio, right_a_t], dim=-1)
        else:
            padded_audio = _edge_pad_temporal(_edge_pad_temporal(audio, audio.shape[-1] + pa, dim=-1, side="left"), audio.shape[-1] + 2 * pa, dim=-1, side="right")

    args = dict(kwargs)
    payload = kwargs.get("minimax_payload")
    if payload and payload.get("keyframes"):
        frame_shift = pad * 17
        keyframes = [
            dict(kf, resolved_frame_index=int(kf["resolved_frame_index"]) + frame_shift)
            for kf in payload["keyframes"]
        ]
        args["minimax_payload"] = dict(payload, keyframes=keyframes)

    if kwargs.get("denoise_mask") is not None:
        dm = kwargs["denoise_mask"]
        pad_ones = torch.ones((dm.shape[0], dm.shape[1], pv, dm.shape[3], dm.shape[4]), device=dm.device, dtype=dm.dtype)
        args["denoise_mask"] = torch.cat([pad_ones, dm, pad_ones], dim=2)
    if kwargs.get("audio_denoise_mask") is not None and pa > 0:
        adm = kwargs["audio_denoise_mask"]
        a_shape = list(adm.shape)
        a_shape[-1] = pa
        pad_a_ones = torch.ones(a_shape, device=adm.device, dtype=adm.dtype)
        args["audio_denoise_mask"] = torch.cat([pad_a_ones, adm, pad_a_ones], dim=-1)

    out = executor([padded_video, padded_audio], timestep, context, transformer_options, **args)
    v_out = out[0][:, :, pv : pv + video.shape[2]]
    if isinstance(audio, torch.Tensor) and len(out) > 1 and isinstance(out[1], torch.Tensor) and pa > 0:
        a_out = out[1][..., pa : pa + audio.shape[-1]]
    else:
        a_out = out[1] if len(out) > 1 else audio
    return [v_out, a_out]


def _run_single_circular_view(executor, video, audio, timestep, context, transformer_options, kwargs,
                              pad: int, shift_clips: int = 0):
    """Executes one periodic-wrapped diffusion pass optionally rolled by `shift_clips`."""
    n = video.shape[2] - MINIMAX_VIDEO_TAIL
    clips = n // MINIMAX_CLIP_LATENTS
    na = minimax_audio_span(clips)
    audio_tail = audio.shape[-1] - na
    pv = pad * MINIMAX_CLIP_LATENTS
    pa = minimax_audio_span(pad)

    shift_v = (shift_clips % clips) * MINIMAX_CLIP_LATENTS if clips > 0 else 0
    shift_a = minimax_audio_span(shift_clips % clips) if clips > 0 else 0
    shift_f = (shift_clips % clips) * 17 if clips > 0 else 0

    v_core = torch.roll(video[:, :, :n], shifts=-shift_v, dims=2) if shift_v else video[:, :, :n]
    a_core = torch.roll(audio[..., :na], shifts=-shift_a, dims=-1) if shift_a else audio[..., :na]

    args = dict(kwargs)
    payload = kwargs.get("minimax_payload")
    if payload and payload.get("keyframes"):
        frames = clips * 17
        keyframes = [
            dict(kf, resolved_frame_index=pad * 17 + ((kf["resolved_frame_index"] - shift_f) % max(1, frames)))
            for kf in payload["keyframes"]
        ]
        args["minimax_payload"] = dict(payload, keyframes=keyframes)

    if kwargs.get("denoise_mask") is not None:
        dm_core = kwargs["denoise_mask"][:, :, :n]
        if shift_v:
            dm_core = torch.roll(dm_core, shifts=-shift_v, dims=2)
        args["denoise_mask"] = wrap_pad_periodic(dm_core, pv, pv + MINIMAX_VIDEO_TAIL, 2)
    if kwargs.get("audio_denoise_mask") is not None:
        adm_core = kwargs["audio_denoise_mask"][..., :na]
        if shift_a:
            adm_core = torch.roll(adm_core, shifts=-shift_a, dims=-1)
        args["audio_denoise_mask"] = wrap_pad_periodic(adm_core, pa, pa + audio_tail, -1)

    padded_video = wrap_pad_periodic(v_core, pv, pv + MINIMAX_VIDEO_TAIL, 2)
    noise_swap = transformer_options.get("minimax_h3_loop_noise_swap")
    sigmas = transformer_options.get("sigmas")
    if noise_swap is not None and sigmas is not None and noise_swap.shape[2] >= n:
        rep = max(1, video.shape[0] // max(1, noise_swap.shape[0]))
        ns = noise_swap.repeat(rep, 1, 1, 1, 1)
        ns_core = torch.roll(ns[:, :, :n], shifts=-shift_v, dims=2) if shift_v else ns[:, :, :n]
        swap = wrap_pad_periodic(ns_core, pv, pv + MINIMAX_VIDEO_TAIL, 2).to(video.dtype)
        swap[:, :, pv:pv + n] = 0
        if args.get("denoise_mask") is not None:
            swap = swap * args["denoise_mask"]
        sigma = sigmas.view(-1, 1, 1, 1, 1).to(video.dtype)
        padded_video = torch.addcmul(padded_video, sigma, swap)

    padded_audio = wrap_pad_periodic(a_core, pa, pa + audio_tail, -1)
    out = executor([padded_video, padded_audio], timestep, context, transformer_options, **args)
    v_out = out[0][:, :, pv:pv + n]
    a_out = out[1][..., pa:pa + na]
    if shift_v:
        v_out = torch.roll(v_out, shifts=shift_v, dims=2)
    if shift_a:
        a_out = torch.roll(a_out, shifts=shift_a, dims=-1)
    return v_out, a_out, audio_tail


def _run_circular_loop_diffusion(executor, x, timestep, context, transformer_options, kwargs, pad: int):
    """
    Circular periodic diffusion padding (inspired by ComfyUI-MiniMaxH3-Loop):
    Supports per-step wrap rolling (`minimax_h3_loop_roll`) and 2-view shifted audio blending (`views=2`)
    that eliminates audio seam spikes while taking video strictly from view 1.
    """
    video, audio = x[0], x[1]
    n = video.shape[2] - MINIMAX_VIDEO_TAIL
    if n <= 0 or n % MINIMAX_CLIP_LATENTS != 0:
        return executor(x, timestep, context, transformer_options, **kwargs)

    clips = n // MINIMAX_CLIP_LATENTS
    use_roll = bool(transformer_options.get("minimax_h3_loop_roll", False))
    views = max(1, int(transformer_options.get("minimax_h3_loop_views", 1)))
    step = int(transformer_options.get("minimax_h3_loop_step", 0))
    shift_1 = (step % clips) if (use_roll and clips > 1) else 0
    if use_roll:
        transformer_options["minimax_h3_loop_step"] = step + 1

    v_out, a_out, audio_tail = _run_single_circular_view(
        executor, video, audio, timestep, context, transformer_options, kwargs, pad=pad, shift_clips=shift_1
    )

    if views >= 2 and clips >= 2 and a_out.shape[-1] > 0:
        shift_2 = (shift_1 + clips // 2) % clips
        _, a_out_2, _ = _run_single_circular_view(
            executor, video, audio, timestep, context, transformer_options, kwargs, pad=pad, shift_clips=shift_2
        )
        na = a_out.shape[-1]
        # Smooth periodic cosine blend: 0.0 at view 1's seam (uses view 2 interior), 1.0 at view 1's interior
        phase = torch.arange(na, device=a_out.device, dtype=torch.float32)
        seam_offset = float(minimax_audio_span(shift_1))
        angle = 2.0 * math.pi * ((phase - seam_offset) / float(na))
        w1 = (0.5 * (1.0 - torch.cos(angle))).to(dtype=a_out.dtype)
        w1 = w1.view(*([1] * (a_out.ndim - 1)), na)
        a_out = w1 * a_out + (1.0 - w1) * a_out_2

    return [wrap_pad_periodic(v_out, 0, MINIMAX_VIDEO_TAIL, 2), wrap_pad_periodic(a_out, 0, audio_tail, -1)]


def minimax_circular_diffusion_wrapper(executor, x, timestep, context, transformer_options, **kwargs):
    """
    ComfyUI WrappersMP.DIFFUSION_MODEL wrapper supporting both:
    - `bridge_context`: Asymmetric Flow-Matching padding with real Chunk B tail (left) and Chunk A head (right)
    - `circular_loop`: Periodic wrap padding with optional per-step roll and 2-view audio blending.
    """
    pad = int(transformer_options.get("minimax_h3_loop_pad_clips", 0))
    if pad <= 0 or not isinstance(x, (list, tuple)) or len(x) < 2:
        return executor(x, timestep, context, transformer_options, **kwargs)

    pad_mode = transformer_options.get("minimax_h3_loop_pad_mode", "circular_loop")
    if pad_mode == "bridge_context" and transformer_options.get("minimax_h3_bridge_context") is not None:
        return _run_bridge_context_diffusion(executor, x, timestep, context, transformer_options, kwargs, pad)

    return _run_circular_loop_diffusion(executor, x, timestep, context, transformer_options, kwargs, pad)


def patch_minimax_h3_continuity(
    model,
    chunk_latent_b: dict = None,
    chunk_latent_a: dict = None,
    pad_clips: int = 0,
    pad_mode: str = "bridge_context",
    guide_tokens: int = 0,
    loop_views: int = 1,
    loop_roll: bool = False
):
    """
    Clones the ComfyUI ModelPatcher and installs diffusion context padding
    (`minimax_circular_diffusion_wrapper` + `minimax_loop_sampler_wrapper`) when `pad_clips > 0`:
    - `bridge_context`: Asymmetric Flow-Matching padding with DiT-normalized Chunk B tail (left) and Chunk A head (right)
    - `circular_loop`: Periodic wrap padding with optional per-step roll and 2-view audio blending.
    """
    if model is None:
        return None

    if pad_clips <= 0:
        return model

    # Clone the model patcher to avoid mutating the base model
    patched_model = model.clone() if hasattr(model, "clone") else model

    try:
        effective_mode = pad_mode if pad_mode in ("bridge_context", "circular_loop") else "bridge_context"
        bridge_context = None
        if effective_mode == "bridge_context" and chunk_latent_b is not None and chunk_latent_a is not None:
            vb, ab = extract_video_audio_latents(chunk_latent_b)
            va, aa = extract_video_audio_latents(chunk_latent_a)
            pv = int(pad_clips) * MINIMAX_CLIP_LATENTS
            pa = minimax_audio_span(int(pad_clips))
            g_off_v = max(0, int(guide_tokens))
            g_off_a = int(round(minimax_temporal_to_frames(g_off_v) * (40 / 24))) if g_off_v > 0 else 0
            left_v, left_a = _extract_bridge_context_slice(vb, ab, "left", pv, pa, g_off_v, g_off_a)
            right_v, right_a = _extract_bridge_context_slice(va, aa, "right", pv, pa, g_off_v, g_off_a)
            if left_v is not None and right_v is not None:
                left_v, right_v, left_a, right_a, is_norm = _normalize_bridge_context_for_model(
                    patched_model, left_v, right_v, left_a, right_a
                )
                if is_norm:
                    bridge_context = {
                        "left_video": left_v,
                        "right_video": right_v,
                        "left_audio": left_a,
                        "right_audio": right_a,
                        "normalized": True,
                    }
                else:
                    print("[LooperMinimaxH3] Notice: Model lacks process_latent_in; disabling bridge context padding to prevent exposure mismatch.")
                    effective_mode = "disabled"
            else:
                effective_mode = "disabled"
        elif effective_mode == "bridge_context":
            effective_mode = "disabled"

        if effective_mode == "disabled":
            print("[LooperMinimaxH3] Bridge context padding skipped safely (passthrough diffusion preserved).")
        else:
            if hasattr(patched_model, "model_options"):
                t_opts = patched_model.model_options.setdefault("transformer_options", {})
                t_opts["minimax_h3_loop_pad_clips"] = int(pad_clips)
                t_opts["minimax_h3_loop_pad_mode"] = effective_mode
                t_opts["minimax_h3_loop_views"] = max(1, int(loop_views))
                t_opts["minimax_h3_loop_roll"] = bool(loop_roll)
                if bridge_context is not None:
                    t_opts["minimax_h3_bridge_context"] = bridge_context
                else:
                    t_opts.pop("minimax_h3_bridge_context", None)

            try:
                import comfy.patcher_extension
                diff_key = comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL
                samp_key = comfy.patcher_extension.WrappersMP.SAMPLER_SAMPLE
            except Exception:
                diff_key = "diffusion_model"
                samp_key = "sampler_sample"

            if hasattr(patched_model, "add_wrapper_with_key"):
                patched_model.add_wrapper_with_key(diff_key, "minimax_h3_loop", minimax_circular_diffusion_wrapper)
                patched_model.add_wrapper_with_key(samp_key, "minimax_h3_loop", minimax_loop_sampler_wrapper)
            elif hasattr(patched_model, "add_wrapper"):
                patched_model.add_wrapper(diff_key, minimax_circular_diffusion_wrapper)
            print(
                f"[LooperMinimaxH3] Installed Diffusion Context Wrapper "
                f"(mode={effective_mode}, pad_clips={pad_clips}, views={max(1, int(loop_views))}, roll={bool(loop_roll)})"
            )
    except Exception as e:
        print(f"[LooperMinimaxH3] Warning installing diffusion context wrapper: {e}")

    return patched_model
