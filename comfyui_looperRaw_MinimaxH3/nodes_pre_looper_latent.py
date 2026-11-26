import time
import torch

try:
    from comfy.utils import ProgressBar
except ImportError:
    ProgressBar = None

from .looper_utils import (
    minimax_temporal_to_frames,
    minimax_frames_to_temporal,
    snap_to_minimax_token_boundary,
    snap_trans_duration_for_minimax,
    snap_guide_tokens_to_minimax_phase,
    extract_video_audio_latents,
    slice_minimax_latent,
    save_preview_video
)

from .minimax_core import (
    apply_minimax_h3_continuation_guides,
    apply_minimax_h3_first_last_guides,
    call_minimax_h3_reference,
    patch_minimax_h3_continuity
)

class PreLooperLatentMinimaxNode:
    """
    Pre Looper Latent node for MiniMax H3 (PreLooperLatentMinimax).
    Homologous to PreLooperMinimaxNode, operating 100% in latent space:
    - Receives incoming video latent (NestedTensor or standard 5D tensor)
    - Performs head/tail cuts and middle seam splitting natively in latent space
    - Extracts 22-frame context guides (7 latent tokens)
    - Generates base conditioning and empty transition latent for SamplerCustomAdvanced
    - TIP: Wire chunk_latent_b and chunk_latent_a to LooperContinuityPatcher to eliminate
      diffusion boundary drift and guarantee 100% seamless transition continuity!
    """
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "latent": ("LATENT", {"tooltip": "Incoming video latent to loop (e.g. from EmptyMiniMaxH3LatentAV or sampler output)"}),
                "clip": ("CLIP",),
                "vae": ("VAE",),
                "prompt": ("STRING", {"multiline": True, "default": ""}),
                "trans_duration": ("INT", {"default": 46, "min": 5, "max": 1000, "step": 1, "tooltip": "Net transition frames (auto-snapped to nearest valid 17k+5 MiniMax H3 generation length)"}),
                "head_a": ("INT", {"default": 0, "min": 0, "max": 10000, "step": 1, "tooltip": "Frames to cut from the start of Chunk A"}),
                "tail_b": ("INT", {"default": 0, "min": 0, "max": 10000, "step": 1, "tooltip": "Frames to cut from the end of Chunk B"}),
                "seam_frame": ("INT", {"default": 0, "min": 0, "max": 10000, "step": 1, "tooltip": "Frame where new video begins (cut between Chunk A and B). 0 = auto middle split"}),
            },
            "optional": {
                "audio_vae": ("VAE",),
                "model": ("MODEL", {"tooltip": "Optional MiniMax H3 Diffusion Model. Connect here to apply asymmetric bridge context padding / continuity patching directly inside Pre Looper."}),
                "prompt_assist": ("BOOLEAN", {"default": True, "tooltip": "Format prompt automatically with MiniMax H3 <Picture 1> anchor, steady-pace motion directive, and overall_soundscape"}),
                "dual_ref": ("BOOLEAN", {"default": False, "tooltip": "Optional dual reference (<Picture 1> + <Picture 2>). Keep False (recommended) to avoid two-shot camera cuts/shake while keyframes anchor start/end"}),
                "guide_mode": (["native_latent", "add_guide_vae"], {"default": "native_latent", "tooltip": "Keyframing strategy: native_latent (zero VAE loss, recommended) or add_guide_vae (standard MiniMaxH3AddGuide). Use guide_tokens=2 (5f) for minimal anchoring"}),
                "guide_tokens": ("INT", {"default": 7, "min": 2, "max": 12, "step": 5, "tooltip": "Causal phase-safe guide tokens congruent to 5k+2: 7 tokens (22f, recommended) or 2 tokens (5f, minimal). Non-(5k+2) values cause VAE exposure flare"}),
                "pad_clips": ("INT", {"default": 0, "min": 0, "max": 4, "step": 1, "tooltip": "17-frame clips of asymmetric real Chunk B/A context added on each side during diffusion with Flow-Matching noise (0 = disabled, 1 = recommended with model connected)"}),
                "mode_reference": (["first_last_reference", "add_guide_first_last", "both"], {"default": "first_last_reference", "tooltip": "Transition boundary conditioning: first_last_reference (R2V ref_images only), add_guide_first_last (single-frame AddGuide on first & last transition frames without ref_images), or both (ref_images + first/last transition AddGuide)"}),
            }
        }

    RETURN_TYPES = ("LATENT", "LATENT", "CONDITIONING", "LATENT", "AUDIO", "AUDIO", "MODEL")
    RETURN_NAMES = ("chunk_latent_a", "chunk_latent_b", "positive", "latent", "chunk_audio_a", "chunk_audio_b", "model")
    FUNCTION = "process"
    CATEGORY = "LooperMinimaxH3"

    def process(self, latent: dict, clip, vae, prompt: str,
                trans_duration: int, head_a: int = 0, tail_b: int = 0,
                seam_frame: int = 0, audio_vae=None, model=None,
                prompt_assist: bool = True, guide_tokens: int = 7,
                pad_clips: int = 0, dual_ref: bool = False,
                guide_mode: str = "native_latent",
                mode_reference: str = "first_last_reference", **kwargs):
        
        # Override cuts from optional connected inputs if provided
        opt_h = kwargs.get("opt_head_a", -1)
        if opt_h is not None and opt_h >= 0:
            head_a = opt_h
        opt_t = kwargs.get("opt_tail_b", -1)
        if opt_t is not None and opt_t >= 0:
            tail_b = opt_t
        opt_s = kwargs.get("opt_seam_frame", -1)
        if opt_s is not None and opt_s >= 0:
            seam_frame = opt_s
        
        t_start = time.perf_counter()
        pbar = ProgressBar(100) if ProgressBar is not None else None
        if pbar is not None:
            pbar.update_absolute(5, 100)

        print("\n" + "=" * 65)
        print(f"[LooperMinimaxH3] >>> PREPROCESS LATENT START")
        print("=" * 65)

        # 1. Inspect incoming latent tensor
        video_tensor, audio_tensor = extract_video_audio_latents(latent)
        if video_tensor is None or video_tensor.ndim != 5:
            raise ValueError(f"[LooperMinimaxH3] Expected a 5D video latent tensor [B, C, T, H, W], got {video_tensor.shape if video_tensor is not None else None}")

        total_tokens = video_tensor.shape[2]
        target_h = video_tensor.shape[3] * 16
        target_w = video_tensor.shape[4] * 16
        total_frames = minimax_temporal_to_frames(total_tokens)

        # 2. Convert cuts to latent token indices
        head_a = max(0, head_a)
        tail_b = max(0, tail_b)

        # Smart disambiguation: detect if tail_b was passed as absolute frame index (e.g. 73 in a 107f video)
        # instead of relative cut frames from end
        if tail_b > (total_frames // 2) and tail_b > head_a and (head_a + tail_b + 44 > total_frames) and tail_b <= total_frames:
            converted_tail = max(0, total_frames - tail_b)
            print(f"[LooperMinimaxH3] Interpreting tail_b={tail_b} as absolute end frame -> cut from end: {converted_tail}f")
            tail_b = converted_tail

        # Enforce minimum 44 frames active window (22 frames for Chunk A + 22 frames for Chunk B)
        max_possible_tail = max(0, total_frames - head_a - 44)
        if tail_b > max_possible_tail and total_frames >= 44:
            print(f"[LooperMinimaxH3] Clamping tail_b from {tail_b}f to {max_possible_tail}f to preserve 44f (14t) MiniMax context.")
            tail_b = max_possible_tail

        # Convert cuts to latent token indices snapped to causal 3D block boundaries (multiples of 5 tokens: 0, 5, 10...)
        # Guarantees that Chunk A and Chunk B always start at temporal convolution phase t % 5 == 0, eliminating
        # the t=0 causal activation surge (+43% brightness flare / blown out look) when decoded with VAEDecode.
        head_tokens = snap_to_minimax_token_boundary(minimax_frames_to_temporal(head_a)) if head_a > 0 else 0
        tail_tokens = snap_to_minimax_token_boundary(minimax_frames_to_temporal(tail_b)) if tail_b > 0 else 0

        min_required_tokens = head_tokens + tail_tokens + 14  # 7 tokens for A (22f) + 7 tokens for B (22f) minimum
        if total_tokens < min_required_tokens:
            raise ValueError(
                f"[LooperMinimaxH3] Latent has {total_tokens} temporal tokens (~{total_frames} frames), but at least "
                f"{min_required_tokens} tokens (~{minimax_temporal_to_frames(min_required_tokens)} frames) are required "
                f"for head_a ({head_tokens}t), tail_b ({tail_tokens}t) and 14 tokens (44f) minimum context. "
                f"Adjust head_a or tail_b."
            )

        end_token = total_tokens - tail_tokens
        active_tokens = end_token - head_tokens
        min_seam_token = head_tokens + 5
        max_seam_token = end_token - 5

        if seam_frame <= 0:
            # Auto split: align seam to causal 3D block boundary (multiple of 5 tokens: 0, 5, 10, 15, 20...)
            # Guarantees that Chunk B begins at causal phase t % 5 == 0, eliminating the t=0 causal activation surge
            # (+43% brightness flare / blown out look) when decoded with VAEDecode.
            ideal_seam = head_tokens + (active_tokens // 2)
            snapped = snap_to_minimax_token_boundary(ideal_seam)
            if snapped < min_seam_token:
                snapped_up = ((min_seam_token + 4) // 5) * 5
                seam_token = snapped_up if snapped_up <= max_seam_token else min_seam_token
            elif snapped > max_seam_token:
                snapped_down = (max_seam_token // 5) * 5
                seam_token = snapped_down if snapped_down >= min_seam_token else max_seam_token
            else:
                seam_token = snapped
        else:
            raw_seam = minimax_frames_to_temporal(seam_frame)
            snapped = snap_to_minimax_token_boundary(raw_seam)
            seam_token = max(min_seam_token, min(snapped, max_seam_token))

        actual_seam_frame = minimax_temporal_to_frames(seam_token)

        if pbar is not None:
            pbar.update_absolute(40, 100)

        # 3. Pure Homologous Latent Splitting (Identical to Video PreLooper: active[:split] and active[split:])
        # Chunk A is sliced with +2 tokens (length congruent to 5k + 2) so that when decoded individually by VAEDecode,
        # pad_tokens == 0, eliminating VAE temporal padding anomaly at the tail of Chunk A.
        # PostLooperLatent automatically deduplicates these 2 overlapping tokens upon assembly.
        chunk_a_end = min(total_tokens, seam_token + 2)
        chunk_latent_a = slice_minimax_latent(latent, head_tokens, chunk_a_end)
        chunk_latent_b = slice_minimax_latent(latent, seam_token, end_token)
        chunk_a_tokens = chunk_a_end - head_tokens
        chunk_b_tokens = end_token - seam_token

        # 4. Resolve reference/guide modes and decode ONLY the strictly required causal-aligned slices
        raw_ref_mode = kwargs.get("reference_mode", mode_reference)
        ref_mode_norm = raw_ref_mode.strip().lower() if isinstance(raw_ref_mode, str) and raw_ref_mode.strip() else "first_last_reference"
        if ref_mode_norm not in ("first_last_reference", "add_guide_first_last", "both"):
            ref_mode_norm = "first_last_reference"
        use_ref_images = ref_mode_norm in ("first_last_reference", "both")
        use_first_last_add_guide = ref_mode_norm in ("add_guide_first_last", "both")
        effective_dual_ref = bool(dual_ref or (ref_mode_norm == "both"))

        guide_mode_norm = guide_mode.strip().lower() if isinstance(guide_mode, str) and guide_mode.strip() else "native_latent"
        max_avail_guides = min(12, chunk_a_tokens, chunk_b_tokens)
        if guide_mode_norm == "none" or int(guide_tokens) <= 0:
            # Backward-compatible safety guard: unanchored 0-token stitching breaks modulo-5 VAE phase
            # (causing +43% exposure flares & glitches). Automatically fall back to minimal phase-safe 2 tokens (5f).
            print(
                "[LooperMinimaxH3] Notice: guide_mode='none' violates MiniMax H3 modulo-5 VAE phase; "
                "using minimal phase-safe native_latent anchoring (guide_tokens=2 / 5f)."
            )
            guide_mode_norm = "native_latent"
            eff_guide_tokens = snap_guide_tokens_to_minimax_phase(2, min_tokens=2, max_tokens=max_avail_guides)
        else:
            snapped_gt = snap_guide_tokens_to_minimax_phase(int(guide_tokens), min_tokens=2, max_tokens=max_avail_guides)
            if snapped_gt != int(guide_tokens):
                print(
                    f"[LooperMinimaxH3] Snapped guide_tokens from {guide_tokens} to phase-safe {snapped_gt} "
                    f"(5k+2 invariant prevents VAE exposure flare & glitches)."
                )
            eff_guide_tokens = snapped_gt
        eff_guide_frames = minimax_temporal_to_frames(eff_guide_tokens)
        decode_tokens = eff_guide_tokens
        decode_frames = eff_guide_frames

        # Minimize VAE decoding work when native_latent is active:
        # - In native_latent + first_last_reference (dual_ref=False), only image_0 (2 tokens = 5f) is needed -> skip dec_a!
        # - In native_latent + dual_ref / add_guide_first_last / both, only 2 tokens (5f) per side are needed instead of 7t (22f)!
        needs_full_guides_rgb = (guide_mode_norm == "add_guide_vae")
        needs_image_1 = bool(use_first_last_add_guide or (use_ref_images and (effective_dual_ref or "<Picture 2>" in (prompt or ""))))

        t_dec = time.perf_counter()
        preview_frames = kwargs.get("preview_frames")
        decoded_full = None
        if preview_frames is not None and isinstance(preview_frames, torch.Tensor) and preview_frames.ndim >= 4:
            candidate = preview_frames[0] if preview_frames.ndim == 5 else preview_frames
            if candidate.shape[1] == target_h and candidate.shape[2] == target_w:
                decoded_full = candidate

        chunk_a_start_frame = minimax_temporal_to_frames(head_tokens)
        chunk_b_end_frame = minimax_temporal_to_frames(end_token)
        head_frame = chunk_a_start_frame
        end_frame = chunk_b_end_frame
        decoded_tokens_count = 0

        if decoded_full is not None:
            # Extract context guides directly from available full video frames (zero extra VAE decode cost)
            decoded_guide_a = decoded_full[head_frame : min(decoded_full.shape[0], head_frame + decode_frames)].detach().clamp(0.0, 1.0)
            if decoded_guide_a.shape[0] < decode_frames:
                decoded_guide_a = decoded_full[:min(decode_frames, decoded_full.shape[0])].detach().clamp(0.0, 1.0)

            decoded_guide_b = decoded_full[max(0, end_frame - decode_frames) : min(decoded_full.shape[0], end_frame)].detach().clamp(0.0, 1.0)
            if decoded_guide_b.shape[0] < decode_frames:
                decoded_guide_b = decoded_full[-min(decode_frames, decoded_full.shape[0]):].detach().clamp(0.0, 1.0)
        else:
            decoded_guide_a = None
            decoded_guide_b = None
            req_toks = max(7, decode_tokens) if needs_full_guides_rgb else 2
            try:
                # Causal-aligned minimal slice for Chunk B tail (always needed for image_0)
                b_causal_start = max(0, ((end_token - req_toks) // 5) * 5)
                if (end_token - b_causal_start) < 2 and b_causal_start >= 5:
                    b_causal_start -= 5
                b_slice = video_tensor[:, :, b_causal_start:end_token].contiguous()
                decoded_tokens_count += int(b_slice.shape[2])
                with torch.no_grad():
                    dec_b = vae.decode(b_slice)
                if dec_b.ndim == 5:
                    dec_b = dec_b[0]
                keep_b = min(decode_frames, dec_b.shape[0]) if needs_full_guides_rgb else 1
                decoded_guide_b = dec_b[-keep_b:].detach().clamp(0.0, 1.0)

                # Causal-aligned minimal slice for Chunk A head (skip completely when unused!)
                if needs_full_guides_rgb or needs_image_1:
                    a_slice_end = min(total_tokens, head_tokens + req_toks)
                    a_slice = video_tensor[:, :, head_tokens:a_slice_end].contiguous()
                    decoded_tokens_count += int(a_slice.shape[2])
                    with torch.no_grad():
                        dec_a = vae.decode(a_slice)
                    if dec_a.ndim == 5:
                        dec_a = dec_a[0]
                    keep_a = min(decode_frames, dec_a.shape[0]) if needs_full_guides_rgb else 1
                    decoded_guide_a = dec_a[:keep_a].detach().clamp(0.0, 1.0)
            except Exception:
                # Direct guide slice decode fallback
                guide_latent_b = slice_minimax_latent(chunk_latent_b, chunk_b_tokens - decode_tokens, chunk_b_tokens)
                g_video_b, _ = extract_video_audio_latents(guide_latent_b)
                with torch.no_grad():
                    decoded_guide_b = vae.decode(g_video_b)
                if decoded_guide_b.ndim == 5:
                    decoded_guide_b = decoded_guide_b[0]
                decoded_guide_b = decoded_guide_b.detach().clamp(0.0, 1.0)[-decode_frames:]

                if needs_full_guides_rgb or needs_image_1:
                    guide_latent_a = slice_minimax_latent(chunk_latent_a, 0, decode_tokens)
                    g_video_a, _ = extract_video_audio_latents(guide_latent_a)
                    with torch.no_grad():
                        decoded_guide_a = vae.decode(g_video_a)
                    if decoded_guide_a.ndim == 5:
                        decoded_guide_a = decoded_guide_a[0]
                    decoded_guide_a = decoded_guide_a.detach().clamp(0.0, 1.0)[:decode_frames]

        elapsed_dec = time.perf_counter() - t_dec

        # Reference images (extracted from clean causal-aligned boundary slices):
        # image_0 (<Picture 1>): last frame of Chunk B context (origin of transition)
        last_b_idx = max(0, decoded_guide_b.shape[0] - 1)
        image_0 = decoded_guide_b[last_b_idx : last_b_idx + 1]

        # image_1 (<Picture 2>): first frame of Chunk A context (destination of transition, None if skipped)
        image_1 = decoded_guide_a[0:1] if decoded_guide_a is not None and decoded_guide_a.shape[0] > 0 else None

        # 5. Audio handling and slicing (matching cuts 1:1)
        video_audio = kwargs.get("load_audio")
        fps = 24.0
        chunk_audio_a = None
        chunk_audio_b = None
        guide_a_audio = None
        guide_b_audio = None

        if video_audio is not None and "waveform" in video_audio and video_audio["waveform"].shape[-1] > 0:
            sr = video_audio["sample_rate"]
            waveform = video_audio["waveform"]
            total_samples = waveform.shape[-1]

            start_samp = max(0, int(round(chunk_a_start_frame * sr / fps)))
            seam_samp = min(total_samples, int(round(actual_seam_frame * sr / fps)))
            end_samp = min(total_samples, int(round(chunk_b_end_frame * sr / fps)))

            chunk_audio_a = {
                "waveform": waveform[..., start_samp:seam_samp],
                "sample_rate": sr
            }
            chunk_audio_b = {
                "waveform": waveform[..., seam_samp:end_samp],
                "sample_rate": sr
            }

            guide_a_end_samp = min(total_samples, int(round((chunk_a_start_frame + eff_guide_frames) * sr / fps)))
            guide_b_start_samp = max(0, int(round((chunk_b_end_frame - eff_guide_frames) * sr / fps)))

            guide_a_audio = {
                "waveform": waveform[..., start_samp:guide_a_end_samp],
                "sample_rate": sr
            }
            guide_b_audio = {
                "waveform": waveform[..., guide_b_start_samp:end_samp],
                "sample_rate": sr
            }


        empty_audio = {"waveform": torch.zeros((1, 2, 0), dtype=torch.float32), "sample_rate": 44100}
        out_audio_a = chunk_audio_a if chunk_audio_a is not None else empty_audio
        out_audio_b = chunk_audio_b if chunk_audio_b is not None else empty_audio

        if pbar is not None:
            pbar.update_absolute(80, 100)

        # 7. Auto-snap net trans_duration so total generation length strictly satisfies MiniMax H3 17k + 5
        snapped_net_trans, duration_length = snap_trans_duration_for_minimax(trans_duration, eff_guide_frames)
        if snapped_net_trans != int(trans_duration):
            print(
                f"[LooperMinimaxH3] Auto-snapped trans_duration: {trans_duration}f -> {snapped_net_trans}f net "
                f"(total={duration_length}f = 17*{(duration_length - 5) // 17}+5, guides=2x{eff_guide_frames}f)"
            )

        # 8. Execute MiniMaxH3ReferenceToVideo for base conditioning & latent
        ref_audios = None
        if audio_vae is not None and guide_b_audio is not None and guide_b_audio["waveform"].shape[-1] > 0:
            ref_audios = {"ref_audio_0": guide_b_audio, "ref_audio_1": guide_a_audio}

        t_ref = time.perf_counter()
        positive, trans_empty_latent = call_minimax_h3_reference(
            clip=clip,
            vae=vae,
            image_0=image_0,
            image_1=image_1,
            width=target_w,
            height=target_h,
            length=duration_length,
            prompt=prompt,
            audio_vae=audio_vae,
            ref_audios=ref_audios,
            auto_format_prompt=prompt_assist,
            use_dual_ref=effective_dual_ref,
            use_ref_images=use_ref_images
        )
        elapsed_ref = time.perf_counter() - t_ref

        if positive is None or trans_empty_latent is None:
            raise RuntimeError(
                "[LooperMinimaxH3] Failed to generate conditioning and latent using MiniMaxH3ReferenceToVideo. "
                "Ensure MiniMax H3 models and comfy_extras are properly installed."
            )

        if isinstance(trans_empty_latent, dict):
            trans_empty_latent["guide_overlap_tokens"] = eff_guide_tokens

        if pbar is not None:
            pbar.update_absolute(90, 100)

        # 9. Inject MiniMax H3 Continuation Guides into positive conditioning
        # Note: Continuation guides already anchor frames 0..eff_guide_frames-1 (ending at image_0)
        # and total-eff_guide_frames..total-1 (starting at image_1). Never inject a second colliding
        # 1-frame AddGuide on top of them, as overlapping keyframes at non-17k offsets repeat/freeze boundary frames.
        positive = apply_minimax_h3_continuation_guides(
            positive=positive,
            trans_empty_latent=trans_empty_latent,
            chunk_latent_b=chunk_latent_b,
            chunk_latent_a=chunk_latent_a,
            vae=vae,
            audio_vae=audio_vae,
            guide_b_audio=guide_b_audio,
            guide_a_audio=guide_a_audio,
            decoded_guide_b=decoded_guide_b,
            decoded_guide_a=decoded_guide_a,
            k_tokens=eff_guide_tokens,
            guide_mode=guide_mode_norm
        )

        # 9b. Inject single-frame AddGuide at frame 0 / -1 ONLY when no multi-frame continuation guides occupy the timeline
        if use_first_last_add_guide and eff_guide_frames == 0:
            positive = apply_minimax_h3_first_last_guides(
                positive=positive,
                latent=trans_empty_latent,
                vae=vae,
                first_frame=image_0,
                last_frame=image_1,
                start_frame_idx=0,
                end_frame_idx=-1
            )

        # 10. Asymmetric Bridge Context Padding on optional `model` input
        patched_model = None
        if model is not None:
            patched_model = patch_minimax_h3_continuity(
                model=model,
                chunk_latent_b=chunk_latent_b,
                chunk_latent_a=chunk_latent_a,
                pad_clips=pad_clips,
                pad_mode="bridge_context",
                guide_tokens=eff_guide_tokens
            )

        if pbar is not None:
            pbar.update_absolute(100, 100)

        t_total = time.perf_counter() - t_start

        # Detailed Metrics Summary
        print("-" * 65)
        print(f"[LooperMinimaxH3] >>> PREPROCESS LATENT METRICS SUMMARY:")
        print(f"[LooperMinimaxH3]  - Latent Dimensions: {total_tokens}t (~{total_frames}f) @ {target_w}x{target_h}")
        print(f"[LooperMinimaxH3]  - Selective VAE Decode ({decoded_tokens_count}t, mode={guide_mode_norm}): {elapsed_dec:.2f}s")
        print(f"[LooperMinimaxH3]  - Chunk Latent A: {chunk_a_tokens}t (~{minimax_temporal_to_frames(chunk_a_tokens)}f, tokens {head_tokens}..{seam_token - 1})")
        print(f"[LooperMinimaxH3]  - Seam Split Token: Token {seam_token} (~Frame {actual_seam_frame})")
        print(f"[LooperMinimaxH3]  - Chunk Latent B: {chunk_b_tokens}t (~{minimax_temporal_to_frames(chunk_b_tokens)}f, tokens {seam_token}..{end_token - 1})")
        print(f"[LooperMinimaxH3]  - Transition Span: {snapped_net_trans}f net + 2x{eff_guide_frames}f guides = {duration_length}f (17*{(duration_length - 5) // 17}+5), mode_reference={ref_mode_norm}, dual_ref={dual_ref} in {elapsed_ref:.2f}s")
        if model is not None:
            print(f"[LooperMinimaxH3]  - Integrated Model Patch: mode=bridge_context, pad_clips={pad_clips}")
        print(f"[LooperMinimaxH3]  - TOTAL PREPROCESS TIME: {t_total:.2f}s")
        print("=" * 65 + "\n")

        return (
            chunk_latent_a,
            chunk_latent_b,
            positive,
            trans_empty_latent,
            out_audio_a,
            out_audio_b,
            patched_model
        )


class PreLooperLatentPreviewMinimaxNode:
    """
    Pre Looper Latent Preview Node for MiniMax H3 (PreLooperLatentPreviewMinimax).
    Positioned prior to PreLooperLatentMinimax in pure latent workflows:
    - Receives incoming latent tensor directly from base generator
    - Decodes a fast, lightweight miniature preview using the provided VAE
    - Provides interactive timeline panel (scrubber, head cut, tail cut, seam adjustment, circular loop playback)
    - Passes through latent intact (no re-encoding / no generation drift)
    - Outputs head_a, tail_b, seam_frame and preview_frames for downstream PreLooperLatentMinimax
    """
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "latent": ("LATENT", {"tooltip": "Incoming video latent to preview and set cut points"}),
                "vae": ("VAE", {"tooltip": "VAE to decode miniature preview frames"}),
                "head_a": ("INT", {"default": 0, "min": 0, "max": 10000, "step": 1, "tooltip": "Frames to cut from the start of Chunk A"}),
                "tail_b": ("INT", {"default": 0, "min": 0, "max": 10000, "step": 1, "tooltip": "Frames to cut from the end of Chunk B"}),
                "seam_frame": ("INT", {"default": 0, "min": 0, "max": 10000, "step": 1, "tooltip": "Frame where new video begins (cut between Chunk A and B). 0 = auto middle split"}),
            },
            "optional": {
                "fps": ("FLOAT", {"default": 24.0, "min": 1.0, "max": 60.0, "step": 1.0, "tooltip": "Framerate for the preview playback"}),
                "preview_max_dim": ("INT", {"default": 384, "min": 128, "max": 768, "step": 32, "tooltip": "Maximum spatial dimension for lightweight miniature preview"}),
            }
        }

    RETURN_TYPES = ("LATENT", "INT", "INT", "INT", "IMAGE")
    RETURN_NAMES = ("latent", "head_a", "tail_b", "seam_frame", "preview_frames")
    OUTPUT_NODE = True
    FUNCTION = "process"
    CATEGORY = "LooperMinimaxH3"

    def process(self, latent: dict, vae, head_a: int = 0, tail_b: int = 0, seam_frame: int = 0,
                fps: float = 24.0, preview_max_dim: int = 384, **kwargs):
        t_start = time.perf_counter()
        pbar = ProgressBar(100) if ProgressBar is not None else None
        if pbar is not None:
            pbar.update_absolute(10, 100)

        print("\n" + "=" * 65)
        print(f"[LooperMinimaxH3] >>> PRE-LOOPER LATENT PREVIEW START")
        print("=" * 65)

        video_tensor, _ = extract_video_audio_latents(latent)
        if video_tensor is None or video_tensor.ndim != 5:
            raise ValueError(f"[LooperMinimaxH3] Expected a 5D video latent tensor [B, C, T, H, W], got {video_tensor.shape if video_tensor is not None else None}")

        total_tokens = video_tensor.shape[2]
        total_frames = minimax_temporal_to_frames(total_tokens)

        # Smart disambiguation: detect if tail_b was passed as absolute frame index
        head_a = max(0, head_a)
        tail_b = max(0, tail_b)
        if tail_b > (total_frames // 2) and tail_b > head_a and (head_a + tail_b + 44 > total_frames) and tail_b <= total_frames:
            converted_tail = max(0, total_frames - tail_b)
            print(f"[LooperMinimaxH3] Interpreting tail_b={tail_b} as absolute end frame -> cut from end: {converted_tail}f")
            tail_b = converted_tail

        max_possible_tail = max(0, total_frames - head_a - 44)
        if tail_b > max_possible_tail and total_frames >= 44:
            print(f"[LooperMinimaxH3] Clamping tail_b from {tail_b}f to {max_possible_tail}f to preserve 44f (14t) MiniMax context.")
            tail_b = max_possible_tail

        if pbar is not None:
            pbar.update_absolute(30, 100)

        # 1. Decode latent via VAE
        try:
            with torch.no_grad():
                decoded = vae.decode(video_tensor)
            if decoded.ndim == 5:
                decoded = decoded[0]  # Shape: [T, H, W, C]
        except Exception as e:
            print(f"[LooperMinimaxH3] VAE decode failed during preview: {e}")
            raise RuntimeError(f"Error decoding latent with VAE for miniature preview: {e}")

        if pbar is not None:
            pbar.update_absolute(70, 100)

        # 2. Downscale decoded frames if exceeding preview_max_dim to preserve memory
        num_frames, h, w, c = decoded.shape
        if h > preview_max_dim or w > preview_max_dim:
            scale = min(1.0, preview_max_dim / max(h, w))
            new_h = max(64, (int(round(h * scale)) // 2) * 2)
            new_w = max(64, (int(round(w * scale)) // 2) * 2)
            t_perm = decoded.permute(0, 3, 1, 2)
            t_down = torch.nn.functional.interpolate(t_perm, size=(new_h, new_w), mode="bilinear", align_corners=False)
            preview_frames = t_down.permute(0, 2, 3, 1).clamp(0.0, 1.0).cpu()
        else:
            preview_frames = decoded.clamp(0.0, 1.0).cpu()

        # 3. Encode lightweight miniature MP4 preview video for ComfyUI web UI
        preview_meta = save_preview_video(preview_frames, fps=fps, max_dim=preview_max_dim)

        if pbar is not None:
            pbar.update_absolute(100, 100)

        t_elapsed = time.perf_counter() - t_start
        print(f"[LooperMinimaxH3] Preview generated: {num_frames} frames ({preview_frames.shape[2]}x{preview_frames.shape[1]}) in {t_elapsed:.2f}s")
        print(f"[LooperMinimaxH3] Cuts configured -> Head: {head_a}f, Tail: {tail_b}f, Seam: {seam_frame}f")
        print("=" * 65 + "\n")

        ui_output = {"videos": [preview_meta]} if preview_meta else {}
        return {
            "ui": ui_output,
            "result": (latent, int(head_a), int(tail_b), int(seam_frame), preview_frames)
        }

