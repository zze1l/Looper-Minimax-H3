import math
import time
import torch

from .looper_utils import (
    minimax_temporal_to_frames,
    minimax_frames_to_temporal,
    extract_video_audio_latents,
    create_latent_dict,
    harmonize_transition_manifold,
    circular_vae_decode_minimax,
    deduplicate_seam_frames,
    wrap_pad_periodic,
    MINIMAX_CLIP_LATENTS,
    MINIMAX_VIDEO_TAIL,
    MINIMAX_FRAME_RESCALE,
    concat_audio,
)

class PostLooperLatentMinimaxNode:
    """
    Post Looper Latent node for MiniMax H3 (PostLooperLatentMinimax / postlooper_latent).
    Homologous to PostLooperVideoMinimaxNode, operating natively in latent space:
    - Trims the guide overlap (e.g. 7 tokens / 22 frames at start and end) of trans_latent
    - Supports both frame count (e.g. 22) and token count (e.g. 7) with automatic disambiguation
    - Joins in seamless circular loop order in VRAM: [chunk_latent_b] + [trimmed_trans] + [chunk_latent_a]
    - Assembles audio circularly with smooth crossfades if audio inputs are connected
    - Clean contract identical to PostLooperVideoMinimaxNode (LATENT, AUDIO, INT)
    """
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "trans_latent": ("LATENT", {"tooltip": "Generated transition latent from MiniMax H3 (output of SamplerCustomAdvanced)"}),
                "chunk_latent_b": ("LATENT", {"tooltip": "Second half of original video in latent space (output 'chunk_latent_b' from Pre Looper Latent)"}),
                "chunk_latent_a": ("LATENT", {"tooltip": "First half of original video in latent space (output 'chunk_latent_a' from Pre Looper Latent)"}),
            },
            "optional": {
                "trans_audio": ("AUDIO", {"tooltip": "Optional audio of transition video"}),
                "chunk_audio_b": ("AUDIO", {"tooltip": "Audio of Chunk B (output 'chunk_audio_b' from Pre Looper Latent)"}),
                "chunk_audio_a": ("AUDIO", {"tooltip": "Audio of Chunk A (output 'chunk_audio_a' from Pre Looper Latent)"}),
                "fps": ("FLOAT", {"default": 24.0, "min": 1.0, "max": 120.0, "step": 0.1, "tooltip": "Framerate for audio trimming (default 24.0)"}),
                "smooth_boundaries": ("BOOLEAN", {"default": True, "tooltip": "Align per-channel DC exposure at Seam 1 and Seam 2 without injecting spatial ghosting/shake"}),
                "harmonize_manifold": ("BOOLEAN", {"default": True, "tooltip": "Smoothly harmonize transition per-channel latent exposure and contrast from Chunk B to Chunk A (prevents exposure jumps during latent upscaling)"}),
                "ensure_5k2_tail": ("BOOLEAN", {"default": False, "tooltip": "Optional: append 2 periodic wrap tokens (+5f of Chunk B) for downstream upscalers that strictly require 5k+2 tokens. Keep False (default) for a 100% seamless loop with zero repeated frames at the wrap-around"}),
                "circular_pad_clips": ("INT", {"default": 0, "min": 0, "max": 2, "step": 1, "tooltip": "Wrap periodic 17-frame clips on both ends of assembled loop for seamless circular VAE decoding (0 = disabled)"}),
                "guide_tokens": ("INT", {"default": 7, "min": 2, "max": 12, "step": 5, "tooltip": "Guide tokens trimmed from each end of trans_latent (must match Pre Looper Latent guide_tokens: 7 = 22f, 2 = 5f, 12 = 39f; prevents SamplerCustomAdvanced metadata loss)"}),
            }
        }

    RETURN_TYPES = ("LATENT", "AUDIO", "INT")
    RETURN_NAMES = ("latent", "audio", "length")
    FUNCTION = "process"
    CATEGORY = "LooperMinimaxH3"

    def process(self, trans_latent: dict, chunk_latent_b: dict, chunk_latent_a: dict,
                trans_audio=None, chunk_audio_b=None, chunk_audio_a=None,
                fps: float = 24.0, smooth_boundaries: bool = True,
                harmonize_manifold: bool = True, ensure_5k2_tail: bool = False,
                circular_pad_clips: int = 0, guide_tokens: int = 7, **kwargs):
        
        t_start = time.perf_counter()

        # Support backwards-compatible input slot names
        if chunk_audio_b is None:
            chunk_audio_b = kwargs.get("chunk_b_audio")
        if chunk_audio_a is None:
            chunk_audio_a = kwargs.get("chunk_a_audio")

        # In MiniMax H3 (matching the reference workflow), loop order is circular B -> Trans -> A:
        # [chunk_b] -> [trimmed_trans] -> [chunk_a].
        # When Chunk A ends, it loops back to Chunk B, which is the 100% continuous original video seam.
        meta_guide_tokens = trans_latent.get("guide_overlap_tokens") if isinstance(trans_latent, dict) else None
        if "guide_overlap_tokens" in kwargs:
            guide_overlap_tokens = kwargs["guide_overlap_tokens"]
        elif "guide_overlap" in kwargs:
            guide_overlap_tokens = kwargs["guide_overlap"]
        elif meta_guide_tokens is not None and int(guide_tokens) == 7:
            guide_overlap_tokens = int(meta_guide_tokens)
        else:
            guide_overlap_tokens = int(guide_tokens)
        loop_order = kwargs.get("loop_order", "B -> Trans -> A (Recommended)")
        harmonize_manifold = bool(kwargs.get("harmonize_manifold", harmonize_manifold))
        ensure_5k2_tail = bool(kwargs.get("ensure_5k2_tail", ensure_5k2_tail))
        circular_pad_clips = int(kwargs.get("circular_pad_clips", circular_pad_clips))

        # 1. Extract latents
        trans_video, trans_audio_lat = extract_video_audio_latents(trans_latent)
        chunk_b_video, chunk_b_audio_lat = extract_video_audio_latents(chunk_latent_b)
        chunk_a_video, chunk_a_audio_lat = extract_video_audio_latents(chunk_latent_a)

        trans_tokens = trans_video.shape[2]

        # 2. Smart Disambiguation for Guide Overlap:
        # In MiniMax H3, guides are 22 frames = 7 latent tokens.
        # If the parameter is passed >= 14 (e.g. 22, as in standard video postlooper),
        # interpret it as frames and convert to temporal tokens via minimax_frames_to_temporal().
        # If passed < 14 (e.g. 7 tokens), treat it directly as tokens.
        if guide_overlap_tokens >= 14:
            actual_guide_tokens = minimax_frames_to_temporal(guide_overlap_tokens)
            overlap_frames = guide_overlap_tokens
            print(f"[LooperMinimaxH3] Interpreting guide_overlap={guide_overlap_tokens}f as frames -> {actual_guide_tokens} latent tokens.")
        else:
            actual_guide_tokens = max(0, guide_overlap_tokens)
            overlap_frames = 22 if actual_guide_tokens == 7 else minimax_temporal_to_frames(actual_guide_tokens)

        # 3. Trim guide overlap tokens from transition latent
        # Exactly matching the reference workflow, trimming actual_guide_tokens (7 tokens / 22 frames)
        # on both ends eliminates any duplicate frames while preserving exact temporal continuity.
        start_trim = actual_guide_tokens
        end_trim = actual_guide_tokens

        if actual_guide_tokens > 0:
            min_required = start_trim + end_trim
            if trans_tokens <= min_required:
                req_frames = minimax_temporal_to_frames(min_required)
                trans_frames = minimax_temporal_to_frames(trans_tokens)
                raise ValueError(
                    f"[LooperMinimaxH3] trans_latent has only {trans_tokens} temporal tokens (~{trans_frames} frames). "
                    f"It must have more than {min_required} guide tokens (~{req_frames} frames). "
                    f"Ensure trans_duration in Pre Looper Latent is set appropriately."
                )
            trimmed_trans_video = trans_video[:, :, start_trim:trans_tokens - end_trim, :, :].clone()

            # Smooth per-channel exposure/contrast manifold harmonization across the transition (Chunk B -> Chunk A)
            # Preserves 100% of spatial structure on-manifold so downstream Latent Upscalers do not amplify exposure shifts.
            pre_harm = trimmed_trans_video
            if harmonize_manifold and trimmed_trans_video.shape[2] > 0:
                trimmed_trans_video = harmonize_transition_manifold(trimmed_trans_video, chunk_b_video, chunk_a_video)
            harm_applied = (trimmed_trans_video is not pre_harm)

            # Pure per-channel DC/exposure alignment at Seam 1 (Chunk B -> Trans) and Seam 2 (Trans -> Chunk A):
            # Never subtracts 2D spatial differences into real video latents, preventing off-manifold ghosting,
            # glitches, and shake moves when feeding the assembled loop into a Latent Upscaler / 2nd-pass sampler.
            if smooth_boundaries and trimmed_trans_video.shape[2] > 0:
                t_trim = trimmed_trans_video.shape[2]
                can_seam1 = (
                    chunk_b_video.shape[2] > 0
                    and trans_video.shape[3:] == chunk_b_video.shape[3:]
                    and trans_video.std() > 1e-3
                    and chunk_b_video.std() > 1e-3
                )
                can_seam2 = (
                    chunk_a_video.shape[2] > 0
                    and trans_video.shape[3:] == chunk_a_video.shape[3:]
                    and trans_video.std() > 1e-3
                    and chunk_a_video.std() > 1e-3
                )
                if can_seam1 and can_seam2 and t_trim >= 2:
                    k1 = min(4, t_trim // 2)
                    k2 = min(4, t_trim - k1)
                else:
                    k1 = min(4, t_trim) if can_seam1 else 0
                    k2 = min(4, t_trim) if can_seam2 else 0

                def _safe_dc_offset(e_raw: torch.Tensor, ref_tensor: torch.Tensor) -> torch.Tensor:
                    """Returns pure per-channel DC mean offset so spatial structure remains strictly on-manifold."""
                    e_dc = e_raw.mean(dim=(3, 4), keepdim=True)
                    ref_sp_std = float(ref_tensor.std(dim=(3, 4)).mean().item())
                    if ref_sp_std > 1e-3:
                        max_dc = 0.75 * max(1e-5, float(ref_tensor.std().item()))
                        e_dc = e_dc.clamp(min=-max_dc, max=max_dc)
                    return e_dc

                if k1 > 0:
                    seam1_src = trimmed_trans_video[:, :, 0:1, :, :] if harm_applied else trans_video[:, :, start_trim - 1:start_trim, :, :]
                    E_seam1 = _safe_dc_offset(seam1_src - chunk_b_video[:, :, -1:, :, :], chunk_b_video)
                    w1 = 0.5 * (1.0 + torch.cos(
                        torch.arange(k1, device=trimmed_trans_video.device, dtype=trimmed_trans_video.dtype) * (math.pi / k1)
                    ))
                    trimmed_trans_video[:, :, :k1, :, :] -= E_seam1 * w1.view(1, 1, k1, 1, 1)

                if k2 > 0:
                    end_idx_t = trans_tokens - end_trim
                    seam2_src = trimmed_trans_video[:, :, -1:, :, :] if harm_applied else trans_video[:, :, end_idx_t:end_idx_t + 1, :, :]
                    E_seam2 = _safe_dc_offset(seam2_src - chunk_a_video[:, :, 0:1, :, :], chunk_a_video)
                    w2 = 0.5 * (1.0 + torch.cos(
                        torch.arange(k2 - 1, -1, -1, device=trimmed_trans_video.device, dtype=trimmed_trans_video.dtype) * (math.pi / k2)
                    ))
                    trimmed_trans_video[:, :, t_trim - k2:t_trim, :, :] -= E_seam2 * w2.view(1, 1, k2, 1, 1)

            if trans_audio_lat is not None:
                a_start = int(round(minimax_temporal_to_frames(start_trim) * MINIMAX_FRAME_RESCALE))
                a_end = int(round(minimax_temporal_to_frames(end_trim) * MINIMAX_FRAME_RESCALE))
                trimmed_trans_audio_lat = trans_audio_lat[..., a_start:trans_audio_lat.shape[-1] - a_end] if trans_audio_lat.shape[-1] > (a_start + a_end) else None
            else:
                trimmed_trans_audio_lat = None
        else:
            trimmed_trans_video = trans_video.clone()
            if harmonize_manifold and trimmed_trans_video.shape[2] > 0:
                trimmed_trans_video = harmonize_transition_manifold(trimmed_trans_video, chunk_b_video, chunk_a_video)
            trimmed_trans_audio_lat = trans_audio_lat

        trimmed_tokens = trimmed_trans_video.shape[2]
        b_tokens = chunk_b_video.shape[2]
        a_tokens = chunk_a_video.shape[2]

        # 4. Deduplicate 2-token VAE extension from Chunk A if present:
        # PreLooperLatent extends Chunk A by 2 tokens so its isolated length is congruent to (5k + 2),
        # ensuring pad_tokens == 0 when Chunk A is decoded individually by VAEDecode.
        # Upon loop assembly in PostLooperLatent, these 2 overlapping tokens are deduplicated
        # to ensure seamless 1:1 bit-exact reconstruction of the continuous original video.
        dedup_audio_tokens = int(round(minimax_temporal_to_frames(MINIMAX_VIDEO_TAIL) * MINIMAX_FRAME_RESCALE))
        if a_tokens >= 4 and b_tokens >= 4:
            def _is_tail_head_match(tail_t: torch.Tensor, head_t: torch.Tensor) -> bool:
                if torch.allclose(tail_t, head_t, atol=1e-2, rtol=1e-2):
                    return True
                # Only use cosine + relative magnitude match on non-constant real video latents (guards against constant 1.0 vs 2.0)
                if float(tail_t.std().item()) > 1e-3 and float(head_t.std().item()) > 1e-3:
                    t_flat = tail_t.float().reshape(-1)
                    h_flat = head_t.float().reshape(-1)
                    denom = float(t_flat.norm().item() * h_flat.norm().item())
                    if denom > 1e-6:
                        cos_sim = float(torch.dot(t_flat, h_flat).item()) / denom
                        rel_err = float((t_flat - h_flat).abs().mean().item()) / max(1e-5, float(h_flat.abs().mean().item()))
                        if cos_sim > 0.995 and rel_err <= 0.05:
                            return True
                return False

            if _is_tail_head_match(chunk_a_video[:, :, -2:], chunk_b_video[:, :, :2]):
                print(f"[LooperMinimaxH3] Deduplicating 2-token VAE extension from Chunk A ({a_tokens}t -> {a_tokens - 2}t) for seamless seam assembly.")
                chunk_a_video = chunk_a_video[:, :, :-2]
                a_tokens = chunk_a_video.shape[2]
                if chunk_a_audio_lat is not None and chunk_a_audio_lat.shape[-1] > dedup_audio_tokens:
                    chunk_a_audio_lat = chunk_a_audio_lat[..., :-dedup_audio_tokens]
            elif _is_tail_head_match(chunk_b_video[:, :, -2:], chunk_a_video[:, :, :2]):
                print(f"[LooperMinimaxH3] Detected inverted chunk connection. Swapping Chunk A and Chunk B and deduplicating 2 tokens...")
                chunk_a_video, chunk_b_video = chunk_b_video[:, :, :-2], chunk_a_video
                a_tokens = chunk_a_video.shape[2]
                b_tokens = chunk_b_video.shape[2]
                if chunk_b_audio_lat is not None and chunk_b_audio_lat.shape[-1] > dedup_audio_tokens:
                    chunk_a_audio_lat, chunk_b_audio_lat = chunk_b_audio_lat[..., :-dedup_audio_tokens], chunk_a_audio_lat

        # 5. Concatenate video latents cleanly in circular loop order:
        # Default is "B -> Trans -> A (Recommended)":
        # [chunk_b] -> [trimmed_trans] -> [chunk_a]
        # Preserves 100% bit-exact original video continuity across the loop boundary (chunk_a -> chunk_b).
        if "A -> B -> Trans" in loop_order:
            joined_video = torch.cat([chunk_a_video, chunk_b_video, trimmed_trans_video], dim=2)
        else:
            joined_video = torch.cat([chunk_b_video, trimmed_trans_video, chunk_a_video], dim=2)

        # 6. Ensure native MiniMax H3 5k + 2 token length for downstream Latent Upscalers / 2nd-pass DiT / VAEDecode:
        # Every valid MiniMax H3 loop with B=(5m+2), Trans=(5p+2), guide=(5g+2), A=(5n) sums to 5K (missing the 2-token tail).
        # Appending the 2 periodic wrap tokens (`joined_video[:, :, :2]`) produces exact 5K + 2 with zero padding artifacts.
        appended_tail_tokens = 0
        if (ensure_5k2_tail and circular_pad_clips == 0
                and (b_tokens % MINIMAX_CLIP_LATENTS == MINIMAX_VIDEO_TAIL)
                and (trans_tokens % MINIMAX_CLIP_LATENTS == MINIMAX_VIDEO_TAIL)
                and (joined_video.shape[2] % MINIMAX_CLIP_LATENTS == 0)
                and joined_video.shape[2] >= MINIMAX_CLIP_LATENTS):
            joined_video = torch.cat([joined_video, joined_video[:, :, :MINIMAX_VIDEO_TAIL]], dim=2)
            appended_tail_tokens = MINIMAX_VIDEO_TAIL
            print(f"[LooperMinimaxH3] Appended 2-token MiniMax H3 periodic tail (+5f wrap) -> {joined_video.shape[2]}t (5k+2 upscale-ready).")

        # 7. Optional Circular Latent Padding (inspired by MiniMaxH3LoopDecode):
        # Wraps `circular_pad_clips` (5 tokens = 17f per clip) on both sides so downstream VAEDecode
        # never starts or ends inside the active loop.
        if circular_pad_clips > 0 and joined_video.shape[2] >= MINIMAX_CLIP_LATENTS:
            pv = circular_pad_clips * MINIMAX_CLIP_LATENTS
            joined_video = wrap_pad_periodic(joined_video, pv, pv + MINIMAX_VIDEO_TAIL, dim=2).contiguous()

        total_tokens = joined_video.shape[2]
        total_length_frames = minimax_temporal_to_frames(total_tokens)

        # 8. Concatenate audio latents if present in NestedTensor and synchronize length to joined_video
        joined_audio_lat = None
        if chunk_b_audio_lat is not None and chunk_a_audio_lat is not None:
            if "A -> B -> Trans" in loop_order:
                audios_to_join = [chunk_a_audio_lat, chunk_b_audio_lat]
                if trimmed_trans_audio_lat is not None:
                    audios_to_join.append(trimmed_trans_audio_lat)
            else:
                audios_to_join = [chunk_b_audio_lat]
                if trimmed_trans_audio_lat is not None:
                    audios_to_join.append(trimmed_trans_audio_lat)
                audios_to_join.append(chunk_a_audio_lat)
            try:
                joined_audio_lat = torch.cat(audios_to_join, dim=-1)
                if appended_tail_tokens > 0 and joined_audio_lat.shape[-1] >= dedup_audio_tokens:
                    joined_audio_lat = torch.cat([joined_audio_lat, joined_audio_lat[..., :dedup_audio_tokens]], dim=-1)
                expected_audio_t = int(round(total_length_frames * MINIMAX_FRAME_RESCALE))
                if expected_audio_t > 0 and joined_audio_lat.shape[-1] > 0:
                    cur_a = joined_audio_lat.shape[-1]
                    if cur_a > expected_audio_t:
                        joined_audio_lat = joined_audio_lat[..., :expected_audio_t].contiguous()
                    elif cur_a < expected_audio_t:
                        pad_a = expected_audio_t - cur_a
                        joined_audio_lat = torch.cat(
                            [joined_audio_lat, joined_audio_lat[..., -1:].repeat(*([1] * (joined_audio_lat.ndim - 1)), pad_a)],
                            dim=-1
                        ).contiguous()
            except Exception as e:
                print(f"[LooperMinimaxH3] Note: audio latent concatenation skipped ({e})")

        out_latent = create_latent_dict(joined_video, joined_audio_lat)
        if isinstance(out_latent, dict):
            if "A -> B -> Trans" in loop_order:
                seam1_f = minimax_temporal_to_frames(a_tokens + b_tokens)
                seam2_f = minimax_temporal_to_frames(a_tokens + b_tokens + trimmed_tokens)
            else:
                seam1_f = minimax_temporal_to_frames(b_tokens)
                seam2_f = minimax_temporal_to_frames(b_tokens + trimmed_tokens)
            out_latent["looper_seam_frames"] = (seam1_f, seam2_f)

        # 7. Process external Audio Waveforms with seamless crossfades
        out_audio = {"waveform": torch.zeros((1, 2, 0), dtype=torch.float32), "sample_rate": 44100}

        has_a = chunk_audio_a is not None and "waveform" in chunk_audio_a and chunk_audio_a["waveform"].shape[-1] > 0
        has_b = chunk_audio_b is not None and "waveform" in chunk_audio_b and chunk_audio_b["waveform"].shape[-1] > 0
        has_trans = trans_audio is not None and "waveform" in trans_audio and trans_audio["waveform"].shape[-1] > 0

        # Auto-correction for swapped audio tracks based on chunk lengths
        if has_a and has_b:
            sr_test = chunk_audio_a["sample_rate"]
            expected_a_samples = int(round(minimax_temporal_to_frames(a_tokens) * sr_test / fps))
            expected_b_samples = int(round(minimax_temporal_to_frames(b_tokens) * sr_test / fps))
            actual_a_samples = chunk_audio_a["waveform"].shape[-1]
            actual_b_samples = chunk_audio_b["waveform"].shape[-1]

            if abs(actual_a_samples - expected_b_samples) < abs(actual_a_samples - expected_a_samples) and \
               abs(actual_b_samples - expected_a_samples) < abs(actual_b_samples - expected_b_samples):
                print("[LooperMinimaxH3] Detected swapped audio inputs. Auto-correcting chunk_audio_a and chunk_audio_b.")
                chunk_audio_a, chunk_audio_b = chunk_audio_b, chunk_audio_a

        if has_a or has_b or has_trans:
            trimmed_trans_audio = None
            if has_trans:
                sr = trans_audio["sample_rate"]
                w = trans_audio["waveform"]
                trans_total_samples = w.shape[-1]
                overlap_start_samples = int(round(overlap_frames * sr / fps))
                overlap_end_samples = int(round(minimax_temporal_to_frames(end_trim) * sr / fps))
                if trans_total_samples > (overlap_start_samples + overlap_end_samples):
                    trimmed_trans_audio = {
                        "waveform": w[..., overlap_start_samples : trans_total_samples - overlap_end_samples],
                        "sample_rate": sr
                    }
                else:
                    trimmed_trans_audio = trans_audio

            audio_segments = []
            if "A -> B -> Trans" in loop_order:
                if has_a:
                    audio_segments.append(chunk_audio_a)
                if has_b:
                    audio_segments.append(chunk_audio_b)
                if trimmed_trans_audio is not None:
                    audio_segments.append(trimmed_trans_audio)
            else:
                if has_b:
                    audio_segments.append(chunk_audio_b)
                if trimmed_trans_audio is not None:
                    audio_segments.append(trimmed_trans_audio)
                if has_a:
                    audio_segments.append(chunk_audio_a)

            if audio_segments:
                out_audio = concat_audio(audio_segments, crossfade_sec=0.04)

        elapsed = time.perf_counter() - t_start

        # Detailed metrics summary
        print("-" * 65)
        print(f"[LooperMinimaxH3] >>> POSTPROCESS LATENT SUMMARY:")
        print(f"[LooperMinimaxH3]  - Loop Order: {loop_order}")
        if "A -> B -> Trans" in loop_order:
            print(f"[LooperMinimaxH3]  - Sequence: Chunk A ({a_tokens}t) -> Chunk B ({b_tokens}t) -> Trans ({trimmed_tokens}t)")
        else:
            print(f"[LooperMinimaxH3]  - Sequence: Chunk B ({b_tokens}t) -> Trans ({trimmed_tokens}t) -> Chunk A ({a_tokens}t)")
        print(f"[LooperMinimaxH3]  - Guide Overlap Trimmed: {start_trim} tokens start (~{overlap_frames}f), {end_trim} tokens end (~{minimax_temporal_to_frames(end_trim)}f)")
        print(f"[LooperMinimaxH3]  - Assembled Loop Latent: {total_tokens} tokens (~{total_length_frames} frames) in {elapsed:.4f}s")
        if total_tokens % MINIMAX_CLIP_LATENTS == 0 and circular_pad_clips == 0:
            print("[LooperMinimaxH3]  - Tip: Decode with 'Loop VAE Decode (MiniMax H3)' instead of standard VAEDecode (standard VAEDecode pads 2 duplicate tokens = 4 repeated end frames on 5K+0 loops).")
        print("=" * 65 + "\n")

        return (
            out_latent,
            out_audio,
            total_length_frames
        )


class LoopVAEDecodeMinimaxNode:
    """
    Circular VAE Decoder for MiniMax H3 loops (LoopVAEDecodeMinimax).
    Wraps periodic 17-frame clips before the start and after the end (+2-token VIDEO_TAIL) so
    MiniMaxH3VideoVAE executes with pad_tokens == 0 (eliminating the repeated-token freeze at the
    last frame of 5K+0 loop latents and causal cold-start flash at frame 0), then crops to the
    exact seamless loop frame count with zero duplicated frames.
    """
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "latent": ("LATENT", {"tooltip": "Assembled loop latent from Post Looper Latent (or after Latent Upscaler / 2nd-pass sampler)"}),
                "vae": ("VAE", {"tooltip": "MiniMax H3 Video VAE"}),
            },
            "optional": {
                "audio_vae": ("VAE", {"tooltip": "Optional MiniMax H3 Audio VAE for circular audio latent decoding"}),
                "pad_clips": ("INT", {"default": 1, "min": 0, "max": 2, "step": 1, "tooltip": "Circular 17-frame clips wrapped around both ends during VAE decode (1 = recommended: zero repeated-frame tail freeze and zero cold-start flash)"}),
                "dedup_seam_frames": ("BOOLEAN", {"default": True, "tooltip": "Automatically detect and drop stalled/duplicated frames at Seam 1 (end of Chunk B), Seam 2 (start of Chunk A), or loop wrap-around using exposure-invariant structural motion"}),
                "seam_trim_frames": ("INT", {"default": 0, "min": 0, "max": 4, "step": 1, "tooltip": "Optional deterministic frame trim at both Seam 1 and Seam 2 (0 = auto-detect only, 1 = always trim 1 frame at end of B / start of A transition boundaries)"}),
            }
        }

    RETURN_TYPES = ("IMAGE", "AUDIO", "INT")
    RETURN_NAMES = ("image", "audio", "length")
    FUNCTION = "process"
    CATEGORY = "LooperMinimaxH3"

    def process(self, latent: dict, vae, audio_vae=None, pad_clips: int = 1,
                dedup_seam_frames: bool = True, seam_trim_frames: int = 0):
        t_start = time.perf_counter()
        images, decoded_audio = circular_vae_decode_minimax(
            latent_dict=latent,
            vae=vae,
            audio_vae=audio_vae,
            pad_clips=int(pad_clips)
        )
        if (dedup_seam_frames or int(seam_trim_frames) > 0) and isinstance(images, torch.Tensor) and images.ndim == 4:
            seam_hint = latent.get("looper_seam_frames") if isinstance(latent, dict) else None
            images, _ = deduplicate_seam_frames(
                images,
                seam_indices=seam_hint,
                seam_trim_frames=int(seam_trim_frames)
            )
        out_audio = decoded_audio if decoded_audio is not None else {
            "waveform": torch.zeros((1, 2, 0), dtype=torch.float32),
            "sample_rate": 44100
        }
        frame_count = int(images.shape[0]) if isinstance(images, torch.Tensor) and images.ndim >= 4 else 0
        elapsed = time.perf_counter() - t_start
        print(f"[LooperMinimaxH3] LoopVAEDecode circular decode complete: {frame_count} seamless frames (pad_clips={pad_clips}, dedup={dedup_seam_frames}, trim={seam_trim_frames}) in {elapsed:.2f}s")
        return (images, out_audio, frame_count)
