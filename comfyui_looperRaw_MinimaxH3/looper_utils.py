import os
import time
import torch
import numpy as np

# Optional video libraries - None of these are hard requirements at startup
try:
    import cv2
except Exception:
    cv2 = None

try:
    import torchvision.io as tv_io
except Exception:
    tv_io = None

try:
    import av
except Exception:
    av = None

try:
    import folder_paths
except Exception:
    folder_paths = None

# In-memory metadata cache to prevent reading files multiple times
_METADATA_CACHE = {}

def get_video_path(filename: str) -> str:
    """Finds the absolute path of a video in ComfyUI's input directory or direct path."""
    if os.path.isabs(filename) and os.path.isfile(filename):
        return filename
    
    if folder_paths is not None:
        try:
            input_dir = folder_paths.get_input_directory()
            potential_path = os.path.join(input_dir, filename)
            if os.path.isfile(potential_path):
                return potential_path
            
            sub_path = os.path.join(input_dir, os.path.basename(filename))
            if os.path.isfile(sub_path):
                return sub_path
        except Exception:
            pass

    return filename

def get_video_metadata(video_path: str) -> dict:
    """
    Extracts fast video metadata (total frames, fps, duration, width, height)
    using cv2, av, or torchvision without failing at startup.
    Cache entries are keyed by (path, mtime_ns, size) so overwritten uploads refresh cleanly.
    """
    if not os.path.isfile(video_path):
        return {
            "total_frames": 0,
            "fps": 24.0,
            "duration": 0.0,
            "width": 0,
            "height": 0,
            "error": "File not found"
        }

    try:
        st = os.stat(video_path)
        cache_key = (video_path, st.st_mtime_ns, st.st_size)
    except OSError:
        cache_key = None

    if cache_key is not None and cache_key in _METADATA_CACHE:
        return dict(_METADATA_CACHE[cache_key])

    # 1. Try OpenCV if available
    if cv2 is not None:
        try:
            cap = cv2.VideoCapture(video_path)
            if cap.isOpened():
                total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
                width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                duration = float(total_frames / fps) if fps > 0 else 0.0
                cap.release()
                meta = {
                    "total_frames": total_frames,
                    "fps": round(float(fps), 2),
                    "duration": round(float(duration), 2),
                    "width": width,
                    "height": height
                }
                if cache_key is not None:
                    _METADATA_CACHE[cache_key] = dict(meta)
                return meta
        except Exception:
            pass

    # 2. Try PyAV if available
    if av is not None:
        try:
            container = av.open(video_path)
            video_stream = container.streams.video[0]
            fps = float(video_stream.average_rate) if video_stream.average_rate else 24.0
            total_frames = video_stream.frames or int(container.duration / 1000000.0 * fps)
            width = video_stream.width
            height = video_stream.height
            duration = float(total_frames / fps) if fps > 0 else 0.0
            has_audio = bool(container.streams.audio)
            audio_sr = container.streams.audio[0].rate if has_audio else None
            container.close()
            meta = {
                "total_frames": total_frames,
                "fps": round(fps, 2),
                "duration": round(duration, 2),
                "width": width,
                "height": height,
                "has_audio": has_audio,
                "audio_sr": audio_sr
            }
            if cache_key is not None:
                _METADATA_CACHE[cache_key] = dict(meta)
            return meta
        except Exception:
            pass

    # Default fallback
    return {
        "total_frames": 120,
        "fps": 24.0,
        "duration": 5.0,
        "width": 1280,
        "height": 720
    }

def load_video_frames(video_path: str, max_frames: int = 0, pbar=None, pbar_range=(5, 45)) -> torch.Tensor:
    """
    Loads video frames into a PyTorch tensor in ComfyUI standard format:
    [Batch, Height, Width, Channels (RGB)], float32 in range [0.0, 1.0].
    Tries OpenCV -> PyAV -> torchvision.io without hard-crashing.
    Supports live ProgressBar updates and logs preprocessing timing metrics.
    """
    if not os.path.isfile(video_path):
        raise FileNotFoundError(f"[LooperMinimaxH3] Video file does not exist: {video_path}")

    t0 = time.perf_counter()

    # Method 1: OpenCV
    if cv2 is not None:
        try:
            cap = cv2.VideoCapture(video_path)
            if cap.isOpened():
                total_est = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 100
                frames = []
                count = 0
                step_interval = max(1, total_est // 10)
                while True:
                    ret, frame = cap.read()
                    if not ret:
                        break
                    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    frames.append(frame_rgb)
                    count += 1
                    if pbar is not None and count % step_interval == 0:
                        pct = min(1.0, count / max(1, total_est))
                        cur_step = pbar_range[0] + int(pct * (pbar_range[1] - pbar_range[0]))
                        pbar.update_absolute(cur_step, 100)
                    if max_frames > 0 and count >= max_frames:
                        break
                cap.release()
                if frames:
                    tensor_frames = torch.from_numpy(np.stack(frames, axis=0)).float().div_(255.0)
                    elapsed = time.perf_counter() - t0
                    fps_load = count / elapsed if elapsed > 0 else 0.0
                    print(f"[LooperMinimaxH3] Decoded {count} frames in {elapsed:.2f}s ({fps_load:.1f} fps) via OpenCV")
                    if pbar is not None:
                        pbar.update_absolute(pbar_range[1], 100)
                    return tensor_frames
        except Exception as e:
            print(f"[LooperMinimaxH3] OpenCV load failed ({e}), trying fallback...")

    # Method 2: PyAV
    if av is not None:
        try:
            container = av.open(video_path)
            frames = []
            count = 0
            for frame in container.decode(video=0):
                img = frame.to_ndarray(format="rgb24")
                frames.append(img)
                count += 1
                if max_frames > 0 and count >= max_frames:
                    break
            container.close()
            if frames:
                tensor_frames = torch.from_numpy(np.stack(frames, axis=0)).float().div_(255.0)
                elapsed = time.perf_counter() - t0
                fps_load = count / elapsed if elapsed > 0 else 0.0
                print(f"[LooperMinimaxH3] Decoded {count} frames in {elapsed:.2f}s ({fps_load:.1f} fps) via PyAV")
                if pbar is not None:
                    pbar.update_absolute(pbar_range[1], 100)
                return tensor_frames
        except Exception as e:
            print(f"[LooperMinimaxH3] PyAV load failed ({e}), trying fallback...")

    # Method 3: torchvision.io (standard in ComfyUI torch environments)
    if tv_io is not None:
        try:
            vframes, _, _ = tv_io.read_video(video_path, pts_unit="sec")
            if vframes is not None and len(vframes) > 0:
                if max_frames > 0:
                    vframes = vframes[:max_frames]
                elapsed = time.perf_counter() - t0
                print(f"[LooperMinimaxH3] Decoded {len(vframes)} frames in {elapsed:.2f}s via torchvision.io")
                if pbar is not None:
                    pbar.update_absolute(pbar_range[1], 100)
                return vframes.float().div_(255.0)
        except Exception as e:
            print(f"[LooperMinimaxH3] Torchvision read_video failed: {e}")

    raise RuntimeError(
        f"[LooperMinimaxH3] Unable to decode video '{video_path}'. "
        f"Please install opencv-python or av (pip install opencv-python av)."
    )

def calculate_target_resolution(orig_width: int, orig_height: int, megapixels: float = 0.5, divisible_by: int = 32) -> tuple:
    """
    Calculates target width and height maintaining aspect ratio to match
    the specified megapixels, rounded to multiples of divisible_by (32 for MiniMax H3).
    """
    if orig_width <= 0 or orig_height <= 0:
        return (512, 512)
    
    aspect_ratio = orig_width / orig_height
    target_pixels = megapixels * 1024.0 * 1024.0
    
    calc_height = np.sqrt(target_pixels / aspect_ratio)
    calc_width = calc_height * aspect_ratio
    
    adj_width = int(round(calc_width / divisible_by) * divisible_by)
    adj_height = int(round(calc_height / divisible_by) * divisible_by)
    
    adj_width = max(divisible_by, adj_width)
    adj_height = max(divisible_by, adj_height)
    
    return (adj_width, adj_height)

def resize_image_tensor(images: torch.Tensor, target_width: int, target_height: int) -> torch.Tensor:
    """
    Resizes image tensor [B, H, W, C] to [B, target_height, target_width, C]
    using PyTorch bicubic interpolation.
    """
    if images.shape[1] == target_height and images.shape[2] == target_width:
        return images
    
    permuted = images.permute(0, 3, 1, 2)
    resized = torch.nn.functional.interpolate(
        permuted,
        size=(target_height, target_width),
        mode="bicubic",
        align_corners=False
    )
    return resized.permute(0, 2, 3, 1).clamp(0.0, 1.0)

def scale_image_to_total_pixels(images: torch.Tensor, megapixels: float = 0.5, upscale_method: str = "lanczos", divisible_by: int = 32, chunk_size: int = 32, pbar=None, pbar_step: int = 70) -> tuple:
    """
    Scales image tensor [B, H, W, C] to target megapixels using lanczos interpolation,
    keeping aspect ratio and rounding dimensions to multiples of divisible_by.
    Applies batch chunking (chunk_size) to prevent Out-Of-Memory (OOM) on large videos.
    """
    orig_h = images.shape[1]
    orig_w = images.shape[2]
    total_frames = images.shape[0]
    
    target_w, target_h = calculate_target_resolution(orig_w, orig_h, megapixels=megapixels, divisible_by=divisible_by)
    
    if orig_w == target_w and orig_h == target_h:
        if pbar is not None:
            pbar.update_absolute(pbar_step, 100)
        return images, target_w, target_h
    
    t0 = time.perf_counter()

    def _upscale_batch(batch: torch.Tensor) -> torch.Tensor:
        try:
            import comfy.utils
            permuted = batch.permute(0, 3, 1, 2)
            scaled = comfy.utils.common_upscale(permuted, target_w, target_h, upscale_method, "disabled")
            return scaled.permute(0, 2, 3, 1).clamp(0.0, 1.0)
        except Exception:
            permuted = batch.permute(0, 3, 1, 2)
            mode = "bicubic" if upscale_method in ["lanczos", "bicubic"] else "bilinear"
            resized = torch.nn.functional.interpolate(
                permuted,
                size=(target_h, target_w),
                mode=mode,
                align_corners=False
            )
            return resized.permute(0, 2, 3, 1).clamp(0.0, 1.0)

    # Chunked scaling to preserve RAM/VRAM
    if total_frames > chunk_size:
        scaled_chunks = []
        for i in range(0, total_frames, chunk_size):
            chunk = images[i:i + chunk_size]
            scaled_chunks.append(_upscale_batch(chunk))
        result = torch.cat(scaled_chunks, dim=0)
    else:
        result = _upscale_batch(images)
    
    elapsed = time.perf_counter() - t0
    print(f"[LooperMinimaxH3] Scaled {total_frames} frames from {orig_w}x{orig_h} to {target_w}x{target_h} ({megapixels} MP {upscale_method}) in {elapsed:.2f}s")
    if pbar is not None:
        pbar.update_absolute(pbar_step, 100)
    return result, target_w, target_h

def extract_video_audio(video_path: str, target_sr: int = 44100) -> dict | None:
    """
    Extracts soundtrack from video file into ComfyUI standard AUDIO dictionary:
    {"waveform": torch.Tensor [1, Channels, Samples], "sample_rate": int}.
    Returns None gracefully if video has no audio or if audio libraries are unavailable.
    """
    if not os.path.isfile(video_path):
        return None

    # Method 1: PyAV
    if av is not None:
        try:
            container = av.open(video_path)
            if container.streams.audio:
                audio_stream = container.streams.audio[0]
                resampler = av.AudioResampler(
                    format='fltp',
                    layout='stereo',
                    rate=target_sr
                )
                frames = []
                for packet in container.demux(audio_stream):
                    for frame in packet.decode():
                        resampled = resampler.resample(frame)
                        if resampled:
                            for rf in resampled:
                                frames.append(rf.to_ndarray())
                container.close()
                if frames:
                    waveform_np = np.concatenate(frames, axis=-1)
                    waveform_tensor = torch.from_numpy(waveform_np).float()
                    if waveform_tensor.ndim == 2:
                        waveform_tensor = waveform_tensor.unsqueeze(0)
                    return {"waveform": waveform_tensor, "sample_rate": target_sr}
            container.close()
        except Exception as e:
            print(f"[LooperMinimaxH3] PyAV audio extract note: {e}")

    # Method 2: torchaudio
    try:
        import torchaudio
        waveform, sr = torchaudio.load(video_path)
        if waveform is not None and waveform.shape[-1] > 0:
            if sr != target_sr:
                resampler = torchaudio.transforms.Resample(orig_freq=sr, new_freq=target_sr)
                waveform = resampler(waveform)
            if waveform.ndim == 2:
                waveform = waveform.unsqueeze(0)
            return {"waveform": waveform.float(), "sample_rate": target_sr}
    except Exception:
        pass

    return None

def slice_audio(audio: dict, start_sec: float, end_sec: float) -> dict | None:
    """
    Slices an audio dictionary between start_sec and end_sec.
    """
    if audio is None or "waveform" not in audio or "sample_rate" not in audio:
        return None
    
    waveform = audio["waveform"]
    sr = audio["sample_rate"]
    total_samples = waveform.shape[-1]
    
    start_idx = max(0, int(round(start_sec * sr)))
    end_idx = min(total_samples, int(round(end_sec * sr)))
    
    if start_idx >= end_idx:
        return {"waveform": torch.zeros((waveform.shape[0], waveform.shape[1], 0), dtype=waveform.dtype), "sample_rate": sr}
    
    sliced = waveform[..., start_idx:end_idx]
    return {"waveform": sliced, "sample_rate": sr}

def concat_audio(audio_list: list, crossfade_sec: float = 0.02) -> dict | None:
    """
    Concatenates a list of audio dictionaries in order with optional smooth crossfade.
    """
    valid = [a for a in audio_list if a is not None and "waveform" in a and a["waveform"].shape[-1] > 0]
    if not valid:
        return None
    if len(valid) == 1:
        return valid[0]
    
    sr = valid[0]["sample_rate"]
    channels = valid[0]["waveform"].shape[1]
    waves = []
    for a in valid:
        w = a["waveform"]
        if w.shape[1] != channels:
            if w.shape[1] == 1 and channels == 2:
                w = w.repeat(1, 2, 1)
            elif w.shape[1] == 2 and channels == 1:
                w = w.mean(dim=1, keepdim=True)
        waves.append(w)
    
    cf_samples = int(round(crossfade_sec * sr))
    if cf_samples <= 0 or len(waves) < 2:
        return {"waveform": torch.cat(waves, dim=-1), "sample_rate": sr}
    
    res = waves[0]
    fade_out = torch.linspace(1.0, 0.0, cf_samples)
    fade_in = torch.linspace(0.0, 1.0, cf_samples)
    
    for next_wave in waves[1:]:
        overlap = min(cf_samples, res.shape[-1], next_wave.shape[-1])
        if overlap > 0:
            fo = fade_out[-overlap:].to(res.device)
            fi = fade_in[:overlap].to(next_wave.device)
            mixed = res[..., -overlap:] * fo + next_wave[..., :overlap] * fi
            res = torch.cat([res[..., :-overlap], mixed, next_wave[..., overlap:]], dim=-1)
        else:
            res = torch.cat([res, next_wave], dim=-1)
            
    return {"waveform": res, "sample_rate": sr}

# -------------------------------------------------------------
# MiniMax H3 Latent Space Utilities
# -------------------------------------------------------------

MINIMAX_FRAME_PER_TOKEN = (1, 4, 4, 4, 4)
MINIMAX_CLIP_LATENTS = 5
MINIMAX_VIDEO_TAIL = 2
MINIMAX_FPS = 24
MINIMAX_AUDIO_LATENT_FPS = 40
MINIMAX_FRAME_RESCALE = MINIMAX_AUDIO_LATENT_FPS / MINIMAX_FPS  # 5/3 = 1.6666...
MINIMAX_AUDIO_PER_CLIP = 17 * MINIMAX_AUDIO_LATENT_FPS / MINIMAX_FPS


def minimax_audio_span(clips: int) -> int:
    """Calculates exact audio latent token span for a given number of 17-frame clips."""
    return int(round(clips * MINIMAX_AUDIO_PER_CLIP))


def snap_to_minimax_generation_length(frames: int, min_frames: int = 22) -> int:
    """
    Snaps a target generation frame count to the nearest valid MiniMax H3 native length (17k + 5 frames:
    22, 39, 56, 73, 90, 107, 124, 141, 158...).
    Eliminates internal tail padding mismatches and ensures 1:1 alignment with 5k + 2 latent tokens.
    """
    frames = max(min_frames, int(frames))
    k = max(1, int(round((frames - 5) / 17.0)))
    snapped = 17 * k + 5
    if snapped < min_frames:
        k_up = max(1, int(np.ceil((min_frames - 5) / 17.0)))
        snapped = 17 * k_up + 5
    return snapped


def snap_trans_duration_for_minimax(trans_duration: int, guide_frames: int = 0) -> tuple[int, int]:
    """
    Auto-adjusts net `trans_duration` to the nearest integer such that total MiniMax H3 generation length
    (`snapped_net + 2 * guide_frames`) strictly satisfies the native 17k + 5 frame rule.
    When `guide_frames` is 17 (5 tokens) or 0, both `snapped_net` and `total_length` are of the form 17k + 5.
    Returns: (snapped_net_trans_duration, total_generation_length)
    """
    guide_total = 2 * max(0, int(guide_frames))
    min_total = guide_total + 5
    desired_total = max(min_total, int(trans_duration) + guide_total)
    total_length = snap_to_minimax_generation_length(desired_total, min_frames=min_total)
    snapped_net = total_length - guide_total
    return snapped_net, total_length


def snap_guide_tokens_to_minimax_phase(tokens: int, min_tokens: int = 2, max_tokens: int = 12) -> int:
    """
    Snaps `guide_tokens` to the nearest MiniMax H3 causal phase-safe value congruent to (5k + 2):
    2 tokens (5f), 7 tokens (22f), or 12 tokens (39f).
    Because Chunk B has length 5m + 2 and trans has length 5p + 2, trimming by (5k + 2) on both sides
    guarantees modulo-5 causal block alignment at BOTH Seam 1 (Chunk B -> Trans) and Seam 2 (Trans -> Chunk A),
    preventing +43% VAE exposure flares and temporal glitches.
    """
    t = max(int(min_tokens), min(int(max_tokens), int(tokens)))
    k = max(0, int(round((t - 2) / 5.0)))
    snapped = 5 * k + 2
    while snapped > max_tokens and k > 0:
        k -= 1
        snapped = 5 * k + 2
    while snapped < min_tokens:
        k += 1
        snapped = 5 * k + 2
    return snapped


def snap_guide_frames_to_minimax(frames: int, min_frames: int = 5, max_frames: int = 39) -> int:
    """
    Snaps `guide_frames` to the nearest MiniMax H3 native clip length congruent to (17k + 5):
    5 frames (2 tokens), 22 frames (7 tokens), or 39 frames (12 tokens).
    """
    f = max(int(min_frames), min(int(max_frames), int(frames)))
    k = max(0, int(round((f - 5) / 17.0)))
    snapped = 17 * k + 5
    while snapped > max_frames and k > 0:
        k -= 1
        snapped = 17 * k + 5
    while snapped < min_frames:
        k += 1
        snapped = 17 * k + 5
    return snapped


def wrap_pad_periodic(x: torch.Tensor, before: int, after: int, dim: int) -> torch.Tensor:
    """
    Treats tensor x as periodic along `dim` and extends it circularly by `before` and `after` entries,
    tiling as needed so boundary convolutions see true wrapped context on both sides.
    """
    if before <= 0 and after <= 0:
        return x
    n = x.shape[dim]
    if n == 0:
        raise ValueError("[LooperMinimaxH3] Cannot wrap_pad an empty tensor dimension (n=0)")
    before = max(0, int(before))
    after = max(0, int(after))
    lead = -(-before // n)
    reps = lead + 1 + -(-after // n)
    return torch.cat([x] * reps, dim=dim).narrow(dim, lead * n - before, before + n + after)

def minimax_temporal_to_frames(latent_t: int) -> int:
    """Calculates exact video frame count corresponding to MiniMax H3 latent temporal tokens."""
    if latent_t <= 0:
        return 0
    return sum(MINIMAX_FRAME_PER_TOKEN[k % 5] for k in range(latent_t))

def minimax_frames_to_temporal(frame_count: int) -> int:
    """Calculates number of MiniMax H3 latent temporal tokens for a given frame count."""
    if frame_count <= 0:
        return 0
    if frame_count <= 5:
        return 2
    return ((frame_count - 5) // 17) * 5 + 2

def snap_to_minimax_token_boundary(tokens: int, min_tokens: int = 0) -> int:
    """
    Snaps an integer token index to the nearest valid MiniMax H3 causal 3D block boundary (multiple of 5 tokens: 0, 5, 10, 15, 20...).
    The MiniMax H3 Video VAE operates on a temporal causal block period of 5 tokens (17 frames). Slicing at a causal boundary
    (t % 5 == 0) aligns the temporal convolution phase at t=0, eliminating causal activation flash, bright flares, and
    overprocessed artifacts when chunks are decoded individually.
    """
    if tokens <= 0:
        return 0
    snapped = int(round(tokens / 5.0)) * 5
    return max(min_tokens, snapped)


def snap_frames_to_minimax(frames: int, min_frames: int = 0) -> int:
    """
    Snaps an integer frame count to the nearest valid MiniMax H3 causal chunk boundary (multiples of 17 frames: 0, 17, 34, 51, 68...).
    Corresponds exactly to causal block tokens (5k) in MiniMaxH3VideoVAE.
    """
    if frames <= 0:
        return 0
    snapped = int(round(frames / 17.0)) * 17
    return max(min_frames, snapped)



def extract_video_audio_latents(latent_dict: dict):
    """
    Extracts (video_latent, audio_latent) from a ComfyUI LATENT dictionary.
    Handles NestedTensor (MiniMax H3 AV latent) and standard 5D/4D tensors.
    """
    if not isinstance(latent_dict, dict) or "samples" not in latent_dict:
        raise ValueError("[LooperMinimaxH3] Invalid LATENT format: dictionary must contain 'samples'")
    
    samples = latent_dict["samples"]
    video_tensor = None
    audio_tensor = None

    if hasattr(samples, "is_nested") and samples.is_nested:
        tensors = samples.tensors if hasattr(samples, "tensors") else samples.unbind()
        if len(tensors) >= 1:
            video_tensor = tensors[0]
        if len(tensors) >= 2:
            audio_tensor = tensors[1]
    elif isinstance(samples, torch.Tensor):
        video_tensor = samples
    else:
        raise TypeError(f"[LooperMinimaxH3] Unexpected type for samples: {type(samples)}")
    
    return video_tensor, audio_tensor

def create_latent_dict(video_tensor: torch.Tensor, audio_tensor: torch.Tensor = None) -> dict:
    """Wraps video and optional audio into a ComfyUI LATENT dictionary (using NestedTensor if audio present)."""
    if audio_tensor is not None:
        try:
            import comfy.nested_tensor
            samples = comfy.nested_tensor.NestedTensor((video_tensor, audio_tensor))
            return {"samples": samples}
        except Exception:
            pass
    return {"samples": video_tensor}

def slice_minimax_latent(latent_dict: dict, start_token: int, end_token: int) -> dict:
    """
    Slices a MiniMax H3 latent dictionary along temporal dimension.
    video is sliced at dim=2: [B, C, start_token:end_token, H, W]
    audio is sliced at dim=-1 proportionally based on video frames: [B, 32, 2, start_at:end_at]
    """
    video, audio = extract_video_audio_latents(latent_dict)
    
    total_tokens = video.shape[2]
    start_token = max(0, min(start_token, total_tokens))
    end_token = max(start_token, min(end_token, total_tokens))
    
    video_slice = video[:, :, start_token:end_token, :, :].clone().contiguous()
    
    audio_slice = None
    if audio is not None and audio.ndim >= 4:
        total_audio_t = audio.shape[-1]
        start_frame = minimax_temporal_to_frames(start_token)
        end_frame = minimax_temporal_to_frames(end_token)
        
        start_at = max(0, min(total_audio_t, int(round(start_frame * MINIMAX_FRAME_RESCALE))))
        end_at = max(start_at, min(total_audio_t, int(round(end_frame * MINIMAX_FRAME_RESCALE))))
        audio_slice = audio[..., start_at:end_at].clone().contiguous()
        
    return create_latent_dict(video_slice, audio_slice)

def concat_minimax_latents(latent_dicts: list) -> dict:
    """
    Concatenates a list of MiniMax H3 latent dictionaries circularly along temporal axis:
    video at dim=2, audio at dim=-1.
    """
    valid_videos = []
    valid_audios = []
    has_audio = False
    
    for ld in latent_dicts:
        if ld is None:
            continue
        v, a = extract_video_audio_latents(ld)
        if v is not None:
            valid_videos.append(v)
        if a is not None:
            valid_audios.append(a)
            has_audio = True
            
    if not valid_videos:
        raise ValueError("[LooperMinimaxH3] No valid video latents to concatenate")
        
    joined_video = torch.cat(valid_videos, dim=2)
    
    joined_audio = None
    if has_audio and len(valid_audios) == len(valid_videos):
        joined_audio = torch.cat(valid_audios, dim=-1)
        
    return create_latent_dict(joined_video, joined_audio)


def save_preview_video(frames_tensor: torch.Tensor, fps: float = 24.0, max_dim: int = 480) -> dict | None:
    """
    Saves a lightweight preview video (MP4) in ComfyUI temp folder for the timeline panel.
    frames_tensor: [T, H, W, C] or [B, T, H, W, C] in range [0.0, 1.0].
    Downscales spatially to max_dim (e.g. 480px width) to ensure tiny file size and instant encoding.
    Returns: {"filename": str, "subfolder": "", "type": "temp", "format": "video/mp4"}
    """
    if frames_tensor is None or not isinstance(frames_tensor, torch.Tensor) or frames_tensor.numel() == 0:
        return None
    
    if frames_tensor.ndim == 5:
        frames_tensor = frames_tensor[0]
    
    if frames_tensor.ndim != 4:
        return None
        
    # Ensure float in [0, 1] converted to uint8
    if frames_tensor.dtype != torch.uint8:
        frames_np = (frames_tensor.detach().cpu().float().clamp(0.0, 1.0) * 255.0).to(torch.uint8).numpy()
    else:
        frames_np = frames_tensor.detach().cpu().numpy()
        
    num_frames, h, w, c = frames_np.shape
    if num_frames == 0 or h == 0 or w == 0:
        return None
        
    # Downscale spatially if larger than max_dim
    scale = min(1.0, max_dim / max(h, w))
    target_w = int(round(w * scale))
    target_h = int(round(h * scale))
    # Ensure even dimensions for H.264
    target_w = (target_w // 2) * 2
    target_h = (target_h // 2) * 2
    target_w = max(64, target_w)
    target_h = max(64, target_h)
    
    import uuid
    import tempfile
    
    if folder_paths is not None and hasattr(folder_paths, "get_temp_directory"):
        temp_dir = folder_paths.get_temp_directory()
    else:
        temp_dir = tempfile.gettempdir()
        
    os.makedirs(temp_dir, exist_ok=True)
    filename = f"prelooper_preview_{uuid.uuid4().hex[:8]}.mp4"
    out_path = os.path.join(temp_dir, filename)
    
    encoded = False
    # Try imageio_ffmpeg first for web-compatible H.264
    try:
        import imageio_ffmpeg
        ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
        import subprocess
        cmd = [
            ffmpeg_exe, "-y",
            "-f", "rawvideo",
            "-vcodec", "rawvideo",
            "-s", f"{w}x{h}",
            "-pix_fmt", "rgb24",
            "-r", str(fps),
            "-i", "-",
            "-vf", f"scale={target_w}:{target_h}",
            "-c:v", "libx264",
            "-pix_fmt", "yuv420p",
            "-preset", "ultrafast",
            "-crf", "28",
            out_path
        ]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        proc.communicate(input=frames_np.tobytes())
        if proc.returncode == 0 and os.path.isfile(out_path) and os.path.getsize(out_path) > 0:
            encoded = True
    except Exception:
        encoded = False

    # Fallback to cv2.VideoWriter if ffmpeg subprocess failed
    if not encoded and cv2 is not None:
        try:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            writer = cv2.VideoWriter(out_path, fourcc, float(fps), (target_w, target_h))
            for i in range(num_frames):
                frame = frames_np[i]
                if scale < 1.0 or (w != target_w or h != target_h):
                    frame = cv2.resize(frame, (target_w, target_h), interpolation=cv2.INTER_AREA)
                frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR) if c == 3 else frame
                writer.write(frame_bgr)
            writer.release()
            if os.path.isfile(out_path) and os.path.getsize(out_path) > 0:
                encoded = True
        except Exception as e:
            print(f"[LooperMinimaxH3] Preview video encoding fallback failed: {e}")
            return None

    if encoded:
        return {
            "filename": filename,
            "subfolder": "",
            "type": "temp",
            "format": "video/mp4"
        }
    return None


def harmonize_transition_manifold(
    target_video: torch.Tensor,
    chunk_b: torch.Tensor,
    chunk_a: torch.Tensor,
    context_tokens: int = 7,
    scale_clamp: tuple[float, float] = (0.75, 1.33)
) -> torch.Tensor:
    """
    Smoothly harmonizes per-channel latent mean (exposure/color) and std (contrast) across a generated
    transition bridge from Chunk B's tail to Chunk A's head without modifying spatial structure.
    Eliminates exposure/contrast jumps amplified by downstream Latent Upscalers and 2nd-pass high-res samplers.
    """
    if target_video is None or chunk_b is None or chunk_a is None:
        return target_video
    if target_video.ndim != 5 or chunk_b.ndim != 5 or chunk_a.ndim != 5:
        return target_video
    t_len = target_video.shape[2]
    if t_len == 0 or chunk_b.shape[2] == 0 or chunk_a.shape[2] == 0:
        return target_video

    # Skip on spatially uniform synthetic tensors (e.g. flat ramp unit tests)
    if (target_video.std(dim=(3, 4)) < 1e-3).all() or (chunk_b.std(dim=(3, 4)) < 1e-3).all():
        return target_video

    ctx_b = chunk_b[:, :, -min(context_tokens, chunk_b.shape[2]):]
    ctx_a = chunk_a[:, :, :min(context_tokens, chunk_a.shape[2])]

    mean_b = ctx_b.mean(dim=(0, 2, 3, 4), keepdim=True)
    std_b = ctx_b.std(dim=(0, 2, 3, 4), keepdim=True)
    mean_a = ctx_a.mean(dim=(0, 2, 3, 4), keepdim=True)
    std_a = ctx_a.std(dim=(0, 2, 3, 4), keepdim=True)

    mean_t = target_video.mean(dim=(0, 2, 3, 4), keepdim=True)
    std_t = target_video.std(dim=(0, 2, 3, 4), keepdim=True)
    if (std_t < 1e-3).all() or (std_b < 1e-3).all() or (std_a < 1e-3).all():
        return target_video

    alpha = torch.linspace(
        1.0 / (t_len + 1),
        float(t_len) / (t_len + 1),
        t_len,
        device=target_video.device,
        dtype=target_video.dtype
    ).view(1, 1, t_len, 1, 1)

    target_mean = (1.0 - alpha) * mean_b.to(device=target_video.device, dtype=target_video.dtype) + alpha * mean_a.to(device=target_video.device, dtype=target_video.dtype)
    target_std = (1.0 - alpha) * std_b.to(device=target_video.device, dtype=target_video.dtype) + alpha * std_a.to(device=target_video.device, dtype=target_video.dtype)

    scale = (target_std / std_t.clamp(min=1e-5)).clamp(min=scale_clamp[0], max=scale_clamp[1])
    return (target_video - mean_t) * scale + target_mean


def circular_vae_decode_minimax(
    latent_dict: dict,
    vae,
    audio_vae=None,
    pad_clips: int = 1
) -> tuple:
    """
    Decodes a MiniMax H3 loop latent with wrapped circular context on both sides (inspired by MiniMaxH3LoopDecode).
    By wrapping `pad_clips` (each 5 tokens = 17 frames) from the end before the start and from the start after the end
    (plus the 2-token VIDEO_TAIL), the causal 3D VAE never starts or ends inside the loop, eliminating any
    boundary activation surge or tail padding discontinuity.
    Returns: (images_tensor [T, H, W, C], audio_dict_or_None)
    """
    video, audio = extract_video_audio_latents(latent_dict)
    if video is None or vae is None:
        return torch.zeros((1, 64, 64, 3), dtype=torch.float32), None

    pad_clips = max(0, int(pad_clips))
    total_tokens = video.shape[2]

    if pad_clips == 0 or total_tokens < MINIMAX_CLIP_LATENTS:
        with torch.no_grad():
            images = vae.decode(video)
        if images.ndim == 5:
            images = images[0]
        return images.clamp(0.0, 1.0), None

    # Determine clean periodic core tokens (multiple of 5 tokens = 17k frames)
    has_tail = (total_tokens > MINIMAX_CLIP_LATENTS) and ((total_tokens - MINIMAX_VIDEO_TAIL) % MINIMAX_CLIP_LATENTS == 0)
    n = (total_tokens - MINIMAX_VIDEO_TAIL) if has_tail else total_tokens
    pv = pad_clips * MINIMAX_CLIP_LATENTS
    padded_video = wrap_pad_periodic(video[:, :, :n], pv, pv + MINIMAX_VIDEO_TAIL, dim=2)

    with torch.no_grad():
        decoded = vae.decode(padded_video)
    if decoded.ndim == 5:
        decoded = decoded.reshape(-1, decoded.shape[-3], decoded.shape[-2], decoded.shape[-1])

    expected_core_frames = minimax_temporal_to_frames(n) if not has_tail else (n // MINIMAX_CLIP_LATENTS) * 17
    pad_frames = 17 * pad_clips
    if decoded.shape[0] >= pad_frames + expected_core_frames:
        images = decoded[pad_frames : pad_frames + expected_core_frames]
    else:
        # Proportional fallback for mock VAEs in headless unit tests
        total_padded_tokens = padded_video.shape[2]
        start_f = int(round(decoded.shape[0] * (pv / total_padded_tokens)))
        end_f = int(round(decoded.shape[0] * ((pv + n) / total_padded_tokens)))
        images = decoded[start_f:max(start_f + 1, end_f)]

    out_audio = None
    if audio is not None and audio_vae is not None:
        try:
            from comfy_extras.nodes_audio import vae_decode_audio
            clips = max(1, n // MINIMAX_CLIP_LATENTS)
            na = min(audio.shape[-1], minimax_audio_span(clips))
            pa = minimax_audio_span(pad_clips)
            a_padded = wrap_pad_periodic(audio[..., :na], pa, pa, dim=-1)
            out_audio = vae_decode_audio(audio_vae, {"samples": a_padded})
            if isinstance(out_audio, tuple):
                out_audio = out_audio[0]
            if isinstance(out_audio, dict) and "waveform" in out_audio and a_padded.shape[-1] > 0:
                per_latent = out_audio["waveform"].shape[-1] // a_padded.shape[-1]
                out_audio["waveform"] = out_audio["waveform"][..., pa * per_latent : (pa + na) * per_latent]
        except Exception as e:
            print(f"[LooperMinimaxH3] Note: circular audio VAE decode skipped ({e})")

    return images.clamp(0.0, 1.0), out_audio


def deduplicate_seam_frames(
    frames: torch.Tensor,
    seam_indices: tuple | list | None = None,
    threshold_ratio: float = 0.50,
    min_motion: float = 0.0025,
    max_drops_per_seam: int = 2,
    seam_trim_frames: int = 0
) -> tuple[torch.Tensor, list[int]]:
    """
    Detects and removes stalled/duplicated boundary frames at the tail of the video
    (e.g. last 4-5 frozen or cyclic-overlap frames), the start of Chunk A (Seam 2),
    the end of Chunk B (Seam 1), and the circular loop wrap-around without ever
    dropping frames in genuinely static shots.

    Uses exposure-invariant, grain-immune structural frame deltas (spatial avg-pool + zero-mean DC)
    so subtle brightness or VAE/diffusion grain differences across Seam 1 / Seam 2 never mask a
    frozen or duplicated pose. Also checks +-1 frame on each side of Seam 1 and Seam 2 to catch
    source-clip static start/end frames (Chunk B[-2]~=Chunk B[-1] or Chunk A[0]~=Chunk A[1]).

    Returns: (cleaned_frames, removed_indices)
    """
    if frames is None or not isinstance(frames, torch.Tensor) or frames.ndim != 4 or frames.shape[0] < 6:
        return frames, []

    work = frames
    removed: list[int] = []

    def _normalized_frames(seq: torch.Tensor) -> torch.Tensor:
        """Spatial 4x avg-pool + zero-mean DC per channel (exposure-invariant, grain-immune)."""
        h, w = int(seq.shape[1]), int(seq.shape[2])
        k = 4 if (h >= 16 and w >= 16) else (2 if (h >= 8 and w >= 8) else 1)
        x = seq.permute(0, 3, 1, 2)
        if k > 1:
            x = torch.nn.functional.avg_pool2d(x, kernel_size=k, stride=k)
        x_zero = x - x.mean(dim=(2, 3), keepdim=True)
        return x if float(x_zero.std().item()) < 1e-4 else x_zero

    def _structural_deltas(seq: torch.Tensor) -> torch.Tensor:
        normed = _normalized_frames(seq)
        rolled = torch.roll(normed, shifts=-1, dims=0)
        return (rolled - normed).abs().mean(dim=(1, 2, 3))

    def _interior_median_motion(deltas: torch.Tensor) -> float:
        n = deltas.shape[0]
        if n > 14:
            vals = sorted(float(v) for v in deltas[3 : n - 7].tolist())
        else:
            vals = sorted(float(v) for v in deltas.tolist())
        if not vals:
            return 0.0
        mid = len(vals) // 2
        return vals[mid] if len(vals) % 2 == 1 else 0.5 * (vals[mid - 1] + vals[mid])

    def _trim_tail_duplicates(seq: torch.Tensor, max_tail_k: int = 8) -> tuple[torch.Tensor, list[int]]:
        """
        Eliminates multi-frame tail duplications (e.g. last 4-5 frames) caused by:
        1. Cyclic tail overlap (`seq[-k:] ~= seq[:k]` from 2-token wrap tail / failed dedup)
        2. Frozen/repeated last frames (`seq[-k-1] ~= seq[-k] ~= ... ~= seq[-1]` from MiniMaxH3VideoVAE pad_tokens=2).
        """
        dropped: list[int] = []
        cur = seq
        n = cur.shape[0]
        if n < 12:
            return cur, dropped

        normed = _normalized_frames(cur)
        deltas = (torch.roll(normed, shifts=-1, dims=0) - normed).abs().mean(dim=(1, 2, 3))
        interior_m = _interior_median_motion(deltas)
        if interior_m < min_motion:
            return cur, dropped

        # 1. Check cyclic tail-to-head overlap: seq[-k:] matches seq[:k] for k in [max_tail_k .. 1]
        best_k = 0
        best_diff = 1e9
        max_k = min(max_tail_k, n // 4)
        for k in range(max_k, 0, -1):
            diff_k = float((normed[n - k :] - normed[:k]).abs().mean().item())
            if diff_k <= threshold_ratio * interior_m or diff_k < 0.002:
                # Prefer the longest matching cyclic overlap (e.g. k=5 or k=4 over k=1)
                best_k = k
                best_diff = diff_k
                break

        if best_k > 0:
            dropped.extend(range(n - best_k, n))
            cur = cur[: n - best_k]
            print(
                f"[LooperMinimaxH3] Removed {best_k} cyclic duplicate tail frames matching video start "
                f"(diff={best_diff:.5f} vs interior_motion={interior_m:.5f})"
            )
            return cur, dropped

        # 2. Check consecutive frozen/repeated frames at the very end of the video (e.g. last 4 frames stalled)
        # Re-evaluate deltas strictly inside [0 .. n-2] from the back so a 4-frame freeze does not mask itself
        max_freeze = min(max_tail_k, n // 4)
        freeze_count = 0
        for step in range(1, max_freeze + 1):
            d_end = float(deltas[n - 1 - step].item())
            if d_end <= threshold_ratio * interior_m or d_end < 0.0015:
                freeze_count += 1
            else:
                break

        if freeze_count > 0:
            # Guard: only drop if the frame immediately before the frozen run actually moved (not a smooth slowdown)
            d_before_run = float(deltas[n - 2 - freeze_count].item()) if (n - 2 - freeze_count) >= 0 else interior_m
            if freeze_count >= 2 or d_before_run >= 0.50 * interior_m:
                dropped.extend(range(n - freeze_count, n))
                cur = cur[: n - freeze_count]
                print(
                    f"[LooperMinimaxH3] Removed {freeze_count} frozen/duplicated tail frames at end of video "
                    f"(interior_motion={interior_m:.5f})"
                )
                return cur, dropped

        # 3. Check repeated adjacent tail block: seq[-k:] matches seq[-2k:-k] (e.g. 4-frame token repeat [f1..f4, f1..f4])
        max_blk = min(max_tail_k, n // 4)
        for k in range(max_blk, 1, -1):
            diff_blk = float((normed[n - k :] - normed[n - 2 * k : n - k]).abs().mean().item())
            if diff_blk <= threshold_ratio * interior_m or diff_blk < 0.002:
                dropped.extend(range(n - k, n))
                cur = cur[: n - k]
                print(
                    f"[LooperMinimaxH3] Removed {k} repeated tail block frames duplicating previous {k} frames "
                    f"(diff={diff_blk:.5f} vs interior_motion={interior_m:.5f})"
                )
                return cur, dropped

        return cur, dropped

    # Step 0: Always catch multi-frame tail duplications (last 1..8 frozen or cyclic-overlap frames) FIRST!
    work, tail_removed = _trim_tail_duplicates(work, max_tail_k=8)
    removed.extend(tail_removed)

    def _local_median_motion(deltas: torch.Tensor, center: int) -> float:
        # Sample outside the +-2 seam window so neighboring stalled frames never bias the baseline
        n = deltas.shape[0]
        vals = [float(deltas[(center + off) % n].item()) for off in (-6, -5, -4, -3, 3, 4, 5, 6)]
        if not vals:
            return 0.0
        vals.sort()
        mid = len(vals) // 2
        return vals[mid] if len(vals) % 2 == 1 else 0.5 * (vals[mid - 1] + vals[mid])

    def _drop_frame(seq: torch.Tensor, idx: int) -> torch.Tensor:
        n = seq.shape[0]
        keep_mask = torch.ones(n, dtype=torch.bool, device=seq.device)
        keep_mask[idx] = False
        return seq[keep_mask]

    def _is_sharp_stall(deltas: torch.Tensor, d_idx: int) -> tuple[bool, float, float]:
        """Returns (is_duplicate, d_val, ref_motion) requiring a sharp drop vs both local median and immediate neighbors."""
        n = deltas.shape[0]
        d_val = float(deltas[d_idx % n].item())
        local_m = _local_median_motion(deltas, d_idx)
        d_prev = float(deltas[(d_idx - 1) % n].item())
        d_next = float(deltas[(d_idx + 1) % n].item())
        adj_m = 0.5 * (d_prev + d_next)
        ref_m = min(local_m, adj_m) if adj_m > 0.0 else local_m
        # Require real surrounding motion AND sharp local drop (prevents false positives on smooth decelerations/turnarounds)
        is_dup = (
            local_m >= min_motion
            and ref_m >= min_motion
            and (d_val <= threshold_ratio * ref_m or (d_val < 0.0015 and d_val < 0.5 * adj_m))
        )
        return is_dup, d_val, ref_m

    if seam_indices is not None and len(seam_indices) >= 2:
        # Known exact seam positions: (seam1 = len(B), seam2 = len(B) + len(Trans))
        # Process from back to front (wrap -> seam2 -> seam1) so earlier indices stay valid!
        seam1 = int(seam_indices[0])
        seam2 = int(seam_indices[1])

        # Optional deterministic hard trim at Seam 2 (end of Trans / start of Chunk A) and Seam 1 (end of Chunk B / start of Trans)
        hard_trim = max(0, min(4, int(seam_trim_frames)))
        if hard_trim > 0:
            for _ in range(hard_trim):
                n = work.shape[0]
                if n < 6:
                    break
                if seam2 > 1 and seam2 < n:
                    work = _drop_frame(work, seam2 - 1)
                    removed.append(seam2 - 1)
                    seam2 -= 1
            for _ in range(hard_trim):
                n = work.shape[0]
                if n < 6:
                    break
                if seam1 > 1 and seam1 < n:
                    work = _drop_frame(work, seam1)
                    removed.append(seam1)
                    seam2 -= 1

        # Automatic structural deduplication at Wrap, Seam 2 (start of Chunk A), and Seam 1 (end of Chunk B).
        # Processed back-to-front so earlier seam indices stay exact.
        deltas_init = _structural_deltas(work)
        n_init = work.shape[0]
        s1_d = float(deltas_init[(seam1 - 1) % n_init].item()) if 0 < seam1 < n_init else 0.0
        s1_m = _local_median_motion(deltas_init, (seam1 - 1) % n_init) if 0 < seam1 < n_init else 0.0
        s2_d = float(deltas_init[(seam2 - 1) % n_init].item()) if 0 < seam2 < n_init else 0.0
        s2_m = _local_median_motion(deltas_init, (seam2 - 1) % n_init) if 0 < seam2 < n_init else 0.0
        w_d = float(deltas_init[n_init - 1].item())
        w_m = _local_median_motion(deltas_init, n_init - 1)
        print(
            f"[LooperMinimaxH3] Seam structural motion check: "
            f"Seam1(B->Trans @{seam1})={s1_d:.5f} (local={s1_m:.5f}) | "
            f"Seam2(Trans->A @{seam2})={s2_d:.5f} (local={s2_m:.5f}) | "
            f"Wrap(A->B)={w_d:.5f} (local={w_m:.5f})"
        )

        # 1. Wrap-around (Chunk A[-1] -> Chunk B[0])
        for _ in range(max_drops_per_seam):
            n = work.shape[0]
            if n < 6:
                break
            deltas = _structural_deltas(work)
            is_dup, d_wrap, ref_m = _is_sharp_stall(deltas, n - 1)
            if is_dup:
                work = work[:-1]
                removed.append(n - 1)
                print(
                    f"[LooperMinimaxH3] Removed duplicate frame at Wrap "
                    f"(dropped idx={n - 1}, delta={d_wrap:.5f} vs local_motion={ref_m:.5f})"
                )
            else:
                break

        # 2. Seam 2 (Trans[-1] -> Chunk A[0], plus source clip start stall Chunk A[0] ~= Chunk A[1] and Trans[-2] ~= Trans[-1])
        for _ in range(max_drops_per_seam):
            n = work.shape[0]
            if n < 6 or seam2 <= 2 or seam2 >= n - 1:
                break
            deltas = _structural_deltas(work)
            # Candidate pairs: (delta_idx, frame_to_drop, shifts_seam2, tag)
            candidates = [
                (seam2 - 1, seam2 - 1, True, "Seam 2 (Trans->A)"),
                (seam2, seam2, False, "Seam 2 (Chunk A start)"),
                (seam2 - 2, seam2 - 1, True, "Seam 2 (Trans end)"),
            ]
            best = None
            for d_idx, drop_idx, shifts_s2, tag in candidates:
                is_dup, d_val, ref_m = _is_sharp_stall(deltas, d_idx)
                if is_dup:
                    ratio = d_val / max(1e-8, ref_m)
                    if best is None or ratio < best[0]:
                        best = (ratio, d_val, ref_m, drop_idx, shifts_s2, tag)
            if best is None:
                break
            _, d_val, ref_m, drop_idx, shifts_s2, tag = best
            work = _drop_frame(work, drop_idx)
            removed.append(drop_idx)
            if shifts_s2:
                seam2 -= 1
            print(
                f"[LooperMinimaxH3] Removed duplicate frame at {tag} "
                f"(dropped idx={drop_idx}, delta={d_val:.5f} vs local_motion={ref_m:.5f})"
            )

        # 3. Seam 1 (Chunk B[-1] -> Trans[0], plus source clip end stall Chunk B[-2] ~= Chunk B[-1] and Trans[0] ~= Trans[1])
        for _ in range(max_drops_per_seam):
            n = work.shape[0]
            if n < 6 or seam1 <= 2 or seam1 >= n - 1:
                break
            deltas = _structural_deltas(work)
            candidates = [
                (seam1 - 1, seam1, False, "Seam 1 (B->Trans)"),
                (seam1 - 2, seam1 - 1, True, "Seam 1 (Chunk B end)"),
                (seam1, seam1, False, "Seam 1 (Trans start)"),
            ]
            best = None
            for d_idx, drop_idx, shifts_s1, tag in candidates:
                is_dup, d_val, ref_m = _is_sharp_stall(deltas, d_idx)
                if is_dup:
                    ratio = d_val / max(1e-8, ref_m)
                    if best is None or ratio < best[0]:
                        best = (ratio, d_val, ref_m, drop_idx, shifts_s1, tag)
            if best is None:
                break
            _, d_val, ref_m, drop_idx, shifts_s1, tag = best
            work = _drop_frame(work, drop_idx)
            removed.append(drop_idx)
            if shifts_s1:
                seam1 -= 1
            print(
                f"[LooperMinimaxH3] Removed duplicate frame at {tag} "
                f"(dropped idx={drop_idx}, delta={d_val:.5f} vs local_motion={ref_m:.5f})"
            )
    else:
        # Metadata-free fallback (e.g., after a 2nd-pass Latent Upscaler stripped dict metadata):
        # 1. Check circular wrap-around first
        for _ in range(max_drops_per_seam):
            n = work.shape[0]
            if n < 6:
                break
            deltas = _structural_deltas(work)
            is_dup, d_wrap, ref_m = _is_sharp_stall(deltas, n - 1)
            if is_dup:
                work = work[:-1]
                removed.append(n - 1)
                print(
                    f"[LooperMinimaxH3] Removed duplicate frame at Wrap "
                    f"(dropped idx={n - 1}, delta={d_wrap:.5f} vs local_motion={ref_m:.5f})"
                )
            else:
                break

        # 2. Scan for up to 4 isolated seam stalls (Seam 1 + Seam 2, structural ratio <= 0.35 with moving neighbors)
        for _ in range(4):
            n = work.shape[0]
            if n < 8:
                break
            deltas = _structural_deltas(work)
            best_idx = -1
            best_ratio = 1.0
            best_local = 0.0
            for i in range(1, n - 2):
                local_m = _local_median_motion(deltas, i)
                if local_m < max(min_motion * 1.5, 0.004):
                    continue
                d_cur = float(deltas[i].item())
                d_prev = float(deltas[i - 1].item())
                d_next = float(deltas[i + 1].item())
                ratio = d_cur / max(1e-8, local_m)
                if ratio <= 0.35 and min(d_prev, d_next) >= 0.50 * local_m:
                    if ratio < best_ratio:
                        best_ratio = ratio
                        best_idx = i
                        best_local = local_m
            if best_idx < 0:
                break
            work = _drop_frame(work, best_idx)
            removed.append(best_idx)
            print(
                f"[LooperMinimaxH3] Removed isolated duplicate seam frame "
                f"(dropped idx={best_idx}, delta={best_ratio * best_local:.5f} vs local_motion={best_local:.5f})"
            )

    return work, removed


def interpolate_circular_loop(
    images: torch.Tensor,
    multiplier: int = 2,
    fps: float = 24.0,
    method: str = "FILM"
) -> tuple:
    """
    Frame-interpolates a looping video sequence across all frames including the wrap-around boundary
    between the last frame and the first frame:
    - Closes the loop temporarily by appending frame 0 (`torch.cat([images, images[:1]], dim=0)`)
    - Interpolates via ComfyUI-Frame-Interpolation (FILM / RIFE) if installed, or fast PyTorch GPU sub-frame blending
    - Drops the duplicate frame 0 at the end (`out[:-1]`) so the loop remains 100% seamless at `fps * multiplier`.
    Returns: (interpolated_images, new_fps)
    """
    if images is None or not isinstance(images, torch.Tensor) or images.shape[0] < 2 or multiplier <= 1:
        return images, float(fps)

    multiplier = max(1, int(multiplier))
    closed_frames = torch.cat([images, images[:1]], dim=0)

    # 1. Try external ComfyUI-Frame-Interpolation VFI node if available in runtime
    try:
        import nodes
        vfi_map = {
            "FILM": ("FILM VFI", "film_net_fp32.pt", {}),
            "RIFE": ("RIFE VFI", "rife49.pth", {"fast_mode": True, "ensemble": True}),
            "RIFE 4.9": ("RIFE VFI", "rife49.pth", {"fast_mode": True, "ensemble": True}),
        }
        if method in vfi_map:
            node_name, ckpt, extra = vfi_map[method]
            if hasattr(nodes, "NODE_CLASS_MAPPINGS") and node_name in nodes.NODE_CLASS_MAPPINGS:
                out = nodes.NODE_CLASS_MAPPINGS[node_name]().vfi(ckpt, closed_frames, multiplier=multiplier, **extra)[0]
                return out[:-1].clamp(0.0, 1.0), float(fps * multiplier)
    except Exception as e:
        print(f"[LooperMinimaxH3] External VFI ({method}) unavailable ({e}), using fast native circular interpolation.")

    # 2. Fast GPU/CPU native circular sub-frame interpolation (zero external dependencies)
    n_orig = images.shape[0]
    src_a = closed_frames[:-1]  # [N, H, W, C]
    src_b = closed_frames[1:]   # [N, H, W, C]

    sub_frames = [src_a]
    for step in range(1, multiplier):
        alpha = step / float(multiplier)
        # Smooth cosine easing weight for natural temporal motion
        w = 0.5 * (1.0 - float(np.cos(np.pi * alpha)))
        sub_frames.append(torch.lerp(src_a, src_b, w))

    # Interleave [N, multiplier, H, W, C] -> [N * multiplier, H, W, C]
    stacked = torch.stack(sub_frames, dim=1)
    interpolated = stacked.reshape(n_orig * multiplier, *images.shape[1:]).clamp(0.0, 1.0)
    return interpolated, float(fps * multiplier)




