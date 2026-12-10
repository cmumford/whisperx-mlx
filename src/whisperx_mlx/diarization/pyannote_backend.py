"""
Pyannote diarization backend for WhisperX-MLX.

Pyannote-audio provides PyTorch-based speaker diarization that works
cross-platform and leverages Apple Silicon GPU via MPS acceleration.

See: https://github.com/pyannote/pyannote-audio
"""

import logging
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

# pyannote.audio 4.x sends OpenTelemetry usage data to otel.pyannote.ai by
# default. Disable unless the user has explicitly opted in; must be set
# before pyannote.audio is imported.
os.environ.setdefault("PYANNOTE_METRICS_ENABLED", "false")

# PyTorch 2.6+ changed default weights_only to True; this env var restores
# permissive unpickling for pyannote models with custom classes
os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")

# Allow PyTorch MPS fallback to CPU for any unimplemented ops on Apple Silicon
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import numpy as np
import torch

from whisperx_mlx.diarization.base import (
    DiarizationBackend,
    DiarizationSegment,
    normalize_speaker_ids,
)

logger = logging.getLogger(__name__)

PYANNOTE_SAMPLE_RATE = 16000


def _setup_torch_safe_globals() -> None:
    """Register known pyannote and omegaconf classes to torch safe globals for PyTorch 2.6+."""
    if not hasattr(torch, "serialization") or not hasattr(torch.serialization, "add_safe_globals"):
        return

    classes_to_add = []
    try:
        from torch.torch_version import TorchVersion
        classes_to_add.append(TorchVersion)
    except Exception:
        pass

    try:
        from pyannote.audio.core.task import Problem, Resolution, Specifications
        classes_to_add.extend([Specifications, Problem, Resolution])
    except Exception:
        pass

    try:
        from omegaconf import DictConfig, ListConfig
        classes_to_add.extend([ListConfig, DictConfig])
    except Exception:
        pass

    try:
        from omegaconf.base import ContainerMetadata, Metadata
        classes_to_add.extend([ContainerMetadata, Metadata])
    except Exception:
        pass

    if classes_to_add:
        try:
            torch.serialization.add_safe_globals(classes_to_add)
        except Exception as e:
            logger.debug(f"Failed to add some safe globals: {e}")


def _resolve_hf_token(token: Optional[str] = None) -> Optional[str]:
    """Resolve HuggingFace token from parameter, environment variables, or local cache."""
    if token:
        return token
    env_token = (
        os.environ.get("HF_TOKEN")
        or os.environ.get("HUGGINGFACE_TOKEN")
        or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    )
    if env_token:
        return env_token
    token_file = os.path.expanduser("~/.cache/huggingface/token")
    if os.path.isfile(token_file):
        try:
            with open(token_file, "r") as f:
                content = f.read().strip()
                if content:
                    return content
        except Exception:
            pass
    return None


def _load_pipeline_safely(model_name: str, token: Optional[str] = None) -> Tuple[Any, str]:
    """Load a pyannote Pipeline with compatibility across PyTorch and pyannote versions.

    Handles:
    - PyTorch 2.6+ weights_only=True unpickling restrictions
    - pyannote 4.x 'token' argument vs pyannote 3.x 'use_auth_token' argument
    - Fallback between speaker-diarization-3.1 and speaker-diarization-community-1
    """
    import inspect

    from pyannote.audio import Pipeline

    _setup_torch_safe_globals()
    sig = inspect.signature(Pipeline.from_pretrained)

    def _call_from_pretrained(name: str) -> Any:
        kwargs = {}
        if "token" in sig.parameters:
            if token is not None:
                kwargs["token"] = token
        elif "use_auth_token" in sig.parameters:
            if token is not None:
                kwargs["use_auth_token"] = token
        else:
            if token is not None:
                kwargs["token"] = token

        # Intercept torch.load to fallback if weights_only fails
        orig_load = torch.load

        def _resilient_load(*args, **kw):
            try:
                return orig_load(*args, **kw)
            except Exception as unpickle_err:
                if kw.get("weights_only", True):
                    kw["weights_only"] = False
                    return orig_load(*args, **kw)
                raise unpickle_err

        torch.load = _resilient_load
        try:
            try:
                return Pipeline.from_pretrained(name, **kwargs)
            except TypeError as te:
                if "token" in kwargs:
                    kwargs.pop("token")
                    kwargs["use_auth_token"] = token
                    return Pipeline.from_pretrained(name, **kwargs)
                elif "use_auth_token" in kwargs:
                    kwargs.pop("use_auth_token")
                    kwargs["token"] = token
                    return Pipeline.from_pretrained(name, **kwargs)
                raise te
        finally:
            torch.load = orig_load

    models_to_try = [model_name]
    if model_name == "pyannote/speaker-diarization-3.1":
        models_to_try.append("pyannote/speaker-diarization-community-1")
    elif model_name == "pyannote/speaker-diarization-community-1":
        models_to_try.append("pyannote/speaker-diarization-3.1")

    last_error = None
    for name in models_to_try:
        try:
            pipe = _call_from_pretrained(name)
            if pipe is not None:
                if name != model_name:
                    logger.info(f"Loaded fallback diarization model: {name}")
                return pipe, name
        except Exception as e:
            last_error = e
            logger.debug(f"Failed to load pipeline '{name}': {e}")

    raise RuntimeError(
        f"Could not load pyannote diarization model '{model_name}': {last_error}\n"
        "Please check:\n"
        "1. Your HuggingFace token is provided (--hf-token or HF_TOKEN env var)\n"
        f"2. You have accepted the model user conditions at: https://huggingface.co/{model_name}\n"
        "   and https://huggingface.co/pyannote/segmentation-3.0 (if using 3.1)\n"
        "3. Or use pyannote/speaker-diarization-community-1 with accepted conditions."
    ) from last_error


def load_waveform(
    audio: Union[str, np.ndarray, torch.Tensor],
    target_sr: int = PYANNOTE_SAMPLE_RATE,
) -> Dict[str, Any]:
    """Load audio into the {"waveform": Tensor(1, time), "sample_rate": sr, "uri": str} dict.

    Passing an in-memory waveform directly to pyannote completely bypasses torchcodec
    and torchaudio file decoding issues.
    """
    uri = "audio"
    if torch.is_tensor(audio):
        data = audio.detach().cpu().numpy().astype(np.float32)
    elif isinstance(audio, np.ndarray):
        data = np.asarray(audio, dtype=np.float32)
    else:
        file_path = str(audio)
        uri = Path(file_path).stem
        # Try whisperx_mlx.audio.load_audio (uses FFmpeg with PyAV fallback)
        try:
            from whisperx_mlx.audio import load_audio
            data = load_audio(file_path, sr=target_sr)
        except Exception as e_load:
            logger.debug(f"whisperx_mlx load_audio failed: {e_load}, trying soundfile")
            try:
                import soundfile as sf
                data, sr_orig = sf.read(file_path, dtype="float32", always_2d=False)
                if sr_orig != target_sr:
                    from math import gcd

                    from scipy.signal import resample_poly
                    g = gcd(int(sr_orig), int(target_sr))
                    data = resample_poly(data, target_sr // g, sr_orig // g).astype(np.float32)
            except Exception as e_sf:
                logger.debug(f"soundfile failed: {e_sf}, trying scipy")
                from scipy.io import wavfile
                sr_orig, data = wavfile.read(file_path)
                if data.dtype.kind == "i":
                    data = data.astype(np.float32) / float(np.iinfo(data.dtype).max)
                elif data.dtype.kind == "u":
                    data = (data.astype(np.float32) - 128.0) / 128.0
                else:
                    data = data.astype(np.float32)
                if sr_orig != target_sr:
                    from math import gcd

                    from scipy.signal import resample_poly
                    g = gcd(int(sr_orig), int(target_sr))
                    data = resample_poly(data, target_sr // g, sr_orig // g).astype(np.float32)

    # Downmix to mono: shape (time,)
    if data.ndim == 2:
        if data.shape[0] < data.shape[1]:
            data = data.mean(axis=0)
        else:
            data = data.mean(axis=1)
    elif data.ndim > 2:
        data = data.reshape(-1, data.shape[-1]).mean(axis=0)

    # Waveform tensor of shape (1, time) on CPU float32
    waveform = torch.from_numpy(np.ascontiguousarray(data, dtype=np.float32)).unsqueeze(0)
    return {"waveform": waveform, "sample_rate": target_sr, "uri": uri}


class PyannoteDiarizationPipeline(DiarizationBackend):
    """Speaker diarization pipeline using pyannote-audio.

    This pipeline identifies different speakers in an audio recording
    and segments the audio by speaker.
    """

    def __init__(
        self,
        model_name: str = "pyannote/speaker-diarization-3.1",
        use_auth_token: Optional[str] = None,
        device: str = "auto",
    ):
        """Initialize the pyannote diarization pipeline.

        Args:
            model_name: HuggingFace model name for diarization
            use_auth_token: HuggingFace authentication token
            device: Device for computation ('auto', 'cpu', 'cuda', 'mps', 'mlx')
        """
        token = _resolve_hf_token(use_auth_token)
        self.model_name = model_name
        self._use_auth_token = token

        # Determine target device
        if device in ("auto", "mlx"):
            if torch.cuda.is_available():
                target_device = "cuda"
            elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                # Use Apple Silicon GPU via MPS
                target_device = "mps"
            else:
                target_device = "cpu"
        elif device == "mps":
            if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                target_device = "mps"
            else:
                logger.warning("MPS device requested but not available; using CPU")
                target_device = "cpu"
        elif device == "cuda":
            if torch.cuda.is_available():
                target_device = "cuda"
            else:
                logger.warning("CUDA device requested but not available; using CPU")
                target_device = "cpu"
        else:
            target_device = "cpu"

        # Load pipeline
        self.pipeline, loaded_model_name = _load_pipeline_safely(model_name, token=token)
        self.model_name = loaded_model_name

        # Move pipeline to target device
        try:
            self.pipeline.to(torch.device(target_device))
            self._device = target_device
            logger.info(f"Loaded pyannote diarization model: {self.model_name} on {target_device}")
        except Exception as e:
            logger.warning(f"Could not move pipeline to {target_device}: {e}. Falling back to CPU.")
            self.pipeline.to(torch.device("cpu"))
            self._device = "cpu"
            logger.info(f"Loaded pyannote diarization model: {self.model_name} on cpu")

    @property
    def backend_name(self) -> str:
        return "pyannote"

    def __call__(
        self,
        audio: Union[str, np.ndarray, torch.Tensor],
        min_speakers: Optional[int] = None,
        max_speakers: Optional[int] = None,
        return_embeddings: bool = False,
    ) -> Union[List[DiarizationSegment], Tuple[List[DiarizationSegment], Optional[Dict[str, np.ndarray]]]]:
        """Run speaker diarization on audio using pyannote.

        Args:
            audio: Path to audio file, numpy array, or torch tensor
            min_speakers: Minimum number of speakers (optional hint)
            max_speakers: Maximum number of speakers (optional hint)
            return_embeddings: Whether to return speaker embeddings

        Returns:
            List of DiarizationSegment objects with speaker labels.
            If return_embeddings is True, also returns speaker embeddings dict.
        """
        if self.pipeline is None:
            raise RuntimeError(
                "Diarization model not loaded. Please ensure pyannote-audio is installed "
                "and a valid HuggingFace token is provided."
            )

        # Prepare kwargs for diarization
        kwargs = {}
        if min_speakers is not None and max_speakers is not None and min_speakers == max_speakers:
            kwargs["num_speakers"] = min_speakers
        else:
            if min_speakers is not None:
                kwargs["min_speakers"] = min_speakers
            if max_speakers is not None:
                kwargs["max_speakers"] = max_speakers

        # Load audio into in-memory waveform dict (CPU tensor)
        audio_input = load_waveform(audio)
        audio_duration = audio_input["waveform"].shape[-1] / audio_input["sample_rate"]
        logger.debug(
            f"Running pyannote diarization on {audio_input['uri']} "
            f"({audio_duration:.1f}s, in-memory waveform on {self._device})"
        )

        try:
            diarization = self.pipeline(audio_input, **kwargs)
        except Exception as e:
            if self._device == "mps":
                logger.warning(f"Pyannote diarization failed on MPS: {e}. Retrying on CPU...")
                try:
                    self.pipeline.to(torch.device("cpu"))
                    self._device = "cpu"
                    diarization = self.pipeline(audio_input, **kwargs)
                except Exception as e_cpu:
                    logger.error(f"Pyannote diarization failed on CPU retry: {e_cpu}", exc_info=True)
                    raise e_cpu
            else:
                logger.error(f"Pyannote diarization failed: {e}", exc_info=True)
                raise e

        # Unwrap Annotation object from pyannote 4.x DiarizeOutput or pyannote 3.x Annotation
        annotation = None
        if hasattr(diarization, "speaker_diarization"):
            annotation = diarization.speaker_diarization
        elif hasattr(diarization, "itertracks"):
            annotation = diarization
        elif hasattr(diarization, "annotation"):
            annotation = diarization.annotation
        elif hasattr(diarization, "diarization"):
            annotation = diarization.diarization
        else:
            for attr in ("speaker_diarization", "annotation", "diarization", "exclusive_speaker_diarization"):
                val = getattr(diarization, attr, None)
                if val is not None and hasattr(val, "itertracks"):
                    annotation = val
                    break

        if annotation is None:
            raise RuntimeError(
                f"Could not extract speaker annotation with itertracks from pyannote output of type {type(diarization)}"
            )

        # Convert to DiarizationSegment objects
        segments = []
        for turn, _, speaker in annotation.itertracks(yield_label=True):
            segments.append(DiarizationSegment(
                start=turn.start,
                end=turn.end,
                speaker=speaker,
            ))

        # Normalize speaker IDs to SPEAKER_00, SPEAKER_01, etc.
        segments = normalize_speaker_ids(segments)

        if return_embeddings:
            embeddings = self._extract_embeddings(diarization, annotation, segments)
            return segments, embeddings

        return segments

    def _extract_embeddings(
        self,
        diarization_output: Any,
        annotation: Any,
        segments: List[DiarizationSegment],
    ) -> Optional[Dict[str, np.ndarray]]:
        """Extract speaker embeddings for each unique speaker."""
        if not segments:
            return None

        # Check for pyannote 4.x DiarizeOutput speaker_embeddings
        if hasattr(diarization_output, "speaker_embeddings") and diarization_output.speaker_embeddings is not None:
            raw_embs = diarization_output.speaker_embeddings
            labels = list(annotation.labels())
            if len(labels) <= len(raw_embs):
                unique_speakers = sorted(set(seg.speaker for seg in segments))
                result = {}
                for i, label in enumerate(labels):
                    sp_id = unique_speakers[i] if i < len(unique_speakers) else label
                    result[sp_id] = np.asarray(raw_embs[i])
                return result

        # Fallback placeholder embeddings
        unique_speakers = set(seg.speaker for seg in segments)
        return {
            speaker: np.zeros(256)
            for speaker in unique_speakers
        }
