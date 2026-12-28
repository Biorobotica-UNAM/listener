"""
Loader for faster-whisper models.

Extracted as a pure function — no state, fully testable in isolation —
mirroring load_vosk_model() in speech_recognizer.py.

BioRobotics Laboratory, Facultad de Ingenieria, UNAM
"""

from typing import Optional


def load_whisper_model(
    model_size: str = "small",
    device: str = "cuda",
    compute_type: str = "int8_float16",  # "int8" for CPU, "int8_float16"/"float16" for GPU
    cpu_threads: int = 6,
    logger=None,
):
    """
    Load a faster-whisper model.

    Args:
        model_size:    "tiny", "base", "small", "medium", "large-v3".
        device:        "cpu" or "cuda".
        compute_type:  "int8" (CPU-friendly), "float16" (GPU), "float32".
        cpu_threads:   Number of CPU threads for CTranslate2 (0 = library default).
        logger:        ROS2 logger (or None).

    Returns:
        A loaded WhisperModel instance, or None on failure.
    """
    try:
        from faster_whisper import WhisperModel
        import torch

        if device == "cuda" and not torch.cuda.is_available():
            if logger:
                logger.warn("CUDA requested but not available, falling back to CPU")
            device = "cpu"
            compute_type = "int8"

        if device == "cpu" and compute_type in ("float16", "int8_float16"):
            if logger:
                logger.warn(
                    f"{compute_type} is not supported on CPU; adjusting compute_type to int8"
                )
            compute_type = "int8"

        threads = max(0, int(cpu_threads))
        if logger:
            logger.info(
                f"Loading Whisper model: size={model_size}, "
                f"device={device}, compute_type={compute_type}, cpu_threads={threads}"
            )

        try:
            return WhisperModel(
                model_size,
                device=device,
                compute_type=compute_type,
                cpu_threads=threads,
                local_files_only=True,
            )
        except Exception as exc:
            if logger:
                logger.warn(
                    f"Local Whisper cache miss for '{model_size}' ({exc}), "
                    "falling back to online download..."
                )
            return WhisperModel(
                model_size,
                device=device,
                compute_type=compute_type,
                cpu_threads=threads,
                local_files_only=False,
            )

    except Exception as exc:
        if logger:
            logger.error(f"Failed to load Whisper model: {exc}")
        return None
