import logging
import sys

import numpy as np
import torch
import torchaudio.transforms as audio_transforms
from torch.utils.data import Dataset

from config import Config

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s][%(name)s][%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)]
)
logger = logging.getLogger(__name__)


class SpecDatasetEntry(Dataset):
    """PyTorch Dataset for spectrogram chunks with augmentation.

    Loads mel and CQT spectrograms with optional data augmentation for training.
    """

    def __init__(self, image_patch_list: list[dict], train: bool) -> None:
        """Initialize the dataset.

        Args:
            image_patch_list: List of metadata dicts with spectrogram paths and labels.
            train: Whether to apply data augmentation.
        """
        self.song_chunk_list = image_patch_list
        self.train = train

        self.config = Config()
        self.spec_types = self.config.spec_types

    def __len__(self) -> int:
        """Return the number of samples in the dataset."""
        return len(self.song_chunk_list)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        """Get a spectrogram pair and label by index.

        Args:
            idx: Index of the sample.

        Returns:
            Dict with spec_type keys mapping to tensors, plus a 'label' key.
        """
        song_metadata = self.song_chunk_list[idx]
        tensors: dict[str, torch.Tensor] = {}

        # Load spectrograms as grayscale images and preprocess them as tensors
        for spec_type in self.spec_types:
            spec_img = np.load(song_metadata[f"{spec_type}_image_path"])
            tensors[spec_type] = self.preprocess_spectrogram(spec_img)

        # apply selected augmentations for training data
        if self.train:
            for key, tensor in tensors.items():
                tensor = self._time_shift_wrap_around(tensor, self.config.time_shift_enabled)
                tensor = self._spec_augment(tensor,  self.config.spec_augment_enabled)
                tensor = self._random_gain(tensor, self.config.random_gain_enabled)
                tensor = self._random_eq(tensor, self.config.random_eq_enabled)
                tensors[key] = tensor

        # return the preprocessed spectrograms as tensors
        tensors['label'] = torch.tensor(song_metadata['label'], dtype=torch.long)
        return tensors

    @staticmethod
    def preprocess_spectrogram(spec_array) -> torch.Tensor:
        """Convert a raw spectrogram numpy array to a normalized tensor.
        Mirrors the preprocessing done in SpecDatasetEntry (train=False).
        """
        config = Config()

        t = torch.tensor(spec_array, dtype=torch.float32).unsqueeze(0)
        if config.z_score_normalization_enabled:
            t = (t - t.mean()) / (t.std() + 1e-6)
        return t

    @staticmethod
    def _random_gain(
            spec: torch.Tensor,
            enabled: bool,
            gain_db_range: float = 3.0,
    ) -> torch.Tensor:
        """Apply random gain (volume scaling) to spectrogram.

        Args:
            spec: Input spectrogram tensor.
            enabled: If True, apply augmentation; otherwise return unchanged.
            gain_db_range: Max gain shift in dB (±gain_db_range).

        Returns:
            The gain-augmented spectrogram tensor.
        """
        if not enabled:
            return spec

        gain_db = (torch.rand(1).item() * 2 - 1) * gain_db_range
        gain_linear = 10 ** (gain_db / 20.0)
        return (spec * gain_linear).clamp(0.0, 1.0)

    @staticmethod
    def _random_eq(
            spec: torch.Tensor,
            enabled: bool,
            num_bands: int = 4,
            max_gain_db: float = 6.0,
    ) -> torch.Tensor:
        """Apply random per-band frequency gain (EQ) to spectrogram.

        Args:
            spec: Input spectrogram tensor (C, F, T).
            enabled: If True, apply augmentation; otherwise return unchanged.
            num_bands: Number of frequency bands to split the spectrum into.
            max_gain_db: Maximum gain/cut per band in dB.

        Returns:
            The EQ-augmented spectrogram tensor.
        """
        if not enabled:
            return spec

        freq_bins = spec.shape[1]
        band_size = freq_bins // num_bands
        result = spec.clone()

        for i in range(num_bands):
            gain_db = (torch.rand(1).item() * 2 - 1) * max_gain_db
            gain_linear = 10 ** (gain_db / 20.0)
            start = i * band_size
            end = start + band_size if i < num_bands - 1 else freq_bins
            result[:, start:end, :] = (result[:, start:end, :] * gain_linear).clamp(0.0, 1.0)

        return result

    @staticmethod
    def _time_shift_wrap_around(spec_img: torch.Tensor, enabled: bool) -> torch.Tensor:
        """Apply a time-shift with wrap around to the spectrogram.

        Args:
            spec_img: Spectrogram tensor to shift.
            enabled: If True, apply the time-shift; otherwise return unchanged.

        Returns:
            The shifted spectrogram tensor.
        """
        if not enabled:
            return spec_img

        # generate a random shift between 0 and the time dimension size
        shift = torch.randint(0, spec_img.shape[2], (1,)).item()

        # apply the shift to every spectrogram
        return torch.roll(spec_img, shifts=shift, dims=2)

    @staticmethod
    def _spec_augment(
            spec: torch.Tensor,
            enabled: bool,
            freq_mask_param: int = 24,
            time_mask_param: int = 15,
    ) -> torch.Tensor:
        """Apply SpecAugment (Frequency and Time masking) to spectrogram.

        Args:
            spec: Input spectrogram tensor.
            enabled: If True, apply augmentation; otherwise return unchanged.
            freq_mask_param: Maximum width of the frequency mask.
            time_mask_param: Maximum width of the time mask.

        Returns:
            The augmented spectrogram tensor.
        """
        if not enabled:
            return spec

        # Create the transforms
        freq_masking = audio_transforms.FrequencyMasking(freq_mask_param=freq_mask_param)
        time_masking = audio_transforms.TimeMasking(time_mask_param=time_mask_param)

        # Apply the transforms
        augmented_tensor = time_masking(freq_masking(spec))

        return augmented_tensor
