import glob
import logging
import os
import sys

from config import Config

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s][%(name)s][%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)]
)
logger = logging.getLogger(__name__)


class SpecDatasetLoader:
    """Loads spectrogram dataset from disk organized by dance class.

    Collects spectrogram files across multiple types and organizes them by song.
    """

    def __init__(self, spec_types: list[str]) -> None:
        """Initialize the dataset loader.

        Args:
            spec_types: List of spectrogram type names (e.g., 'mel', 'cqt').
        """
        config = Config()
        self.base_dir = config.data_base_dir
        self.dance_classes = config.dance_classes
        self.spec_types = spec_types

    def load_dataset(self) -> dict:
        """Load all spectrograms and organize by song.

        Returns:
            Dict mapping parent_song names to lists of metadata dicts with paths and labels.
        """
        self._log_data_statistics()

        # Use the first spectrogram type as an anchor to iterate filenames
        first_spec_type = self.spec_types[0]
        first_spec_root = os.path.join(self.base_dir, first_spec_type)

        # Iterate over all dance class directories
        song_groups: dict = {}
        for label_idx, dance_class in enumerate(self.dance_classes):
            first_spec_dir = os.path.join(first_spec_root, dance_class)
            search_pattern = os.path.join(first_spec_dir, '*.npy')

            # Iterate over all ´*.npy´ files a dance directory
            for first_spec_path in glob.glob(search_pattern):
                filename = os.path.basename(first_spec_path)
                parent_song = filename.split('_chunk')[0]

                # Build metadata for all requested spec types
                metadata = {'label': label_idx, 'parent_song': parent_song}
                skip = False

                # Iterate over all spectrogram types
                for spec_type in self.spec_types:
                    spec_filename = filename.replace(first_spec_type, spec_type)
                    spec_path = os.path.join(self.base_dir, spec_type, dance_class, spec_filename)

                    # Skip if the assumes spectrogram does not exist
                    if not os.path.exists(spec_path):
                        skip = True
                        break

                    # Add another spec path to the metadata
                    metadata[f"{spec_type}_image_path"] = spec_path

                # Skip if data did not exist for all spec types
                if skip:
                    continue

                # Add the metadata to the result dict
                if parent_song not in song_groups:
                    song_groups[parent_song] = []
                song_groups[parent_song].append(metadata)

        return song_groups

    def _log_data_statistics(self) -> None:
        """Log statistics about available dataset files."""
        # Amount of data is identical for all spec types
        spec_type = self.spec_types[0]

        data_root = os.path.join(self.base_dir, spec_type)
        if os.path.isdir(data_root):
            subdirs = [d for d in os.listdir(data_root) if os.path.isdir(os.path.join(data_root, d))]

            # Build the entire table as a single string
            table_lines = [f"Training Dataset Statistics:"]
            table_lines.append(f"{'Dance Class':<30} {'# .npy files':<15}")
            table_lines.append(f"{'-' * 30} {'-' * 15}")

            # Count files per dance class
            total_files = 0
            for subdir in sorted(subdirs):
                file_count = len(glob.glob(os.path.join(data_root, subdir, '*.npy')))
                total_files += file_count
                table_lines.append(f"{subdir:<30} {file_count:<15}")

            # Add total row
            table_lines.append(f"{'-' * 30} {'-' * 15}")
            table_lines.append(f"{'TOTAL':<30} {total_files:<15}")

            # Log the entire table as a single message
            logger.info("\n" + "\n".join(table_lines))
        else:
            logger.warning(f"'{data_root}' does not exist")
