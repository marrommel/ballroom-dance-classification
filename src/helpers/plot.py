import numpy as np
import matplotlib.pyplot as plt

# Mapping dictionaries for proper display names
TITLE_MAPPING = {
    "chroma": "Chromagram",
    "cqt": "Constant-Q Transform",
    "temp": "Tempogram",
    "mel": "Mel Spectrogram"
}

# Axis name mappings for each spectrogram type
AXIS_MAPPING = {
    "chroma": {"ylabel": "Pitch Classes", "xlabel": "Time (Frames)"},
    "cqt": {"ylabel": "Log Frequency Bins", "xlabel": "Time (Frames)"},
    "temp": {"ylabel": "Tempo", "xlabel": "Time (Frames)"},
    "mel": {"ylabel": "Mel Frequency Bins", "xlabel": "Time (Frames)"}
}


def visualize_spectrogram(file_path, spec_type="mel", title=None, save_path=None, force_square=False):
    """Loads a .npy file and displays it as a visual image. Optionally saves it as a PNG."""
    # Load the raw spectrogram image into a plot
    data = np.load(file_path)

    # Crop to square if requested
    if force_square:
        min_dim = min(data.shape)
        data = data[:min_dim, :min_dim]

    plt.figure(figsize=(6, 5))

    # Display the image
    plt.imshow(data, aspect='auto', origin='lower', cmap="gray")

    # Get title: use provided title or lookup from mapping
    display_title = title if title else TITLE_MAPPING.get(spec_type, spec_type)

    # Get axis labels: lookup from mapping or use defaults
    axis_labels = AXIS_MAPPING.get(spec_type, {"ylabel": "Frequency Bins", "xlabel": "Time (Frames)"})

    # Add styling
    plt.colorbar(label='Normalized Amplitude')
    plt.title(display_title)
    plt.ylabel(axis_labels["ylabel"])
    plt.xlabel(axis_labels["xlabel"])
    plt.tight_layout()

    # Save to a file if requested (great for your project presentation!)
    if save_path:
        plt.savefig(save_path, dpi=300)  # dpi=300 makes it high resolution
        print(f"Saved visual to {save_path}")

    # Show it on your screen
    plt.show()

if __name__ == "__main__":
    dir = "./assets/image_embeddings"
    spec_types = ["chroma", "cqt", "temp", "mel"]
    for spec in spec_types:
        visualize_spectrogram(
            f"{dir}/{spec}/VienneseWaltz/Perfect-kyk20Inl_SM_chunk001_{spec}.npy",
            spec_type=spec,
            save_path=f"./results/Perfect_{spec}.png",
            force_square=True
        )
