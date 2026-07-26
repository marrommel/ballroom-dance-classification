import csv
import re
import yt_dlp
from yt_dlp.utils import ExtractorError, DownloadError


def sanitize_song_name(name: str) -> str:
    """Converts a song name to a file-system safe string."""
    name = name.strip()
    name = re.sub(r'\s+', '-', name)
    name = re.sub(r'[^A-Za-z0-9-]+', '', name)
    return name


def download_song(youtube_url, dance_type, song_name):
    """Downloads a YouTube video as a WAV audio file using yt-dlp."""
    output_dir = f"YOUR OUTPUT DIRECTORY/{dance_type}"
    if not output_dir.exists():
        output_dir.mkdir(parents=True)

    safe_name = sanitize_song_name(song_name)

    ydl_opts = {
        'retries': 10,
        'socket_timeout': 60,
        'fragment_retries': 10,
        'format': 'bestaudio/best',
        'outtmpl': str(output_dir / f'{safe_name}-%(id)s.%(ext)s'),
        'postprocessors': [{
            'key': 'FFmpegExtractAudio',
            'preferredcodec': 'wav',
            'preferredquality': '192',
        }],
        'quiet': False
    }

    print(f"Downloading '{song_name}' from: {youtube_url}")
    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(youtube_url, download=True)
            return str(output_dir / f"{safe_name}-{info['id']}.wav")
    except (ExtractorError, DownloadError):
        print("SKIPPING - Error during extraction occurred")


if __name__ == "__main__":
    input_file = "dataset.txt" # Adjust to your actual path

    with open(input_file, 'r') as f:
        reader = csv.reader(f)
        for row in reader:
            dance_type, song_name, song_url = row[0], row[1], row[2]
            downloaded_file = download_song(song_url, dance_type, song_name)
            print(f"\rSaved to: {downloaded_file}\n")
