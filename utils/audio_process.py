from pathlib import Path
import yt_dlp
import os
from pydub import AudioSegment

UPLOAD_DIR = Path("upload")
UPLOAD_DIR.mkdir(exist_ok=True)

def download_audio_from_youtube(url:str)->str:
    """ Download audio from YouTube URL. Returns downloaded file path. """
    ytdlp_tmp = os.path.join(UPLOAD_DIR, "%(title)s.%(ext)s")
    ytdlp_output = {
        "format":"bestaudio/best",
        "outtmpl": ytdlp_tmp,
        "postprocessors": [
            {
                "key": "FFmpegExtractAudio",
                "preferredcodec": "wav",
                "preferredquality": "192"
            }
        ],
        "quiet":True,
        'ffmpeg_location': r"dependancey"
    }
    with yt_dlp.YoutubeDL(ytdlp_output) as ytdlp:
        info = ytdlp.extract_info(url=url,download=True)
        download_file_path = ytdlp.prepare_filename(info).replace(".webm", ".wav").replace(".m4a", ".wav")
    return download_file_path

def convert_to_wav(file_path:str)->str:
    """ convert audio file to wav format using pydub. returns converted file path."""
    output_path = os.path.splitext(file_path)[0]+"_converted.wav"
    audio = AudioSegment.from_file(file_path)
    audio = audio.set_channels(1).set_frame_rate(16000)
    audio.export(output_path, format="wav")
    return output_path

def chunk_audio(wav_path:str,chunk_minute:int = 12)->list:
    """ chunk wav file into smaller segments.returns list of chunk file paths."""
    audio = AudioSegment.from_wav(wav_path)
    chunks = []
    chunk_length = chunk_minute * 60 * 1000
    start = 0
    for i in range(0,len(audio),chunk_length):
        chunk = audio[i:i+chunk_length]
        chunk_path = f"{wav_path}_chunk_{start}.wav"
        chunk.export(chunk_path,format="wav")
        chunks.append(chunk_path)
        start += 1
    return chunks
    
def process_input(input_path:str)->list:
    """ process input file. if it's a youtube url, download and convert to wav. if it's a local file, convert to wav. then chunk the wav file. returns list of chunk file paths."""
    if input_path.startswith('http') or input_path.startswith('https'):
        path = download_audio_from_youtube(input_path)
    else:
        path = convert_to_wav(input_path)
    chunk_paths = chunk_audio(path)
    return chunk_paths
