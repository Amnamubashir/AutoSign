import tkinter as tk
from tkinter import filedialog
import av
import os
import soundfile as sf
import numpy as np
from scipy.signal import resample

# Open file dialog to choose video
root = tk.Tk()
root.withdraw()

video_path = filedialog.askopenfilename(
    title="Select a video file",
    filetypes=[("Video files", "*.mp4 *.avi *.mkv *.mov")]
)

if video_path:
    clean_output = os.path.splitext(video_path)[0] + "_clean.wav"

    # -------- Step 1: Extract audio with PyAV --------
    container = av.open(video_path)
    audio_stream = next(s for s in container.streams if s.type == 'audio')

    audio_frames = []
    for frame in container.decode(audio_stream):
        arr = frame.to_ndarray()
        # PyAV gives (channels, samples) → convert to (samples, channels)
        if arr.ndim == 2:
            arr = arr.T
        audio_frames.append(arr)

    if len(audio_frames) == 0:
        print(" No audio found in video")
        exit()

    audio_data = np.concatenate(audio_frames, axis=0)

    # If stereo → convert to mono
    if audio_data.ndim > 1 and audio_data.shape[1] > 1:
        audio_data = audio_data.mean(axis=1)

    samplerate = audio_stream.rate

    # -------- Step 2: Resample to 16kHz --------
    target_sr = 16000
    if samplerate != target_sr:
        new_length = int(len(audio_data) * target_sr / samplerate)
        audio_data = resample(audio_data, new_length)
        samplerate = target_sr

    # -------- Step 3: Normalize --------
    if np.max(np.abs(audio_data)) > 0:
        audio_data = audio_data / np.max(np.abs(audio_data))

    # -------- Step 4: Save clean audio --------
    sf.write(clean_output, audio_data, samplerate, subtype="PCM_16")
    print(f" Clean audio extracted and saved: {clean_output}")

else:
    print("No file selected.")
