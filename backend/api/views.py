import os
import time
import av
import numpy as np
import soundfile as sf
from scipy.signal import resample

from django.conf import settings
from rest_framework.views import APIView
from rest_framework.response import Response
from rest_framework import status

from .gloss_to_pose.service import generate_pose_video_from_gloss
from .models import Video, Audio
from .serializers import VideoSerializer, AudioSerializer

from transformers import T5Tokenizer, T5ForConditionalGeneration
import torch


# ==========================================
# 🔹 LOAD TEXT → GLOSS MODEL (ONCE)
# ==========================================
MODEL_NAME = "k224378/psl-text-to-gloss"

tokenizer = T5Tokenizer.from_pretrained(MODEL_NAME)
model = T5ForConditionalGeneration.from_pretrained(MODEL_NAME)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = model.to(device)
model.eval()


def translate_to_psl_gloss(text, max_length=128, num_beams=5):
    input_text = "translate English to PSL gloss: " + text

    inputs = tokenizer(
        input_text,
        return_tensors="pt",
        truncation=True,
        padding=True
    ).to(device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_length=max_length,
            num_beams=num_beams,
            early_stopping=True
        )

    return tokenizer.decode(outputs[0], skip_special_tokens=True)


# ==========================================
# 🔹 TEXT → GLOSS → POSE VIDEO
# ==========================================
class GlossTranslateView(APIView):
    def post(self, request):
        text = request.data.get("text")

        if not text:
            return Response(
                {"error": "Field 'text' is required"},
                status=status.HTTP_400_BAD_REQUEST
            )

        try:
            total_start = time.time()

            # 🔹 STEP 1: English → Gloss
            gloss_start = time.time()
            gloss = translate_to_psl_gloss(text)
            gloss_end = time.time()

            # 🔹 STEP 2: Gloss → Pose Video
            pose_start = time.time()
            video_filename = generate_pose_video_from_gloss(
                gloss,
                settings.MEDIA_ROOT
            )
            pose_end = time.time()

            total_end = time.time()

            return Response({
                "input_text": text,
                "generated_gloss": gloss,
                "pose_video_url": request.build_absolute_uri(
                    settings.MEDIA_URL + video_filename
                ),
                "latency": {
                    "gloss_latency_ms": round((gloss_end - gloss_start) * 1000, 2),
                    "pose_latency_ms": round((pose_end - pose_start) * 1000, 2),
                    "total_latency_ms": round((total_end - total_start) * 1000, 2)
                }
            }, status=status.HTTP_200_OK)

        except Exception as e:
            return Response(
                {"error": str(e)},
                status=status.HTTP_500_INTERNAL_SERVER_ERROR
            )


# ==========================================
# 🔹 VIDEO UPLOAD (UNCHANGED)
# ==========================================
class VideoUploadView(APIView):
    def post(self, request):
        video_serializer = VideoSerializer(data=request.data)

        if not video_serializer.is_valid():
            return Response(
                video_serializer.errors,
                status=status.HTTP_400_BAD_REQUEST
            )

        video = video_serializer.save()
        video_path = video.file.path
        audio_output = os.path.splitext(video_path)[0] + "_clean.wav"

        container = av.open(video_path)
        audio_stream = next(s for s in container.streams if s.type == "audio")

        audio_frames = []
        for frame in container.decode(audio_stream):
            arr = frame.to_ndarray()
            if arr.ndim == 2:
                arr = arr.T
            audio_frames.append(arr)

        audio_data = np.concatenate(audio_frames, axis=0)

        samplerate = audio_stream.rate
        target_sr = 16000

        if samplerate != target_sr:
            audio_data = resample(
                audio_data,
                int(len(audio_data) * target_sr / samplerate)
            )
            samplerate = target_sr

        audio_data = audio_data / np.max(np.abs(audio_data))
        sf.write(audio_output, audio_data, samplerate)

        audio = Audio.objects.create(
            video=video,
            file=os.path.relpath(audio_output, settings.MEDIA_ROOT)
        )

        return Response({
            "message": "Video uploaded and audio extracted",
            "audio": AudioSerializer(audio).data
        }, status=status.HTTP_201_CREATED)