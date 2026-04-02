from django.db import models

# Create your models here.
class Video(models.Model):
    file = models.FileField(upload_to="uploads/videos/")
    uploaded_at = models.DateTimeField(auto_now_add=True)

class Audio(models.Model):
    video = models.ForeignKey(Video, on_delete=models.CASCADE, related_name="audios")
    file = models.FileField(upload_to="uploads/audios/")
    created_at = models.DateTimeField(auto_now_add=True)