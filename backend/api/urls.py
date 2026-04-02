from django.urls import path
from .views import VideoUploadView, GlossTranslateView

urlpatterns = [
    path("upload/", VideoUploadView.as_view(), name="video-upload"),
    path("translate/", GlossTranslateView.as_view(), name="gloss-translate"),
]
