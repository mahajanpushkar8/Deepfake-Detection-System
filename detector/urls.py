from django.urls import path
from . import views

urlpatterns = [
    path('', views.index, name='index'),
    path('about/', views.about, name='about'),
    path('login/', views.login_view, name='login'),
    path('register/', views.register_view, name='register'),
    path('services/', views.service, name='services'),
    path('logout/', views.logout_view, name='logout'),
    path("deepfake/", views.deepfake_image_check, name="deepfake"),
    path("contact/", views.contact_view, name="contact"),
    path("deepfake_video/", views.deepfake_video_check, name="deepfake_video"),
    # path('classification',views.classification,name="classification"),
    path('home/', views.home, name='home'),              # MASTER PAGE
    # path('image/', views.detect_face, name='image'),# IMAGE DEEPFAKE
    path('video/', views.video_upload, name='video')# VIDEO DEEPFAKE
  
]
