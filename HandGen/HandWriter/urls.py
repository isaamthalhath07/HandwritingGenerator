from django.urls import path
from . import views
urlpatterns = [
    path('', views.home, name='HandHome'),
    path('api/generate', views.generate, name='generate'),
]
