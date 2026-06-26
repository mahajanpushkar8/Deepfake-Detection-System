from django.db import models

# Create your models here.
from django.db import models

class ContactMessage(models.Model):
    TOPIC_CHOICES = [
        ("image", "Image deepfake detection"),
        ("video", "Video deepfake detection"),
        ("api", "Integration / API"),
        ("bug", "Bug / issue"),
        ("other", "Other"),
    ]

    PRIORITY_CHOICES = [
        ("normal", "Normal"),
        ("high", "High"),
        ("urgent", "Urgent"),
    ]

    name = models.CharField(max_length=120)
    email = models.EmailField()
    topic = models.CharField(max_length=20, choices=TOPIC_CHOICES)
    priority = models.CharField(max_length=20, choices=PRIORITY_CHOICES, default="normal")
    message = models.TextField()

    created_at = models.DateTimeField(auto_now_add=True)
    is_resolved = models.BooleanField(default=False)

    def __str__(self):
        return f"{self.name} • {self.get_topic_display()} • {self.created_at:%Y-%m-%d}"