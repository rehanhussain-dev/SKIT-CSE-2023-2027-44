from django.contrib import admin
from django.urls import include, path
from rest_framework.authtoken.views import obtain_auth_token

from .auth_views import logout, me

urlpatterns = [
    path("admin/", admin.site.urls),
    path(
        "api/v1/cadastral/",
        include("cadastral.urls"),
    ),
    # Login: POST a username and password, get back a token
    path("api/auth/token/", obtain_auth_token, name="api-token"),
    # Who is logged in, and logout (deletes the token on the server)
    path("api/auth/me/", me, name="api-me"),
    path("api/auth/logout/", logout, name="api-logout"),
]