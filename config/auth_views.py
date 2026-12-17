from rest_framework.authentication import TokenAuthentication
from rest_framework.authtoken.models import Token
from rest_framework.decorators import (
    api_view,
    authentication_classes,
    permission_classes,
)
from rest_framework.permissions import IsAuthenticated
from rest_framework.response import Response


@api_view(["GET"])
@authentication_classes([TokenAuthentication])
@permission_classes([IsAuthenticated])
def me(request):
    """Who is logged in. The frontend shows this name in the profile menu."""
    user = request.user
    full_name = user.get_full_name().strip()
    return Response(
        {
            "id": user.pk,
            "username": user.username,
            "display_name": full_name or user.username,
        }
    )


@api_view(["POST"])
@authentication_classes([TokenAuthentication])
@permission_classes([IsAuthenticated])
def logout(request):
    """Delete the token on the server, so a copied token stops working."""
    Token.objects.filter(user=request.user).delete()
    return Response(status=204)