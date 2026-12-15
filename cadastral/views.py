import json
import sys
from pathlib import Path

from django.http import HttpResponse
from django.shortcuts import get_object_or_404
from django.urls import reverse
from rest_framework import generics
from rest_framework.decorators import api_view, permission_classes
from rest_framework.permissions import AllowAny, IsAuthenticatedOrReadOnly
from rest_framework.response import Response

from .models import FarmPlot
from .serializers import FarmPlotSerializer

# The processing scripts live in the project-level processing/ folder
PROCESSING_DIR = Path(__file__).resolve().parents[1] / "processing"
if str(PROCESSING_DIR) not in sys.path:
    sys.path.insert(0, str(PROCESSING_DIR))


class FarmPlotListView(generics.ListCreateAPIView):
    """List farm plots (GET) or create a new plot from a GeoJSON polygon (POST)."""

    # Newest plots first, same as the old fields API
    queryset = FarmPlot.objects.all().order_by("-created_at")
    serializer_class = FarmPlotSerializer
    permission_classes = [AllowAny]


class FarmPlotDetailView(generics.RetrieveDestroyAPIView):
    """Retrieve one plot (GET) or delete it (DELETE, login required)."""

    queryset = FarmPlot.objects.all()
    serializer_class = FarmPlotSerializer
    permission_classes = [IsAuthenticatedOrReadOnly]


@api_view(["GET"])
@permission_classes([AllowAny])
def health_check(request):
    """Lightweight check that Django is running; it does not touch the database."""
    return Response({"status": "ok"})


@api_view(["GET"])
@permission_classes([AllowAny])
def plot_result(request, pk):
    """Result payload for one plot; see docs/payload-schema.md.

    The stress split and the model fields are still mock until the real model arrives.
    """
    plot = get_object_or_404(FarmPlot, pk=pk)

    # Imported here so the server still starts if a processing library breaks
    from result_payload import build_result

    heatmap_url = request.build_absolute_uri(
        reverse("cadastral:plot-heatmap", args=[plot.pk])
    )
    return Response(
        build_result(plot.pk, json.loads(plot.boundary.geojson), heatmap_url)
    )


@api_view(["GET"])
@permission_classes([AllowAny])
def plot_heatmap(request, pk):
    """Transparent PNG heatmap of the yield zones for one plot."""
    plot = get_object_or_404(FarmPlot, pk=pk)

    from heatmap import make_heatmap
    from shapely.geometry import shape

    png_bytes, _ = make_heatmap(shape(json.loads(plot.boundary.geojson)))
    return HttpResponse(png_bytes, content_type="image/png")