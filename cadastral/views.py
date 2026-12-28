import json
import sys
from pathlib import Path

from django.http import HttpResponse
from django.shortcuts import get_object_or_404
from django.urls import reverse
from rest_framework import generics
from rest_framework.decorators import api_view, permission_classes
from rest_framework.permissions import AllowAny, IsAuthenticated
from rest_framework.response import Response

from .models import FarmPlot
from .serializers import FarmPlotSerializer

# The processing scripts live in the project-level processing/ folder
PROCESSING_DIR = Path(__file__).resolve().parents[1] / "processing"
if str(PROCESSING_DIR) not in sys.path:
    sys.path.insert(0, str(PROCESSING_DIR))


class FarmPlotListView(generics.ListCreateAPIView):
    """List my farm plots (GET) or save a new plot as mine (POST). Login required."""

    serializer_class = FarmPlotSerializer
    permission_classes = [IsAuthenticated]

    def get_queryset(self):
        # A farmer only ever sees their own plots, newest first
        return FarmPlot.objects.filter(owner=self.request.user).order_by("-created_at")

    def perform_create(self, serializer):
        # The owner comes from the login, never from the request body
        serializer.save(owner=self.request.user)


class FarmPlotDetailView(generics.RetrieveDestroyAPIView):
    """Retrieve (GET) or delete (DELETE) one of my plots. Login required."""

    serializer_class = FarmPlotSerializer
    permission_classes = [IsAuthenticated]

    def get_queryset(self):
        # Someone else's plot gives 404, so its existence is not revealed
        return FarmPlot.objects.filter(owner=self.request.user)


@api_view(["GET"])
@permission_classes([AllowAny])
def health_check(request):
    """Lightweight check that Django is running; it does not touch the database."""
    return Response({"status": "ok"})


@api_view(["GET"])
@permission_classes([IsAuthenticated])
def plot_result(request, pk):
    """Result payload for one of my plots; see docs/payload-schema.md.

    Yield comes from the model's raster when one exists for this plot
    (see processing/model_output.py), otherwise from the synthetic test grid.
    The stress split and the model fields are still mock until the real model arrives.
    """
    plot = get_object_or_404(FarmPlot, pk=pk, owner=request.user)

    # Imported here so the server still starts if a processing library breaks
    from model_output import model_raster_for
    from result_payload import build_result
    from shapely.geometry import shape

    polygon = json.loads(plot.boundary.geojson)
    raster_path = model_raster_for(plot.plot_code, shape(polygon))

    heatmap_url = request.build_absolute_uri(
        reverse("cadastral:plot-heatmap", args=[plot.pk])
    )
    return Response(
        build_result(plot.pk, polygon, heatmap_url, raster_path=raster_path)
    )


@api_view(["GET"])
@permission_classes([IsAuthenticated])
def plot_heatmap(request, pk):
    """Transparent PNG heatmap of the yield zones for one of my plots."""
    plot = get_object_or_404(FarmPlot, pk=pk, owner=request.user)

    from heatmap import make_heatmap
    from model_output import model_raster_for
    from shapely.geometry import shape

    polygon = shape(json.loads(plot.boundary.geojson))
    png_bytes, _ = make_heatmap(polygon, model_raster_for(plot.plot_code, polygon))
    return HttpResponse(png_bytes, content_type="image/png")