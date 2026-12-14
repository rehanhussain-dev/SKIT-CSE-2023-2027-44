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
    """Yield, area and zones are computed from the plot polygon on a synthetic grid.

    The stress split is still mock until the real model arrives.
    """
    plot = get_object_or_404(FarmPlot, pk=pk)

    # Imported here so the server still starts if a processing library breaks
    from heatmap import legend_colours, make_heatmap
    from pipeline import process_polygon
    from shapely.geometry import shape

    polygon = json.loads(plot.boundary.geojson)
    computed = process_polygon(polygon)
    # Only the bounds are needed here; the PNG has its own endpoint
    _, bounds = make_heatmap(shape(polygon))

    return Response(
        {
            "plot_id": plot.pk,
            "is_mock": True,
            "mock_parts": ["yield_grid", "stress_breakdown"],
            "unit": computed["unit"],
            "area_hectares": computed["area_hectares"],
            "yield_tons": computed["yield_tons"],
            "mean_yield_tons_per_hectare": computed["mean_yield_tons_per_hectare"],
            "stress_breakdown": computed["stress_breakdown"],
            "zones": computed["zones"],
            "heatmap": {
                "image_url": request.build_absolute_uri(
                    reverse("cadastral:plot-heatmap", args=[plot.pk])
                ),
                "bounds": bounds,
                "crs": "EPSG:4326",
                "legend": legend_colours(),
            },
        }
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