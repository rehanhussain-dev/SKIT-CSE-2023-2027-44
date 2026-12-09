import json
import sys
from pathlib import Path

from django.shortcuts import get_object_or_404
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
    """Yield and area are computed from the plot polygon on a synthetic grid.

    The stress split and zones are still mock until the real model arrives.
    """
    plot = get_object_or_404(FarmPlot, pk=pk)

    # Imported here so the server still starts if a processing library breaks
    from pipeline import process_polygon

    computed = process_polygon(json.loads(plot.boundary.geojson))

    return Response(
        {
            "plot_id": plot.pk,
            "is_mock": True,
            "mock_parts": ["yield_grid", "stress_breakdown", "zones"],
            "area_hectares": computed["area_hectares"],
            "yield_tons": computed["yield_tons"],
            "mean_yield_tons_per_hectare": computed["mean_yield_tons_per_hectare"],
            "stress_breakdown": computed["stress_breakdown"],
            "zones": [
                {"zone_id": 1, "label": "high", "yield_tons_per_hectare": 3.1},
                {"zone_id": 2, "label": "medium", "yield_tons_per_hectare": 2.4},
                {"zone_id": 3, "label": "low", "yield_tons_per_hectare": 1.6},
            ],
        }
    )