from typing import Optional, List, Tuple
from shapely.geometry import Polygon
from ocrd_models.ocrd_page import CoordsType


def poly_from_coords(coords: Optional[CoordsType]) -> Optional[Polygon]:
    """
    Convert CoordsType to Shapely Polygon.
    """

    if coords is None:
        return None

    points_str = coords.get_points()
    if not points_str:
        return None

    points = []
    for pt_str in points_str.split():
        x, y = pt_str.split(',')
        points.append((float(x), float(y)))

    if len(points) < 3:
        return None

    return Polygon(points)


def coords_from_poly(poly: Polygon) -> CoordsType:
    """
    Convert Shapely Polygon to CoordsType.
    """

    xys = list(poly.exterior.coords)[:-1]
    pts_str = " ".join(f"{int(round(x))},{int(round(y))}" for x, y in xys)
    return CoordsType(points=pts_str)


def str_to_coords(coords_str: str) -> List[Tuple[int, int]]:
    """
    Split string to list of x and y coordinates.
    """

    try:
        coords = coords_str.split()
        return [tuple(map(int, xy.split(','))) for xy in coords]
    except Exception as e:
        raise ValueError(f"Error parsing coordinates: {e}")


def coords_to_str(coords: List[Tuple[int, int]]) -> str:
    """
    Concat a list of x and y coordinates to a string.
    """

    return " ".join(f"{int(round(x))},{int(round(y))}" for x, y in coords)


def calculate_centroid(page_element) -> Tuple[int, int]:
    """
    Calculate the centroid of a PageElement.
    """

    coords = page_element.get_Coords()
    if coords is None or not coords.get_points():
        raise ValueError("Page element has no valid coordinates")

    element_points = str_to_coords(coords.get_points())
    element_polygon = Polygon(element_points)
    centroid = element_polygon.centroid

    return (round(centroid.x), round(centroid.y))

# TODO: Probably not needed within OCR-D
def get_bounds(page_element) -> Tuple[int, int, int]:
    """
    Get the boundaries of a PageElement.
    """
    
    coords = page_element.get_Coords()
    if coords is None or not coords.get_points():
        raise ValueError("Page element has no valid coordinates")

    textline_points = str_to_coords(coords.get_points())
    x_coords = [point[0] for point in textline_points]
    y_coords = [point[1] for point in textline_points]
    x_min = min(x_coords)
    y_min = min(y_coords)
    x_max = max(x_coords)
    y_max = max(y_coords)

    return x_min, y_min, x_max, y_max