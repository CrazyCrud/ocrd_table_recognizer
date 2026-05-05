from ocrd import Processor
from ocrd.processor.base import OcrdPageResult
from ocrd_models.ocrd_page import (
    OcrdPage as PcGtsType, PageType, RolesType, TableRegionType, TextRegionType, TextLineType,
    CoordsType, TableCellRoleType
)
import numpy as np
from sklearn.neighbors import NearestNeighbors
from shapely.geometry import Polygon, Point
from .helpers import poly_from_coords, coords_to_str, str_to_coords, get_bounds, calculate_centroid
from collections import defaultdict
from typing import Dict, List, Tuple


class OcrdTableRecognizer(Processor):
    max_workers = 1

    @property
    def executable(self) -> str:
        return "ocrd-table-recognizer"

    def setup(self):
        self.params = dict(self.parameter or {})

    def process_page_pcgts(self, *input_pcgts: PcGtsType, page_id: str | None = None) -> OcrdPageResult:
        """
        input_pcgts[0]: PageXML with columns
        input_pcgts[1]: PageXML with textlines
        Return a new PageXML
        """
        assert len(input_pcgts) == 2, "Expect exactly 2 input PageXML files (columns, lines)"
        cols_doc, lines_doc = input_pcgts

        output_doc: PcGtsType = recognize_tables(cols_doc, lines_doc, self.params, page_id=page_id or "")

        return OcrdPageResult(pcgts=output_doc)
    

# See https://medium.com/@conniezhou678/mastering-dara-algorithm-part-28-understanding-union-find-in-python-155da9e04ccb
class UnionFind:
    def __init__(self, n: int):
        self.parent = list(range(n))
        self.rank = [0] * n

    def find(self, x: int) -> int:
        if self.parent[x] != x:
            self.parent[x] = self.find(self.parent[x])
        return self.parent[x]

    def union(self, x: int, y: int) -> None:
        px, py = self.find(x), self.find(y)
        if px == py:
            return
        if self.rank[px] < self.rank[py]:
            px, py = py, px
        self.parent[py] = px
        if self.rank[px] == self.rank[py]:
            self.rank[px] += 1

    def get_components(self) -> Dict[int, List[int]]:
        components = defaultdict(list)
        for i in range(len(self.parent)):
            components[self.find(i)].append(i)
        return dict(components)

def get_columns(
        tbl_in_cols: TableRegionType | None,
        tbl_poly: Polygon
) -> List[TextRegionType]:
    """
    Collect TextRegion elements with custom attribute 'column' representing columns.
    """

    col_regions: List[Tuple[float, float]] = []

    if tbl_in_cols is not None:
        for child in tbl_in_cols.get_TextRegion() or []:
            if isinstance(child, TextRegionType):
                cust = (child.get_custom() or "").lower()
                if "column" in cust:
                    cpoly = poly_from_coords(child.get_Coords())
                    inter = cpoly.intersection(tbl_poly)
                    if not inter.is_empty and inter.area > 0:
                        col_regions.append(child)

    return col_regions


def sort_columns_left_to_right(columns: List[TextRegionType]) -> List[TextRegionType]:
    """
    Sort columns from left to right based on the minimum x-position.
    """

    def get_min_x(column: TextRegionType) -> float:
        coords = column.get_Coords()
        if coords is None or not coords.get_points():
            return float('inf')
        try:
            points = str_to_coords(coords.get_points())
            return min(point[0] for point in points)
        except Exception:
            return float('inf')

    return sorted(columns, key=get_min_x)


def allocate_lines_to_columns(columns: List[TextRegionType], textlines: List[TextLineType]) -> Dict[str, Tuple[TextRegionType, List[TextLineType]]]:
    """
    Allocate TextLine elements to existing TextRegion elements representing columns.
    """

    columns = sort_columns_left_to_right(columns)
    column_to_textlines = {column.id: (column, []) for column in columns}

    for column in columns:
        column_coords = column.get_Coords()
        if column_coords is None or not column_coords.get_points():
            continue

        try:
            column_points = str_to_coords(column_coords.get_points())
            column_polygon = Polygon(column_points)
        except Exception:
            continue

        for textline in textlines:
            textline_coords = textline.get_Coords()
            if textline_coords is None or not textline_coords.get_points():
                continue

            try:
                textline_points = str_to_coords(textline_coords.get_points())
                textline_polygon = Polygon(textline_points)
                textline_centroid = Point(textline_polygon.centroid.x, textline_polygon.centroid.y)

                if column_polygon.contains(textline_centroid):
                    column_to_textlines[column.id][1].append(textline)
            except Exception:
                continue

    # Sort TexLines top to bottom
    for column_id in column_to_textlines:
        column, textlines = column_to_textlines[column_id]
        textlines.sort(key=lambda tl: min(point[1] for point in str_to_coords(tl.get_Coords().get_points())))
        column_to_textlines[column_id] = (column, textlines)

    return column_to_textlines


def allocate_header_to_columns(columns: List[TextRegionType], header: TextRegionType, textlines: List[TextLineType]) -> Tuple[Dict[str, Tuple[TextRegionType, List[TextLineType]]], List[TextLineType]]:
    """
    Allocate header textlines to columns, identifying spanning textlines.
    Returns (column_to_textlines, spanning_textlines).
    """
    
    # Sort columns from left to right
    columns = sort_columns_left_to_right(columns)

    # Create the final dict
    column_to_textlines = {column.id: (column, []) for column in columns}

    # Calculate column bounds
    column_polygons = {}
    for column in columns:
        column_coords = column.get_Coords()
        if column_coords is None or not column_coords.get_points():
            continue

        try:
            column_points = str_to_coords(column_coords.get_points())
            column_polygons[column.id] = Polygon(column_points)
        except Exception:
            continue

    # Calculate header bounds
    header_coords = header.get_Coords()
    header_polygon = None
    if header_coords is None or not header_coords.get_points():
        print("Header coords are not valid")
        return column_to_textlines, []

    try:
        header_points = str_to_coords(header_coords.get_points())
        header_polygon = Polygon(header_points)
    except Exception:
        print("Header polygon couldn't be constructed")
        return column_to_textlines, []

    # Filter TexLines to include only those within the header bounds
    filtered_textlines = []
    for textline in textlines:
        textline_coords = textline.get_Coords()
        if textline_coords is None or not textline_coords.get_points():
            continue
        try:
            textline_points = str_to_coords(textline_coords.get_points())
            textline_polygon = Polygon(textline_points)
            if header_polygon.contains(textline_polygon):
                filtered_textlines.append(textline)
        except Exception:
            continue

    # Identify spanning TexLines
    spanning_textlines = []

    print(f"Header has {len(filtered_textlines)} textlines")

    for textline in filtered_textlines:
        textline_coords = textline.get_Coords()
        if textline_coords is None or not textline_coords.get_points():
            continue

        try:
            textline_points = str_to_coords(textline_coords.get_points())
            textline_polygon = Polygon(textline_points)
            textline_area = textline_polygon.area

            # Check if the TextLine spans multiple columns
            spanning_column_ids = []
            for column_id, column_polygon in column_polygons.items():
                intersection = textline_polygon.intersection(column_polygon)
                if not intersection.is_empty:
                    intersection_area = intersection.area
                    if intersection_area >= 0.25 * textline_area:
                        spanning_column_ids.append(column_id)

            if len(spanning_column_ids) > 1:
                # Mark the TextLine as spanning
                textline.custom = "spanning_header"
                textline.spanning_column_ids = spanning_column_ids
                spanning_textlines.append(textline)
            else:
                # Allocate the TextLine to the single column
                if len(spanning_column_ids) == 1:
                    column_id = spanning_column_ids[0]
                    column_to_textlines[column_id][1].append(textline)
        except Exception:
            continue

    # Sort the textlines from top to bottom based on the minimum y-coordinate
    for column_id in column_to_textlines:
        column, textlines = column_to_textlines[column_id]
        textlines.sort(key=lambda textline: min(point[1] for point in str_to_coords(textline.get_Coords().get_points())))
        column_to_textlines[column_id] = (column, textlines)
    print(f"Of these are {len(spanning_textlines)} spanning textlines")
    return column_to_textlines, spanning_textlines


def build_graph_via_knn(columns_to_textlines: Dict[str, Tuple[TextRegionType, List[TextLineType]]], k: int = 3) -> List[Tuple[float, List[int], List[TextLineType]]]:
    """
    Use KNN and UnionFind to rebuild the table structure.
    """
        
    textline_data = []
    textline_indices = {}
    index_to_textline = {}
    index = 0

    all_textlines = []
    for column_id, (column, textlines) in columns_to_textlines.items():
        for textline in textlines:
            all_textlines.extend(textlines)
            try:
                centroid = calculate_centroid(textline)
                textline_data.append((centroid[1], textline.id))
                textline_indices[textline.id] = index
                index_to_textline[index] = textline
                index += 1
            except ValueError:
                continue
    
    rows = []
    # TODO: Handle cases that contain only one or no TextLine elements
    if len(all_textlines) < 2:
        # Return empty rows
        return rows

    y_coords = np.array([data[0] for data in textline_data])
    n = len(textline_data)
    if k == 0:
        k = min(5, max(2, int(n * 0.1)))
        k = int(k)

    # The vertical distance between TextLine coords is used as metric
    dist_matrix = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            dist_matrix[i, j] = abs(y_coords[i] - y_coords[j])

    knn = NearestNeighbors(n_neighbors=k, metric='precomputed')
    knn.fit(dist_matrix)
    _, indices = knn.kneighbors(dist_matrix)

    uf = UnionFind(n)
    for i in range(n):
        for j in indices[i]:
            if i != j:
                uf.union(i, j)

    components = uf.get_components()
    
    for component_id, component_indices in components.items():
        textlines = [index_to_textline[i] for i in component_indices]
        avg_y = np.mean([y_coords[i] for i in component_indices])
        rows.append((avg_y, component_indices, textlines))

    rows.sort(key=lambda x: x[0])
    return rows


def build_table(columns_to_textlines: Dict[str, Tuple[TextRegionType, List[TextLineType]]],
               rows: List[Tuple[float, List[int], List[TextLineType]]]):
    """
    Build the final table structure containing TextLine elements wihtin cells as well as row boundaries.
    """

    if not rows:
        print("No rows found for table reconstruction")
        return []
    
    rows_boundaries = []
    for row in rows:
        avg_y, _, textlines = row
        y_mins = []
        y_maxs = []

        for textline in textlines:
            x_min, y_min, x_max, y_max = get_bounds(textline)
            y_mins.append(y_min)
            y_maxs.append(y_max)

        # Set the y-boundaries according to the maximum values of TextLine elements
        rows_boundaries.append({
            'avg_y': avg_y,
            'y_min_row': min(y_mins),
            'y_max_row': max(y_maxs),
            'textlines': textlines
        })

    # Map TextLine elements to columns.
    textline_to_column = {}
    for column_id, (column, textlines) in columns_to_textlines.items():
        for textline in textlines:
            textline_to_column[textline.id] = column_id

    table_structure = []
    for row_idx, row_boundary in enumerate(rows_boundaries):
        # For each row, associate TextLine elements to their respective column.
        row_cells = []
        grouped_textlines = defaultdict(list)

        for textline in row_boundary['textlines']:
            if textline.id in textline_to_column:
                column_id = textline_to_column[textline.id]
                grouped_textlines[column_id].append(textline)

        col_idx = 0
        for column_id, (column, _) in columns_to_textlines.items():
            column_coords = column.get_Coords()
            if column_coords is None or not column_coords.get_points():
                raise ValueError(f"Column {column_id} has no valid coordinates")

            column_points = str_to_coords(column_coords.get_points())
            column_polygon = Polygon(column_points)
            x1_c, y1_c, x2_c, y2_c = column_polygon.bounds

            # Add TextLine elements to the cell or create an empty cell. 
            if column_id in grouped_textlines:
                textlines_in_cell = grouped_textlines[column_id]
                textlines_in_cell.sort(key=lambda tl: calculate_centroid(tl)[1])

                cell_textlines = []
                for textline in textlines_in_cell:
                    x_min, y_min, x_max, y_max = get_bounds(textline)
                    cell_textlines.append({
                        'textline': textline,
                        'x_min': x_min,
                        'y_min': y_min,
                        'x_max': x_max,
                        'y_max': y_max
                    })

                row_cells.append({
                    'column_id': column_id,
                    'column_index': col_idx,
                    'row_index': row_idx,
                    'x_min_column': x1_c,
                    'x_max_column': x2_c,
                    'textlines': cell_textlines
                })
                col_idx += 1
            else:
                row_cells.append({
                    'column_id': column_id,
                    'column_index': col_idx,
                    'row_index': row_idx,
                    'x_min_column': x1_c,
                    'x_max_column': x2_c,
                    'textlines': []
                })
                col_idx += 1

        # Add row information to the final table structure.
        table_structure.append({
            'row_boundary': {
                'avg_y': row_boundary['avg_y'],
                'y_min_row': row_boundary['y_min_row'],
                'y_max_row': row_boundary['y_max_row'],
            },
            'cells': row_cells
        })

    return table_structure


def recognize_tables(cols_doc: PcGtsType, lines_doc: PcGtsType, params: dict, page_id: str):
    """
    Main function.
    """

    k = int(params.get("k", 0))
    # If k is equal 0, it will be computed later on.

    page_cols: PageType = cols_doc.get_Page()

    # Create output document from the lines PageXML document.
    out_doc = lines_doc
    out_page = out_doc.get_Page()

    tables = out_page.get_TableRegion() or []
    if not tables:
        print(f"{page_id}: No tables found")
        return out_doc
    
    # Iterate tables
    for tbl in tables:
        tbl_id = getattr(tbl, "id", "tbl")
        tbl_poly = poly_from_coords(tbl.get_Coords())
        x1t, y1t, x2t, y2t = tbl_poly.bounds

        print(f"{page_id}: Processing table {tbl_id}")

        tbl_in_cols = None
        for col_tbl in page_cols.get_TableRegion() or []:
            if col_tbl.id == tbl_id:
                tbl_in_cols = col_tbl
                break

        if not tbl_in_cols:
            print(f"{page_id}: No corresponding table found in columns xml document")
            continue

        # Get columns
        columns = get_columns(tbl_in_cols, tbl_poly)
        if not columns:
            print(f"{page_id}: No columns found in table")
            continue

        # Get TextLines
        textlines = []
        for region in tbl.get_TextRegion() or []:
            textlines.extend(region.get_TextLine() or [])

        if not textlines:
            print(f"{page_id}: No textlines found in table")
            continue

        # Get header if it exists
        header = None
        for region in tbl_in_cols.get_TextRegion():
            if region.get_type() and "header" in region.get_type().lower():
                print("Header region is present in column document")
                header = region
                break

        # Allocate lines to columns
        if header:
            # Returns textlines within the header
            columns_to_textlines_header, spanning_textlines = allocate_header_to_columns(columns, header, textlines)

            # Get header bounds
            header_coords = header.get_Coords()
            if header_coords is None or not header_coords.get_points():
                print(f"{page_id}: Header has no valid coordinates")
                continue

            try:
                header_points = str_to_coords(header_coords.get_points())
                header_polygon = Polygon(header_points)
                header_bounds = header_polygon.bounds
                y_min_header = header_bounds[1]
                y_max_header = header_bounds[3]
                print(f"Header y-min is {y_min_header} and y-max is {y_max_header}")
            except Exception as e:
                print(f"{page_id}: Error calculating bounds for header {e}")
                continue
        else:
            spanning_textlines = []

        columns_to_textlines = allocate_lines_to_columns(columns, textlines)
        
        # Build rows
        rows = build_graph_via_knn(columns_to_textlines, k)

        # Build table structure
        table_structure = build_table(columns_to_textlines, rows)

        # Clear all TextRegions
        tbl.set_TextRegion([])

        # Add header cells if header exists
        # TODO: Header construction needs more work ... 
        text_region_idx = 0
        if header:
            column_order = [col.id for col in columns]
            current_col_idx = 0
            row_idx = 0

            # Iterate columns for header cells
            for column_id in column_order:
                if column_id in columns_to_textlines_header:
                    column, textlines = columns_to_textlines_header[column_id]
                else:
                    column = next(c for c in columns if c.id == column_id)
                    textlines = []

                # Create a TextRegion element for header cell
                text_region = TextRegionType()
                text_region.id = f"{tbl_id}_region_{text_region_idx:04d}_TextRegion"

                # Create cell role
                role = RolesType(TableCellRole=TableCellRoleType(
                    rowIndex=int(row_idx),
                    columnIndex=int(current_col_idx)
                ))
                text_region.set_Roles(role)

                # Set coordinates to match column x-bounds and header y-bounds
                column_coords = column.get_Coords()
                if column_coords is not None and column_coords.get_points():
                    print("Add TextRegion as header cell")
                    column_points = str_to_coords(column_coords.get_points())
                    x_coords = [point[0] for point in column_points]
                    x_min = min(x_coords)
                    x_max = max(x_coords)

                    coords = CoordsType()
                    coords.set_points(coords_to_str([
                        (x_min, y_min_header),
                        (x_max, y_min_header),
                        (x_max, y_max_header),
                        (x_min, y_max_header)
                    ]))
                    text_region.set_Coords(coords)

                # Add textlines to header cell
                for textline in textlines:
                    new_textline = TextLineType()
                    new_textline.id = textline.id
                    new_textline.set_Coords(textline.get_Coords())
                    text_region.add_TextLine(new_textline)

                tbl.add_TextRegion(text_region)

                current_col_idx += 1
                text_region_idx += 1

            # Handle spanning header textlines
            for textline in spanning_textlines:
                if hasattr(textline, 'spanning_column_ids'):
                    # Calculate the x-bounds of the spanning columns
                    x_mins = []
                    x_maxs = []
                    for col_id in textline.spanning_column_ids:
                        column = columns_to_textlines_header[col_id][0]
                        column_coords = column.get_Coords()
                        if column_coords is not None and column_coords.get_points():
                            column_points = str_to_coords(column_coords.get_points())
                            x_coords = [point[0] for point in column_points]
                            x_mins.append(min(x_coords))
                            x_maxs.append(max(x_coords))

                    if x_mins and x_maxs:
                        x_min = min(x_mins)
                        x_max = max(x_maxs)

                        # Create a TextRegion element for the spanning header
                        textregion_id = f"{tbl_id}_region_{text_region_idx:04d}_TextRegion"
                        text_region = TextRegionType()
                        text_region.id = textregion_id

                        # Create cell role spanning multiple columns
                        role = RolesType(TableCellRole=TableCellRoleType(
                            rowIndex=int(row_idx),
                            columnIndex=int(current_col_idx),
                            colSpan=len(textline.spanning_column_ids)
                        ))
                        text_region.set_Roles(role)

                        # Set coordinates
                        coords = CoordsType()
                        coords.set_points(coords_to_str([
                            (x_min, y_min_header),
                            (x_max, y_min_header),
                            (x_max, y_max_header),
                            (x_min, y_max_header)
                        ]))
                        text_region.set_Coords(coords)

                        # Add the spanning TextLine
                        new_textline = TextLineType()
                        new_textline.id = textline.id
                        new_textline.set_Coords(textline.get_Coords())
                        text_region.add_TextLine(new_textline)

                        tbl.add_TextRegion(text_region)

                        current_col_idx += len(textline.spanning_column_ids)
                        text_region_idx += 1

        # Add body cells of non-header rows
        for row_info in table_structure:
            y_min_row = row_info['row_boundary']['y_min_row']
            y_max_row = row_info['row_boundary']['y_max_row']

            for cell in row_info['cells']:
                column_idx = cell['column_index']
                x_min_column = cell['x_min_column']
                x_max_column = cell['x_max_column']
                row_idx = cell['row_index'] + (1 if header else 0)  # Adjust row index if header exists

                # Create cell role
                role = RolesType(TableCellRole=TableCellRoleType(
                    rowIndex=int(row_idx),
                    columnIndex=int(column_idx),
                ))

                # Create TextRegion
                textregion_id = f"{tbl_id}_region_{text_region_idx:04d}_TextRegion"
                text_region = TextRegionType()
                text_region.id = textregion_id
                text_region.set_Roles(role)

                # Set coordinates of TextRegion
                coords = CoordsType()
                coords.set_points(coords_to_str([
                    (x_min_column, y_min_row),
                    (x_max_column, y_min_row),
                    (x_max_column, y_max_row),
                    (x_min_column, y_max_row)
                ]))
                text_region.set_Coords(coords)

                # Add TextLine elements
                for textline_info in cell['textlines']:
                    textline = textline_info['textline']
                    new_textline = TextLineType()
                    new_textline.id = textline.id
                    new_textline.set_Coords(textline.get_Coords())
                    text_region.add_TextLine(new_textline)

                tbl.add_TextRegion(text_region)

                text_region_idx += 1

    return out_doc